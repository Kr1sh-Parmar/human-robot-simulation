"""Masked learned allocation policy. The actor only sees public beliefs and mask."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..core.contracts import ActionCandidate, ActionEvaluation, Decision, require_name, require_unique
from ..decision.baselines import _dispatch, _wait, _policy_inputs
from ..registry import ModelRegistration

FEATURES = ('bias', 'duration_mean_20s', 'duration_sd_20s', 'failure_probability',
            'human', 'retry', 'switch_executor', 'task_rank', 'mean_x_failure')
MODEL_ID = 'ppo_surrogate'
MODEL_VERSION = '1'


def action_features(observation, belief, candidates):
    """Preserve candidate order; encode eligible dispatches with known estimates only."""
    _policy_inputs(observation, belief)
    estimates = {(b.task_id,b.agent_id): b for b in belief.estimates}
    tasks = {t.task_id:t for t in observation.tasks}
    complete = []
    for f in observation.features:
        items=f.name.split('.')
        if len(items)==5 and items[0]=='outcome' and items[-1]=='success' and f.value is True:
            complete.append((f.observed_tick,items[1],items[2],items[3]))
    latest=max(complete)[1] if complete else None
    features=np.zeros((len(candidates),len(FEATURES)),dtype=np.float64)
    mask=np.zeros(len(candidates),dtype=bool)
    for i,c in enumerate(candidates):
        b=estimates.get((c.task_id,c.executor_id))
        if not c.feasible or not _dispatch(c) or b is None: continue
        mean=min(10.,b.duration_mean_s/20.)
        sd=min(10.,b.duration_sd_s/20.)
        task=tasks.get(c.task_id)
        retry=float(task is not None and task.attempt>=1)
        rank=float(c.task_id[1:])/8 if c.task_id and c.task_id[:1]=='A' and c.task_id[1:].isdigit() and int(c.task_id[1:])<=8 else 0.
        features[i]=[1.,mean,sd,b.failure_probability,float(c.executor_id=='human'),retry,
                     float(latest is not None and latest!=c.executor_id),rank,mean*b.failure_probability]
        mask[i]=True
    return features,mask


def masked_probabilities(logits,mask):
    logits=np.asarray(logits,dtype=np.float64); mask=np.asarray(mask,dtype=bool)
    if logits.shape!=mask.shape or logits.ndim!=1 or not np.any(mask) or not np.isfinite(logits[mask]).all():
        raise ValueError('finite logits and at least one valid masked action required')
    probabilities=np.zeros_like(logits)
    shifted=logits[mask]-np.max(logits[mask])
    values=np.exp(shifted); probabilities[mask]=values/values.sum()
    return probabilities


def artifact_weights(raw):
    if not isinstance(raw,dict) or set(raw)!={'schema_version','model_id','model_version','features','actor_weights','critic_weights','training'}:
        raise ValueError('invalid PPO data-only artifact schema')
    if type(raw['schema_version']) is not int or raw['schema_version']!=1 or raw['model_id']!=MODEL_ID or raw['model_version']!=MODEL_VERSION or raw['features']!=list(FEATURES):
        raise ValueError('unsupported PPO artifact or feature schema')
    if not isinstance(raw['training'],dict): raise ValueError('invalid training metadata')
    actor=raw['actor_weights']; critic=raw['critic_weights']
    for values,n in ((actor,len(FEATURES)),(critic,len(FEATURES)+2)):
        if not isinstance(values,list) or len(values)!=n or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1000 for v in values):
            raise ValueError('invalid PPO weight vector')
    return tuple(float(v) for v in actor)


@dataclass(frozen=True, slots=True)
class PPOAllocationPolicy:
    """Greedy evaluation of trained stochastic actor; negative logit = rank score."""
    actor_weights: tuple[float,...]

    def __post_init__(self):
        if len(self.actor_weights)!=len(FEATURES) or any(not math.isfinite(v) or abs(v)>1000 for v in self.actor_weights):
            raise ValueError('invalid actor weights')

    @property
    def policy_id(self): return MODEL_ID

    @classmethod
    def from_artifact(cls,raw): return cls(artifact_weights(raw))

    def choose(self, observation, belief, candidates, leader_id):
        _policy_inputs(observation,belief);require_name(leader_id,'leader_id')
        candidates=tuple(candidates)
        if any(type(c) is not ActionCandidate for c in candidates): raise ValueError('ActionCandidate values required')
        require_unique(tuple(c.action_id for c in candidates),'candidate IDs')
        candidates=tuple(sorted(candidates,key=lambda c:c.action_id))
        features,mask=action_features(observation,belief,candidates)
        logits=features @ np.asarray(self.actor_weights)
        evaluations=tuple(ActionEvaluation(c,score=-float(logits[i])) if mask[i] else ActionEvaluation(c) for i,c in enumerate(candidates))
        valid=np.flatnonzero(mask)
        if len(valid):
            index=int(valid[np.argmax(logits[valid])]); selected=candidates[index].action_id
            reason='masked_ppo_greedy_actor;score=negative_logit;trained_on_synthetic_surrogate'
        else:
            waits=[c.action_id for c in candidates if c.feasible and _wait(c)]
            selected=min(waits) if waits else None
            reason='no_scored_dispatch;'+('wait' if selected is not None else 'no_action')
        return Decision(observation.tick,self.policy_id,leader_id,selected,evaluations,reason)


def register_ppo_policy(registry):
    def factory(params):
        if not isinstance(params,dict) or set(params)!={'artifact'}: raise ValueError('PPO policy requires an embedded artifact')
        return PPOAllocationPolicy.from_artifact(params['artifact'])
    registry.register(ModelRegistration('allocation',MODEL_ID,MODEL_VERSION,factory,lambda params:factory(params),output_units='negative_actor_logit'))
