"""NumPy implementation of masked clipped PPO; independently held-out benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .rl_env import AllocationSurrogate, critic_features, FAILURE_PENALTY_S, TERMINAL_MISSING_PENALTY_S, SCALE_S
from .rl_policy import FEATURES,MODEL_ID,MODEL_VERSION,action_features,masked_probabilities,PPOAllocationPolicy
from ..decision.baselines import BaselinePolicy
from ..decision.risk import RiskSensitivePolicy


@dataclass(frozen=True)
class PPOSettings:
    training_seed:int=20261221
    train_start:int=10000
    train_episodes:int=2048
    batch_episodes:int=64
    epochs:int=6
    clip:float=.2
    entropy:float=.02
    actor_lr:float=.05
    critic_lr:float=.04
    holdout_start:int=50000
    holdout_episodes:int=400

    def __post_init__(self):
        for key in ('training_seed','train_start','train_episodes','batch_episodes','epochs','holdout_start','holdout_episodes'):
            value=getattr(self,key)
            if type(value) is not int or value<0 or (key.endswith('episodes') or key=='epochs') and value<1: raise ValueError('integer PPO settings required')
        if self.train_episodes%self.batch_episodes or len(set(range(self.train_start,self.train_start+self.train_episodes)) & set(range(self.holdout_start,self.holdout_start+self.holdout_episodes))): raise ValueError('disjoint seeds and complete batches required')
        for key in ('clip','entropy','actor_lr','critic_lr'):
            x=getattr(self,key)
            if type(x) not in (float,int) or not math.isfinite(x) or x<0: raise ValueError('finite nonnegative PPO settings required')
        if not 0<self.clip<1 or min(self.actor_lr,self.critic_lr)<=0: raise ValueError('invalid PPO optimizer settings')


class Adam:
    def __init__(self,shape,learning_rate):
        self.lr=learning_rate;self.m=np.zeros(shape);self.v=np.zeros(shape);self.t=0
    def update(self,x,gradient):
        self.t+=1; self.m=.9*self.m+.1*gradient; self.v=.999*self.v+.001*gradient**2
        return x-self.lr*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)


def batch_probabilities(x,mask,actor):
    logits=x@actor; logits=np.where(mask,logits,-np.inf)
    shifted=logits-np.max(logits,axis=1,keepdims=True)
    e=np.exp(shifted);return e/e.sum(axis=1,keepdims=True)


def clipped_actor_objective_gradient(x,mask,actions,old_logp,advantages,actor,clip,entropy):
    """Mean negative clipped surrogate plus negative entropy; exact gradient.

    At a clip kink we choose the unclipped branch if equality holds.
    """
    probs=batch_probabilities(x,mask,actor); rows=np.arange(len(actions))
    selected=probs[rows,actions]
    if np.any(selected<=0): raise ValueError('collected action outside feasible mask')
    logp=np.log(selected); ratio=np.exp(logp-old_logp)
    objective=np.minimum(ratio*advantages,np.clip(ratio,1-clip,1+clip)*advantages)
    active=((advantages>=0)&(ratio<=1+clip))|((advantages<0)&(ratio>=1-clip))
    mean_features=np.sum(probs[:,:,None]*x,axis=1)
    dlog=x[rows,actions]-mean_features
    grad=-np.mean((active*ratio*advantages)[:,None]*dlog,axis=0)
    log_probs=np.log(np.maximum(probs,1e-300)); ent=-np.sum(probs*log_probs,axis=1)
    # dH = -sum pi*(log pi + 1) * (f-mean f); add -entropy*dH.
    grad+=entropy*np.mean(np.sum((probs*(log_probs+1))[:,:,None]*(x-mean_features[:,None,:]),axis=1),axis=0)
    loss=-float(objective.mean()+entropy*ent.mean())
    return loss,grad,{'mean_entropy':float(ent.mean()),'clip_fraction':float(np.mean(~active)),'approx_kl':float(np.mean(old_logp-logp))}


def train(settings=PPOSettings()):
    from dataclasses import asdict
    rng=np.random.default_rng(settings.training_seed)
    actor=np.zeros(len(FEATURES)); critic=np.zeros(len(FEATURES)+2)
    opt=Adam(actor.shape,settings.actor_lr);cv=Adam(critic.shape,settings.critic_lr)
    seed_order=rng.permutation(np.arange(settings.train_start,settings.train_start+settings.train_episodes))
    log=[]
    for index in range(0,len(seed_order),settings.batch_episodes):
        xs=[]; masks=[]; acts=[]; logps=[]; vs=[]; returns=[]; samples=[]
        for seed in seed_order[index:index+settings.batch_episodes]:
            env=AllocationSurrogate();state,info=env.reset(seed=int(seed)); done=False; local=[]
            while not done:
                obs,belief,candidates=state; x,mask=action_features(*state)
                p=masked_probabilities(x@actor,mask)
                a=int(rng.choice(len(candidates),p=p)); value_x=critic_features(x,mask,obs)
                state,reward,done,truncated,info=env.step(a)
                assert not truncated
                local.append((x,mask,a,float(np.log(p[a])),value_x,reward))
            g=0.;rt=[]
            for row in reversed(local): g+=row[-1];rt.append(g)
            for row,target in zip(local,reversed(rt)):
                x,mask,a,lp,vx,_=row
                xs.append(x);masks.append(mask);acts.append(a);logps.append(lp);vs.append(vx);returns.append(target)
            samples.append(info)
        x=np.asarray(xs);mask=np.asarray(masks);a=np.asarray(acts);old=np.asarray(logps);vf=np.asarray(vs);targets=np.asarray(returns)
        # Fixed Monte Carlo targets and old behavior policy log-probabilities across PPO epochs.
        adv=targets-vf@critic;adv=(adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(settings.epochs):
            loss,grad,diag=clipped_actor_objective_gradient(x,mask,a,old,adv,actor,settings.clip,settings.entropy)
            actor=opt.update(actor,grad)
            v_error=vf@critic-targets
            critic=cv.update(critic,2*vf.T@v_error/len(targets))
        log.append({'batch':len(log)+1,'episodes':index+settings.batch_episodes,'decisions':len(a),'mean_reward':float(np.mean([s['total_reward'] for s in samples])),
                    'completion_rate':float(np.mean([s['complete'] for s in samples])),'actor_loss':loss,'critic_mse':float(np.mean(v_error**2)),**diag})
    artifact={'schema_version':1,'model_id':MODEL_ID,'model_version':MODEL_VERSION,'features':list(FEATURES),
              'actor_weights':actor.tolist(),'critic_weights':critic.tolist(),'training':{'settings':asdict(settings),
              'environment':'synthetic_guarded_four_task_v1','algorithm':'masked clipped PPO, linear actor/critic, gamma=1 Monte Carlo targets, Adam, entropy bonus',
              'reward':{'scale_s':SCALE_S,'failure_penalty_s':FAILURE_PENALTY_S,'terminal_missing_task_penalty_s':TERMINAL_MISSING_PENALTY_S},'numpy':np.__version__}}
    return artifact,log


def evaluate(artifact,settings=PPOSettings()):
    policies={p:BaselinePolicy(p,run_seed=settings.training_seed,failure_penalty_s=FAILURE_PENALTY_S,duration_scale_s=SCALE_S) for p in ('random_feasible','robot_first','human_first','fastest','expected_loss')}
    policies['risk_sensitive']=RiskSensitivePolicy(failure_penalty_s=FAILURE_PENALTY_S,duration_scale_s=SCALE_S)
    policies[MODEL_ID]=PPOAllocationPolicy.from_artifact(artifact)
    rows=[]
    for seed in range(settings.holdout_start,settings.holdout_start+settings.holdout_episodes):
        for name,policy in policies.items():
            env=AllocationSurrogate(); state,info=env.reset(seed=seed); done=False; chosen=[]
            while not done:
                decision=policy.choose(*state,'robot')
                c=state[2]; a=next(i for i,v in enumerate(c) if v.action_id==decision.selected_action_id)
                assert c[a].feasible
                chosen.append(c[a].action_id);state,_,done,_,info=env.step(a)
            rows.append({'seed':seed,'policy':name,'total_reward':info['total_reward'],'elapsed_s':info['elapsed_s'],'complete':info['complete'],
                         'completed_tasks':info['completed_tasks'],'failed_attempts':info['failed_attempts'],'actions':chosen})
    summary={}
    for name in policies:
        rr=[r for r in rows if r['policy']==name]; complete=[r for r in rr if r['complete']]
        summary[name]={'episodes':len(rr),'completion_rate':len(complete)/len(rr),'mean_reward':float(np.mean([r['total_reward'] for r in rr])),
                       'mean_elapsed_all_s':float(np.mean([r['elapsed_s'] for r in rr])),
                       'mean_completion_time_s':float(np.mean([r['elapsed_s'] for r in complete])) if complete else None,
                       'mean_failed_attempts':float(np.mean([r['failed_attempts'] for r in rr]))}
    return {'schema_version':1,'evaluation_scope':'synthetic surrogate, not physical simulation','holdout_seeds':[settings.holdout_start,settings.holdout_start+settings.holdout_episodes-1],
            'summary':summary,'rows':rows}
