"""Synthetic sequential decision-layer environment (not native MuJoCo or Gymnasium).

Reset/step follow Gymnasium semantics where practical without that dependency.
The action space is six candidate indices; masks are hard, never policy scores.
"""
from __future__ import annotations

import math
import numpy as np

from ..core.contracts import ActionCandidate, AgentObservation, TaskObservation, Belief, Observation, PerformanceBelief, ObservedFeature
from ..core.rng import KeyedRNG
from .rl_policy import action_features

PAIRS=(('A1','human'),('A2','robot'),('A3','human'),('A3','robot'),('A4','human'),('A4','robot'))
NOMINAL=(20.,18.,14.,15.,16.,15.)
TASKS=('A1','A2','A3','A4')
DEPENDENCIES={'A1':(),'A2':(),'A3':('A1',),'A4':('A1',)}
FAILURE_PENALTY_S=20.
TERMINAL_MISSING_PENALTY_S=80.
SCALE_S=20.


class AllocationSurrogate:
    """No physics, no safety claim, a bounded retry DAG with causal public beliefs.

    Episode latent tempo/reliability and all attempt draws are keyed by seed,
    task, executor and attempt. Estimates have fixed noisy priors; observed
    success durations update public means, failures update Beta counts only.
    """
    action_count=len(PAIRS)
    def reset(self,*,seed):
        if type(seed) is not int or seed<0: raise ValueError('nonnegative seed required')
        self.seed=seed;self.rng=KeyedRNG(seed)
        latent=self.rng.stream('surrogate.episode')
        speed={agent:latent.uniform(.65,1.65) for agent in ('human','robot')}
        risk={agent:latent.uniform(.03,.25) for agent in ('human','robot')}
        self.truth={};self.priors={};self.available={}
        for pair,nominal in zip(PAIRS,NOMINAL):
            t,a=pair
            mean=nominal*speed[a]*latent.uniform(.85,1.15)
            sd=mean*latent.uniform(.1,.35)
            p=min(.65,risk[a]*latent.uniform(.6,1.8))
            self.truth[pair]=(mean,sd,p)
            self.priors[pair]=(mean*latent.uniform(.75,1.25),sd*latent.uniform(.75,1.25),min(.8,p*latent.uniform(.6,1.5)))
            self.available[pair]=t in ('A1','A2') or latent.random()>.15
        for task in ('A3','A4'):
            if not any(self.available[(task,a)] for a in ('human','robot')): self.available[(task,'robot')]=True
        self.done=set(); self.attempts={t:0 for t in TASKS};self.attempt_reports=[]; self.elapsed_s=0.;self.failed_attempts=0
        self.tick=0;self.last_executor=None;self.terminal=False;self.total_reward=0.
        return self.state(),self.info()

    def state(self):
        candidates=[];estimates=[];features=[]
        for t,a in PAIRS:
            ready=set(DEPENDENCIES[t]).issubset(self.done)
            eligible=not self.terminal and t not in self.done and self.attempts[t]<2 and ready and self.available[(t,a)]
            candidates.append(ActionCandidate(t+':'+a,'assign',t,a,eligible,None if eligible else 'surrogate dependency/capability/attempt mask'))
            m,sd,p=self.priors[(t,a)]
            reports=[r for r in self.attempt_reports if r['task']==t and r['agent']==a]
            successes=[r['duration_s'] for r in reports if r['success']]
            mean=(4*m+sum(successes))/(4+len(successes))
            failure=(10*p+sum(not r['success'] for r in reports))/(10+len(reports))
            estimates.append(PerformanceBelief(a,t,mean,sd,failure))
        for r in self.attempt_reports:
            prefix=f"outcome.{r['agent']}.{r['task']}.{r['attempt']}"
            features.extend((ObservedFeature(prefix+'.duration',r['duration_s'],r['tick'],'s'),ObservedFeature(prefix+'.success',r['success'],r['tick'],'1')))
        obs=Observation(self.tick,int(round(self.elapsed_s*1e9)),tuple(AgentObservation(a,True,False) for a in ('human','robot')),
            tuple(TaskObservation(t,'succeeded' if t in self.done else 'pending',self.attempts[t]) for t in TASKS),tuple(features))
        return obs,Belief(self.tick,'synthetic-ppo-surrogate-v1',tuple(estimates)),tuple(candidates)

    def info(self):
        _,_,candidates=self.state()
        return {'action_mask':np.array([c.feasible for c in candidates],dtype=bool), 'elapsed_s':self.elapsed_s,
                'failed_attempts':self.failed_attempts,'completed_tasks':len(self.done),'complete':len(self.done)==len(TASKS),
                'total_reward':self.total_reward}

    def step(self,action):
        if self.terminal: raise ValueError('step after termination')
        if type(action) is not int or not 0<=action<len(PAIRS) or not self.info()['action_mask'][action]: raise ValueError('masked action rejected')
        t,a=PAIRS[action]; self.attempts[t]+=1; attempt=self.attempts[t]
        mean,sd,p=self.truth[(t,a)]
        variance=math.log1p((sd/mean)**2);mu=math.log(mean)-variance/2
        draw=self.rng.stream('surrogate.attempt',t,a,attempt)
        # A different executor gets its own keyed draw; paired policies share all potential draws.
        dur=draw.lognormvariate(mu,math.sqrt(variance)); success=draw.random()>=p
        self.tick+=1
        overhead=3. if self.last_executor=='robot' and a=='human' else 0.
        self.last_executor=a; self.elapsed_s+=dur+overhead
        self.failed_attempts+=int(not success)
        self.attempt_reports.append({'agent':a,'task':t,'attempt':attempt,'duration_s':dur,'success':success,'tick':self.tick})
        if success: self.done.add(t)
        self.terminal=len(self.done)==len(TASKS) or not self.info()['action_mask'].any()
        extra=TERMINAL_MISSING_PENALTY_S*(len(TASKS)-len(self.done)) if self.terminal else 0.
        reward=-(dur+overhead+FAILURE_PENALTY_S*int(not success)+extra)/SCALE_S
        self.total_reward+=reward
        return self.state(),reward,self.terminal,False,self.info()


def critic_features(features,mask,observation):
    if not mask.any(): return np.zeros(features.shape[1]+2)
    completed=sum(t.status=='succeeded' for t in observation.tasks)
    return np.r_[features[mask].mean(axis=0),completed/len(TASKS),mask.sum()/len(PAIRS)]
