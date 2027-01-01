import json
import numpy as np
from pathlib import Path
import pytest
from hrc_studio.learning.rl_env import AllocationSurrogate
from hrc_studio.learning.rl_policy import PPOAllocationPolicy, action_features, masked_probabilities, register_ppo_policy, FEATURES
from hrc_studio.learning.rl_train import PPOSettings, train, evaluate, clipped_actor_objective_gradient
from hrc_studio.core.contracts import ActionCandidate, Observation, Belief
from hrc_studio.registry import ModelRegistry
from hrc_studio.config import load_config

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'validation/results/ppo_surrogate_20261221/model.json'


def test_mask_is_hard_and_environment_reproducible():
    a,b=AllocationSurrogate(),AllocationSurrogate()
    x,info=a.reset(seed=123); y,other=b.reset(seed=123)
    assert x==y and np.array_equal(info['action_mask'],other['action_mask'])
    with pytest.raises(ValueError,match='masked action'): a.step(5)
    for _ in range(8):
        m=a.info()['action_mask']; i=int(np.flatnonzero(m)[0]); xa,ra,da,ta,ia=a.step(i);xb,rb,db,tb,ib=b.step(i)
        assert xa==xb and ra==rb and da==db and not ta and not tb
        if da:break
    assert da and a.tick<=8
    with pytest.raises(ValueError): a.step(0)


def test_masked_probability_and_gradient_finite_difference():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(4,3,3));mask=np.array([[1,0,1],[1,1,0],[0,1,1],[0,1,0]],dtype=bool)
    actions=np.array([0,1,2,1]);w=np.array([.1,-.2,.3]); old=np.array([np.log(masked_probabilities(f@w,m)[i]) for f,m,i in zip(x,mask,actions)])
    advantages=np.array([1.,-.4,.3,-1.])
    loss,grad,_=clipped_actor_objective_gradient(x,mask,actions,old,advantages,w,.2,.01)
    for j in range(len(w)):
        delta=np.eye(len(w))[j]*1e-6
        plus=clipped_actor_objective_gradient(x,mask,actions,old,advantages,w+delta,.2,.01)[0]
        minus=clipped_actor_objective_gradient(x,mask,actions,old,advantages,w-delta,.2,.01)[0]
        assert grad[j]==pytest.approx((plus-minus)/2e-6,abs=1e-6)
    assert masked_probabilities(np.array([100.,0.,99.]),np.array([False,True,False])).tolist()==[0.,1.,0.]


def test_clip_saturates_positive_and_negative_advantage():
    # Old probability .5, new .8, positive advantage clips; negative advantage clips at .2.
    x=np.array([[[1.],[0.]],[[1.],[0.]]]);mask=np.ones((2,2),bool);a=np.array([0,1]);old=np.log([.5,.5])
    loss,gradient,diag=clipped_actor_objective_gradient(x,mask,a,old,np.array([1.,-1.]),np.array([np.log(4)]),.2,0.)
    assert gradient[0]==pytest.approx(0.) and diag['clip_fraction']==1.


def test_checkpoint_reload_registry_and_native_public_contract():
    raw=json.loads(MODEL.read_text(encoding='utf-8'));p=PPOAllocationPolicy.from_artifact(raw)
    config=load_config(ROOT/'configs/assembly_collaboration_ppo.json');registry=ModelRegistry();register_ppo_policy(registry)
    q=registry.construct('allocation',dict(config.models)['allocation'],available_observations=frozenset())
    assert p==q
    env=AllocationSurrogate();state,_=env.reset(seed=987)
    d=p.choose(*state,'robot');assert d==q.choose(*state,'robot')
    assert d.selected_action_id==p.choose(state[0],state[1],tuple(reversed(state[2])),'robot').selected_action_id
    assert all(e.score is None for e in d.evaluations if not e.candidate.feasible)
    empty=p.choose(Observation(0,0),Belief(0,'test'),(ActionCandidate('bad','assign','A1','human',False,'guard'),ActionCandidate('w','wait')),'robot')
    assert empty.selected_action_id=='w'
    raw['actor_weights'][0]=float('nan')
    with pytest.raises(ValueError): PPOAllocationPolicy.from_artifact(raw)


def test_small_seeded_training_and_disjoint_heldout():
    s=PPOSettings(train_episodes=16,batch_episodes=8,epochs=2,holdout_episodes=6)
    a,log=train(s);b,other=train(s)
    assert a==b and log==other and any(abs(w)>0 for w in a['actor_weights'])
    assert len(log)==2 and log[-1]['episodes']==16
    report=evaluate(a,s);assert len(report['rows'])==6*7
    assert min(row['seed'] for row in report['rows'])==s.holdout_start
    assert report['summary']['ppo_surrogate']['episodes']==6
    with pytest.raises(ValueError):PPOSettings(train_start=1,train_episodes=16,batch_episodes=8,holdout_start=5)
