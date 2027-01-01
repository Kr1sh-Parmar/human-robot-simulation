from pathlib import Path
import pytest
from hrc_studio.experiments.analysis import empirical_cvar, summarize, write_report
from hrc_studio.experiments.matched import read

BASE=Path(__file__).resolve().parents[1]


def test_empirical_tail_fraction_and_pair_effect():
    assert empirical_cvar([0,10,20,30],.625)==pytest.approx((30+.5*20)/1.5)
    assert empirical_cvar([0,10,20,30],0)==15
    assert empirical_cvar([], .9) is None
    data=[]
    for cond,weight in [('a',0.),('b',.5)]:
        for seed in (1,2,3,4):
            t={'id':f'{cond}-{seed}','condition':cond,'seed':seed,'config':{'scene':{'parameters':{'authority_mode':'fixed_robot'}},'models':{'allocation':{'id':'risk_sensitive','version':'1','parameters':{'risk_weight':weight}}},'physics':{'max_steps':100,'timestep_ns':1_000_000_000}}}
            complete=(cond=='a' or seed==1); m={'supported_scope_complete':complete,'simulated_s':10. if cond=='a' else 5.,'supported_tasks':4,'tasks_completed':4 if complete else 3,'failed_attempts':0 if complete else 1,'protective_stops':0,'authority_transfers':0,'minimum_clearance_m':.25,'reservations_remaining':0}
            p={'status':'executed','metrics':m} if seed in (1,2) else ({'status':'technical_failure'} if seed==3 else None)
            data.append((t,p,None))
    r=summarize(data,alpha=.5); b=r['conditions'][1]
    assert b['executed']==2 and b['scope_completed']==1 and b['not_run']==b['technical_failure']==1
    assert b['loss_s']['mean']==72.5 and b['empirical_upper_cvar_s']==140
    d=r['comparisons'][0]
    assert d['classification']=='risk_weight_ablation' and d['loss_delta_s']['mean']==62.5
    assert d['completion_time_delta_s']['mean']==-5 and d['completion_time_delta_s']['paired_standardized_dz'] is None
    assert d['executed_pairs']==2 and d['both_scope_complete_pairs']==1 and d['loss_delta_s']['positive_count']==1


def test_real_pilot_report(tmp_path):
    path=BASE/'validation/results/matched_allocation_pilot_20261221'
    if not path.exists(): pytest.skip('measured pilot artifact not copied')
    r=write_report(path,tmp_path/'report');d=r['comparisons'][0]
    assert d['classification']=='single_factor' and d['loss_delta_s']['mean']==pytest.approx(-3.25)
    assert d['executed_pairs']==2 and d['loss_delta_s']['paired_standardized_dz'] is None
    assert (tmp_path/'report'/'analysis.html').is_file()
    assert read(tmp_path/'report'/'analysis_manifest.json')['source_manifest_sha256']==r['source_manifest_sha256']
