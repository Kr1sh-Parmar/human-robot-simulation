"""Consolidate actual scoped reference evidence; refuse missing or failing input."""
from pathlib import Path
import argparse, hashlib, json, xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'validation/results'
def main(out):
    if out.exists():raise FileExistsError(out)
    artifacts={}
    def read(name, root=R):
        p=root/name;artifacts[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
        return json.loads(p.read_text(encoding='utf-8'))
    def junit(name):
        p=R/name;artifacts[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
        root=ET.parse(p).getroot();cases=root.findall('.//testcase')
        failures=[c.get('name') for c in cases if any(c.find(k) is not None for k in ('error','failure','skipped'))]
        return {'tests':len(cases),'nonpassing':failures,'passed':bool(cases) and not failures}
    physics=read('physics_validation.json')
    dts=physics['dt_results'];dt_rows={}
    for dt,x in dts.items():
        p2,p3,p4=(x[k] for k in ('P02','P03','P04'))
        dt_rows[dt]={'freefall_displacement_rel_error':p2['displacement_rel_error'],
                     'freefall_speed_rel_error':p2['speed_rel_error'],
                     'slide_fit_rel_error':p3['fit_rel_error'],
                     'support_height_error_m':p4['height_error_m'],
                     'support_penetration_m':p4['max_penetration_m'],
                     'passed':p2['displacement_rel_error']<=.02 and p2['speed_rel_error']<=.02 and
                     p3['fit_rel_error']<=.05 and p4['height_error_m']<=.002 and p4['max_penetration_m']<=.002 and
                     p4['max_linear_speed_m_s']<=.02 and p4['max_angular_speed_rad_s']<=.1}
    fk=read('robot_model_metrics.json',ROOT/'validation')['summary']
    paths={case:read(f'task_paths_{case}_20261221.json') for case in ('stage','blocks','final','adverse')}
    cover=read('cover_transfer_matrix_current_20261221_00_99.json')
    full=read('collaboration_full_tail_seed42_20261221.json');final=full['final']['collaboration']
    transfer=read('adaptive_transfer_acceptance_20261221.json')
    pair=read('causal_failure_pair_20261221.json')
    gym=read('gymnasium_adapter_20261221.json')
    checks={
        'reference_regression':junit('reference_regression_20261221.xml'),
        'native_hidden_state_isolation':junit('native_observation_isolation_20261221.xml'),
        'P02_P05_timestep':{'measured':dt_rows,'passed':len(dt_rows)==3 and all(x['passed'] for x in dt_rows.values())},
        'R01_reference_fk':{'measured':fk,'passed':fk['maximum_position_norm_m']<=.001 and fk['maximum_rotation_frobenius']<=.01},
        'R02_R04_path_audit':{'segments':sum(len(r['stages']) for r in paths.values()),'passed':all(r['passed'] and r['source_unchanged'] for r in paths.values())},
        'R05_nominal_cover':{'attempted':cover['attempted'],'successes':cover['successes'],'passed':cover['release_100_trial_gate'] and cover['successes']>=95 and cover['attempted']==100},
        'T02_native_full_tail':{'tasks':final['tasks'],'overlap_ticks':final['overlap_ticks'],
              'passed':final['assembly_complete'] and all(v=='succeeded' for v in final['tasks'].values()) and final['overlap_ticks']>0},
        'D03_adaptive_authority':{'checks':transfer['checks'],'passed':all(transfer['checks'].values()) if isinstance(transfer['checks'],dict) else transfer['acceptance'] is True},
        'D04_paired_causal_failure':{'checks':pair['checks'],'first_failure_end_tick':pair['first_failure_end_tick'],'passed':pair['passed']},
        'M04_gymnasium':{'passed':gym['accepted']},
    }
    report={'schema_version':1,'scope':'Scoped native engineering reference matrix, not complete release regression or real-world validity',
            'checks':checks,'all_reference_checks_passed':all(r['passed'] for r in checks.values()),'artifacts_sha256':artifacts,
            'limitations':['Evidence from frozen historical native runs and current reference suite; not one identical source revision.',
             'Kinematic human surrogate and ideal human grasp; public proxy timing calibration only.',
             'Hard horizon can retain recovery reservations when custody cannot be safely proved.',
             'No arbitrary workcell reachability, industrial certification or human-subject validation.',
             'Full regression, coverage, endurance and clean-machine install pending.']}
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print({k:v['passed'] for k,v in checks.items()})
    return 0 if report['all_reference_checks_passed'] else 1
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    raise SystemExit(main(p.parse_args().output))
