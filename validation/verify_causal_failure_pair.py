"""Paired native pre/post-observation causal failure test (D04)."""
from pathlib import Path
import argparse, hashlib, json, time
from hrc_studio.config import load_config,parse_config
from hrc_studio.collaboration import CollaborationSession

ROOT=Path(__file__).resolve().parents[1]
def hashes():
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/hrc_studio').rglob('*.py'))}
def run(output):
    if output.exists():raise FileExistsError(output)
    base=load_config(ROOT/'configs/assembly_collaboration_scenario_combined.json').to_dict()
    scene=base['scene']['parameters']
    scene.update(sensor_delay_ticks=0,sensor_missing_probability=0.0,sensor_duration_noise_log_sd=0.0)
    prefix=7000
    before=hashes();started=time.perf_counter();records={}
    for label,p in [('control',0.),('forced_failure',1.)]:
        scene['robot_grasp_fault']['probability']=p
        session=CollaborationSession(parse_config(base))
        while session.tick<prefix and not session.finished:
            session.advance(min(1000,prefix-session.tick))
        records[label]=session.research_record()
        print(label,session.tick,len(session.decisions),len(session.outcomes),flush=True)
    a,b=records['control'],records['forced_failure']
    def tick(dec):return dec['decision']['tick']
    failures=[o for o in b['outcome_trace'] if not o['success']]
    fault_tick=failures[0]['completed_tick'] if failures else None
    before_a=[d for d in a['decision_trace'] if fault_tick is not None and tick(d)<fault_tick]
    before_b=[d for d in b['decision_trace'] if fault_tick is not None and tick(d)<fault_tick]
    after_b=[d for d in b['decision_trace'] if fault_tick is not None and tick(d)>=fault_tick]
    checks={'both_prefixes_reached':all(r['final']['tick']==prefix for r in records.values()),
            'one_observed_failure':len(failures)==1,
            'control_has_no_failure':all(o['success'] for o in a['outcome_trace']),
            'identical_decisions_before_outcome':bool(before_a) and before_a==before_b,
            'actual_actuator_fault':any(e['kind']=='grasp_actuator_fault_started' for e in b['scenario_events']),
            'redecided_after_outcome':bool(after_b),
            'source_unchanged':before==hashes()}
    report={'schema_version':1,'scope':'7000 tick paired native prefixes; not terminal assembly or independent policy effect trial',
            'source_sha256':before,'checks':checks,'passed':all(checks.values()),'first_failure_end_tick':fault_tick,
            'pre_observation_decisions':len(before_a),'wall_s':time.perf_counter()-started,'traces':records}
    with output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(checks,flush=True)
    return 0 if report['passed'] else 1
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    raise SystemExit(run(parser.parse_args().output))

