"""Consolidate settled 11B matched native trials with verified evidence."""
from pathlib import Path
import argparse, json, hashlib
from hrc_studio.experiments.export import verified_trials
from hrc_studio.experiments.matched import read, digest, provenance
from hrc_studio.experiments.analysis import write_report

ROOT=Path(__file__).resolve().parents[1]
BLOCKS=('nominal','disturbed')
CONDITIONS=('fixed_priority','fixed_mean','fixed_risk','adaptive_risk')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists():p.error('choose new report directory')
    blocks={}; lines=['# Final matched native engineering pilot (Phase 11B)','', 'Frozen design and outcome criteria: `validation/final_evaluation_protocol_20261221.md`. All rows retained; paired intervals are descriptive only. Four supported tasks, not full assembly.','']
    verified={}
    for block in BLOCKS:
        path=ROOT/'validation/results'/f'final_evaluation_{block}_20261221'
        manifest=read(path/'manifest.json');mh, trials=verified_trials(path)
        assert manifest['provenance']==provenance(), 'source/runtime has changed since native trial'
        assert len(trials)==8 and {t['seed'] for t,_,_ in trials}=={916703,916729}
        assert {t['condition'] for t,_,_ in trials}==set(CONDITIONS)
        assert all(payload is not None for _,payload,_ in trials), 'missing declared trial'
        frame_count=0;rows=[]
        for t,payload,sha in trials:
            status=payload['status'];m=payload.get('metrics',{});trace=payload.get('trace',{})
            frames=trace.get('offline_physical_trajectory',[])
            for f in frames:
                body=dict(f);expected=body.pop('replay_sha256');assert digest(body)==expected;frame_count+=1
            if status=='executed':assert frames and frames[0]['tick']==0 and frames[-1]['tick']==trace['final']['tick']
            rows.append({'condition':t['condition'],'seed':t['seed'],'status':status,'metrics':m,'wall_s':payload['wall_s'],'sha256_envelope_file':sha,'frames':len(frames)})
        verified[block]={'path':str(path.relative_to(ROOT)),'manifest_sha256':mh,'manifest_file_sha256':hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest(),'trials':rows,'verified_replay_digest_count':frame_count}
    a.output.mkdir(parents=True)
    for block in BLOCKS:
        spec=verified[block];analysis=write_report(ROOT/spec['path'],a.output/block,alpha=.9,failure_penalty_s=10.,incomplete_task_penalty_s=30.)
        spec['analysis']=analysis;blocks[block]=spec
        lines.extend([f'## {block.title()} block','', '| Policy | Seed | Status | Completed scope | Simulated seconds | Failed attempts | Stops | Authority switches | Locks |', '|---|---:|---|---|---:|---:|---:|---:|---:|'])
        for x in spec['trials']:
            m=x['metrics'];t=m.get('simulated_s');ts='—' if t is None else f'{t:.3f}'
            lines.append(f"| {x['condition']} | {x['seed']} | {x['status']} | {m.get('supported_scope_complete','—')} | {ts} | {m.get('failed_attempts','—')} | {m.get('protective_stops','—')} | {m.get('authority_transfers','—')} | {m.get('reservations_remaining','—')} |")
        lines.extend(['','Paired comparisons (B − A, seconds):','','| A | B | Paired completed | Mean time delta | Descriptive 95% bootstrap interval | Mean bounded loss delta | Standardized paired loss effect |','|---|---|---:|---:|---|---:|---:|'])
        def fmt(x):return '—' if x is None else f'{x:.3f}'
        for x in analysis['comparisons']:
            time=x['completion_time_delta_s'];loss=x['loss_delta_s'];ci=time['bootstrap_95_interval'];interval='—' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'
            lines.append(f"| {x['a']} | {x['b']} | {x['both_scope_complete_pairs']} | {fmt(time['mean'])} | {interval} | {fmt(loss['mean'])} | {fmt(loss['paired_standardized_dz'])} |")
        lines.extend(['',f"All {len(spec['trials'])} envelopes checked against the frozen manifest; {spec['verified_replay_digest_count']} recorded pose digests checked. Full analytical JSON includes empirical upper-tail CVaR, all pair records, missing/technical counts and independent safety indicators.",''])
    rows=[r for b in blocks.values() for r in b['trials']]
    result={'design_blocks':blocks,'expected':16,'retained':len(rows),'executed':sum(r['status']=='executed' for r in rows),'technical_failures':sum(r['status']!='executed' for r in rows),'scope_completed':sum(r['metrics'].get('supported_scope_complete',False) for r in rows),'full_assembly_completed':sum(r['metrics'].get('assembly_complete',False) for r in rows),'failed_attempts':sum(r['metrics'].get('failed_attempts',0) for r in rows),'protective_stops':sum(r['metrics'].get('protective_stops',0) for r in rows),'reservations_remaining':sum(r['metrics'].get('reservations_remaining',0) for r in rows),'minimum_monitored_clearance_m':min((r['metrics']['minimum_clearance_m'] for r in rows if r['status']=='executed'),default=None),'pose_digests':sum(b['verified_replay_digest_count'] for b in blocks.values())}
    lines.extend(['## Interpretation bounds','','These are synthetic, seed-paired engineering experiments. Two seeds and a deterministic physical model cannot establish statistical significance, population effect size, robust tail risk, or worker-level inference. Authority switches need not imply improved allocation, and an initial assignment is recorded separately by policy traces rather than assumed human-to-robot transfer. Both blocks differ in worker and disturbances; no isolated cross-block causal model comparison. Inspect candidate and outcome traces before attributing performance differences.',''])
    with (a.output/'evaluation.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    with (a.output/'evaluation.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    print(json.dumps({k:v for k,v in result.items() if k!='design_blocks'},indent=2))
if __name__=='__main__':main()
