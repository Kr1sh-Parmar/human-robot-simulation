"""Verified offline research exports and paired seed-level pilot summaries.

Private model state is excluded unless separately and explicitly requested.
These are synthetic episode observations, never independent human subjects.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from itertools import combinations

from .matched import design, digest, read, _load_result, atomic_write, metrics

SCHEMA_VERSION = 1
METRICS = ('terminal_reason','assembly_complete','supported_scope_complete','tasks_completed','supported_tasks',
           'simulated_s','attempts','failed_attempts','authority_transfers','protective_stops','minimum_clearance_m',
           'overlap_s','reservations_remaining')
IDENTITY = ('trial_id','condition','seed')


def verified_trials(directory):
    folder = Path(directory)
    if (folder / '.run.lock').exists():
        raise RuntimeError('active or stale run lock; export only a settled checkpoint')
    manifest = read(folder / 'manifest.json')
    if manifest.get('schema_version') != 1 or manifest['trials'] != design(manifest['design']):
        raise ValueError('manifest trial design mismatch')
    manifest_hash = digest(manifest)
    data = []
    for trial in manifest['trials']:
        p = folder / (trial['id']+'.json')
        if p.exists():
            payload = _load_result(p, trial, manifest_hash)
            status = payload['status']
            if status == 'executed':
                trace = payload['trace']
                if trace['config_sha256'] != trial['config_sha256'] or trace['config'] != trial['config']:
                    raise ValueError('trace configuration mismatch')
                if payload['metrics'] != metrics(trace):
                    raise ValueError('trace metric mismatch')
            elif status != 'technical_failure':
                raise ValueError('unknown trial status')
            data.append((trial, payload, hashlib.sha256(p.read_bytes()).hexdigest()))
        else:
            data.append((trial, None, None))
    if (folder / ".run.lock").exists():
        raise RuntimeError("run locked during export read")
    return manifest_hash, data


def _distribution(values, *, seed=20261221, draws=2000):
    n=len(values)
    if not n:
        return {'n':0,'mean':None,'median':None,'sample_sd':None,'bootstrap_95_interval':None}
    result={'n':n,'mean':statistics.fmean(values),'median':statistics.median(values),
            'sample_sd':statistics.stdev(values) if n>1 else None,'bootstrap_95_interval':None}
    if n>1:
        rng=random.Random(seed)
        boot=sorted(statistics.fmean(rng.choices(values,k=n)) for _ in range(draws))
        result['bootstrap_95_interval']=[boot[math.floor(.025*(draws-1))],boot[math.ceil(.975*(draws-1))]]
    return result


def paired_analysis(data):
    """B−A seed-matched differences; time only for both completed scopes.

    Technical failures and not-run trials are explicitly counted. A technical
    failure is not silently treated as a physical failure or zero duration.
    Bootstrap intervals are descriptive pilot estimates, unavailable for n<2.
    """
    by={(trial['condition'],trial['seed']):p for trial,p,_ in data}
    conditions=sorted({k[0] for k in by}); seeds=sorted({k[1] for k in by})
    comparisons=[]
    for a,b in combinations(conditions,2):
        pairs=[]; completed=[]; stops=[]; transfers=[]; completion=[]
        for seed in seeds:
            pa,pb=by[(a,seed)],by[(b,seed)]
            sa=pa['status'] if pa else 'not_run'; sb=pb['status'] if pb else 'not_run'
            row={'seed':seed,'a_status':sa,'b_status':sb,'scope_completion_delta':None,'completion_time_delta_s':None}
            if sa==sb=='executed':
                ma,mb=pa['metrics'],pb['metrics']
                delta=int(mb['supported_scope_complete'])-int(ma['supported_scope_complete'])
                row['scope_completion_delta']=delta; completion.append(delta)
                stops.append(mb['protective_stops']-ma['protective_stops'])
                transfers.append(mb['authority_transfers']-ma['authority_transfers'])
                if ma['supported_scope_complete'] and mb['supported_scope_complete']:
                    t=mb['simulated_s']-ma['simulated_s']; completed.append(t); row['completion_time_delta_s']=t
            pairs.append(row)
        comparisons.append({'a':a,'b':b,'planned_pairs':len(seeds),'executed_pairs':len(completion),
            'both_scope_complete_pairs':len(completed),'pairs':pairs,
            'scope_completion_delta':_distribution(completion),'completion_time_delta_s':_distribution(completed),
            'protective_stop_delta':_distribution(stops),'authority_transfer_delta':_distribution(transfers)})
    return {'schema_version':SCHEMA_VERSION,'unit':'matched simulation seed, not human subject','contrast':'B minus A',
            'time_rule':'Only pairs with both supported scopes complete; no imputation. Technical/missing pairs counted separately.',
            'bootstrap':{'seed':20261221,'draws':2000,'method':'paired seed resampling percentile, descriptive only'},
            'comparisons':comparisons}


def export_run(directory, output, *, include_private=False):
    """Build versioned relational CSVs after validating original trace envelopes."""
    source_hash,data=verified_trials(directory)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rows={name:[] for name in ('trials','outcomes','decisions','evaluations','events','proposals','offline_physical_trajectory')}
    private=[]
    private_scenario=[]
    for trial,payload,_ in data:
        key={'trial_id':trial['id'],'condition':trial['condition'],'seed':trial['seed']}
        status=payload['status'] if payload else 'not_run'
        rows['trials'].append({**key,'status':status,'config_sha256':trial['config_sha256'],
            'error_type':payload.get('error_type') if payload else None,
            'error':payload.get('error') if payload else None,**(payload['metrics'] if status=='executed' else {})})
        if status!='executed': continue
        report=payload['trace']
        for outcome in report['outcome_trace']:
            rows['outcomes'].append({**key,**outcome})
        for i,arbitration in enumerate(report['decision_trace']):
            d=arbitration['decision']; selection=arbitration['selection']
            decision_key={**key,'decision_index':i,'tick':d['tick']}
            rows['decisions'].append({**decision_key,'policy_id':d['policy_id'],'leader_id':d['leader_id'],
                'selected_action_id':d['selected_action_id'],'decision_reason':d['reason'],
                'authority_mode':selection['policy_id'],'previous_leader_id':selection['previous_leader_id'],
                'authority_reason':selection['reason'],'switched':arbitration['switched'],'disagreement':arbitration['disagreement']})
            def evals(items,role):
                for item in items:
                    rows['evaluations'].append({**decision_key,'evaluation_role':role,**item['candidate'],
                        **{k:item[k] for k in ('expected_loss','tail_loss','score')}})
            evals(d['evaluations'],'selected_proposal')
            evals(arbitration['common_evaluations'],'common_objective')
            for proposal in arbitration['proposals']:
                pr=proposal['decision']
                rows['proposals'].append({**decision_key,**{k:v for k,v in proposal.items() if k!='decision'},
                    'policy_id':pr['policy_id'] if pr else None,'selected_action_id':pr['selected_action_id'] if pr else None})
                if pr: evals(pr['evaluations'],'proposal_'+proposal['leader_id'])
        for group in ('task_events','workspace_events','intrusion_events','safety_events','scenario_events'):
            for i,event in enumerate(report.get(group,[])):
                rows['events'].append({**key,'event_group':group,'event_index':i,'tick':event['tick'],
                    'kind':event.get('kind',event.get('stage','unknown')),'detail_json':json.dumps(event,sort_keys=True,allow_nan=False)})
        for sample in report.get('offline_physical_trajectory',[]):
            rows['offline_physical_trajectory'].append({**key, **{k:sample[k] for k in ('tick','time_s','state_sha256','contacts','leader','minimum_clearance_m')},
                **{k+'_json':json.dumps(sample[k],sort_keys=True,allow_nan=False) for k in ('qpos','qvel','body_positions','tasks','active')}})
        if include_private:
            private.extend({**key,'private_worker_record':r} for r in report.get('private_worker_trace',[]))
            private_scenario.extend({**key,'private_scenario_record':r} for r in report.get('private_scenario_trace',[]))
    columns={
        'trials':IDENTITY+('status','config_sha256','error_type','error')+METRICS,
        'outcomes':IDENTITY+('agent','task','attempt','completed_tick','duration_s','success'),
        'decisions':IDENTITY+('decision_index','tick','policy_id','leader_id','selected_action_id','decision_reason','authority_mode','previous_leader_id','authority_reason','switched','disagreement'),
        'evaluations':IDENTITY+('decision_index','tick','evaluation_role','action_id','kind','task_id','executor_id','feasible','rejection_reason','expected_loss','tail_loss','score'),
        'proposals':IDENTITY+('decision_index','tick','leader_id','available','expected_loss','tail_loss','common_score','switch_cost','adjusted_score','reason','policy_id','selected_action_id'),
        'events':IDENTITY+('event_group','event_index','tick','kind','detail_json'),
        'offline_physical_trajectory':IDENTITY+('tick','time_s','state_sha256','contacts','leader','minimum_clearance_m','qpos_json','qvel_json','body_positions_json','tasks_json','active_json')}
    for name,fields in columns.items():
        with (output/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader(); writer.writerows(rows[name])
    atomic_write(output/'paired_analysis.json',paired_analysis(data))
    if include_private:
        atomic_write(output/'private_worker_trace.json',{'schema_version':SCHEMA_VERSION,'private':True,'records':private})
        atomic_write(output/'private_scenario_trace.json',{'schema_version':SCHEMA_VERSION,'private':True,'records':private_scenario})
    manifest={'schema_version':SCHEMA_VERSION,'source_manifest_sha256':source_hash,
              'source_trials':{t['id']:sha for t,_,sha in data},'row_counts':{k:len(v) for k,v in rows.items()},
              'private_exported':include_private,'offline_trajectory_boundary':'Physical truth for offline verification; not permitted policy observations.', 'units':{'seed':'uint64','tick':'physics tick','duration_s':'second','minimum_clearance_m':'metre'},
              'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    atomic_write(output/'export_manifest.json',manifest)
    return manifest
