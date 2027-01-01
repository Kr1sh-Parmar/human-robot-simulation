"""Offline, seed-paired statistical analysis with explicit censoring and loss.

Outcomes are synthetic simulation episodes, not independently sampled people.
Safety remains a separate hard constraint; loss is an analysis convention.
"""
from __future__ import annotations
import csv
import hashlib
import html
import itertools
import math
from pathlib import Path
import statistics
from .matched import atomic_write
from .export import verified_trials, _distribution
from ..decision.risk import WeightedLoss, weighted_upper_cvar


def empirical_cvar(values, alpha=.9):
    values=tuple(values)
    if not values: return None
    return weighted_upper_cvar(tuple(WeightedLoss(float(v),1/len(values)) for v in values),alpha)


def _effect(values):
    result=_distribution(values)
    sd=result['sample_sd']; n=result['n']
    result['paired_standardized_dz']=result['mean']/sd if sd and n>=2 else None
    result['negative_count']=sum(x<0 for x in values)
    result['zero_count']=sum(x==0 for x in values)
    result['positive_count']=sum(x>0 for x in values)
    return result


def _settings(t):
    conf=t['config']; return {'authority_mode':conf['scene']['parameters']['authority_mode'],
                             'allocation':conf['models']['allocation']}


def _flatten(value, prefix=''):
    if isinstance(value,dict):
        return {key: item for k,v in value.items() for key,item in _flatten(v, f'{prefix}.{k}' if prefix else k).items()}
    return {prefix:value}


def _contrast(a,b):
    x,y=_flatten(a),_flatten(b)
    changes=[{'factor':k,'a':x.get(k),'b':y.get(k)} for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k)]
    label='multi_factor'
    if len(changes)==1:
        c=changes[0]; p,q=c['a'],c['b']
        label='single_factor'
        if type(p) in (int,float) and type(q) in (int,float):
            label='numeric_sensitivity'
            if c['factor'].endswith('risk_weight') and (p==0)!=(q==0): label='risk_weight_ablation'
    return {'classification':label,'changes':changes}


def summarize(data, *, alpha=.9, failure_penalty_s=10., incomplete_task_penalty_s=30.):
    """Analyze raw verified trial payloads, including missing/technical rows.

    Loss = actual completion time if scope complete, else declared episode
    horizon (never reward early failure), plus fixed costs per failed attempt
    and unfinished *supported* task. No safety violation is traded for reward;
    stops, reservations and separation are independent metrics. Technical
    failures have no physical loss and stay explicitly counted. Penalty is
    applied uniformly across conditions regardless of policy-internal costs.
    """
    if type(alpha) not in (float,int) or not math.isfinite(alpha) or not 0<=alpha<1: raise ValueError('alpha must be in [0,1)')
    for v in (failure_penalty_s,incomplete_task_penalty_s):
        if type(v) not in (int,float) or not math.isfinite(v) or v<0: raise ValueError('penalties must be nonnegative finite seconds')
    cases={}; settings={}; by={}
    for trial,payload,_ in data:
        cond,seed=trial['condition'],trial['seed']
        if (cond,seed) in by: raise ValueError('duplicate matched replication')
        new_setting=_settings(trial)
        if cond in settings and settings[cond]!=new_setting: raise ValueError('condition settings differ between seeds')
        settings[cond]=new_setting
        status=payload['status'] if payload else 'not_run'
        row={'trial_id':trial['id'],'condition':cond,'seed':seed,'status':status,'scope_complete':None,
             'elapsed_s':None,'loss_s':None,'failed_attempts':None,'protective_stops':None,'authority_transfers':None,'minimum_clearance_m':None,'reservations_remaining':None}
        if status=='executed':
            m=payload['metrics']; horizon=trial['config']['physics']['max_steps']*trial['config']['physics']['timestep_ns']/1e9
            incomplete=max(0,m['supported_tasks']-m['tasks_completed'])
            # A final verification failure may mean all ledger tasks succeeded
            # but assembly was not safe/complete; charge one incomplete unit.
            if not m['supported_scope_complete']: incomplete=max(incomplete,1)
            base_time=m['simulated_s'] if m['supported_scope_complete'] else max(m['simulated_s'],horizon)
            row.update(scope_complete=m['supported_scope_complete'],elapsed_s=m['simulated_s'],
                loss_s=base_time+failure_penalty_s*m['failed_attempts']+incomplete_task_penalty_s*incomplete,
                failed_attempts=m['failed_attempts'],protective_stops=m['protective_stops'],authority_transfers=m['authority_transfers'],
                minimum_clearance_m=m['minimum_clearance_m'],reservations_remaining=m['reservations_remaining'])
        elif status not in ('not_run','technical_failure'): raise ValueError('unrecognized trial status')
        by[(cond,seed)]=row;cases.setdefault(cond,[]).append(row)
    conditions=[]
    for cond,all_rows in sorted(cases.items()):
        executed=[r for r in all_rows if r['status']=='executed']; completed=[r for r in executed if r['scope_complete']]
        values=[r['loss_s'] for r in executed]
        condition={'condition':cond,'settings':settings[cond],'planned':len(all_rows),'executed':len(executed),
            'technical_failure':sum(r['status']=='technical_failure' for r in all_rows),'not_run':sum(r['status']=='not_run' for r in all_rows),
            'scope_completed':len(completed),'scope_incomplete':len(executed)-len(completed),
            'scope_completion_fraction_executed':len(completed)/len(executed) if executed else None,
            'completion_time_s':_distribution([r['elapsed_s'] for r in completed]),'loss_s':_distribution(values),
            'empirical_upper_cvar_s':empirical_cvar(values,alpha),'loss_maximum_s':max(values) if values else None,
            'protective_stops_total':sum(r['protective_stops'] for r in executed),
            'failed_attempts_total':sum(r['failed_attempts'] for r in executed),
            'reservations_remaining_total':sum(r['reservations_remaining'] for r in executed),
            'minimum_clearance_m':min((r['minimum_clearance_m'] for r in executed if r['minimum_clearance_m'] is not None),default=None)}
        conditions.append(condition)
    comparisons=[]
    for a,b in itertools.combinations(sorted(cases),2):
        sa={r['seed'] for r in cases[a]}; sb={r['seed'] for r in cases[b]}
        if sa!=sb: raise ValueError('unmatched planned seed sets')
        rows=[]; loss=[]; time=[]; complete=[]; stops=[]; transfers=[]
        for seed in sorted(sa):
            x,y=by[(a,seed)],by[(b,seed)]
            p={'seed':seed,'a_status':x['status'],'b_status':y['status'],'loss_delta_s':None,'completion_time_delta_s':None}
            if x['status']==y['status']=='executed':
                d=y['loss_s']-x['loss_s'];loss.append(d);p['loss_delta_s']=d
                complete.append(int(y['scope_complete'])-int(x['scope_complete']))
                stops.append(y['protective_stops']-x['protective_stops']);transfers.append(y['authority_transfers']-x['authority_transfers'])
                if x['scope_complete'] and y['scope_complete']:
                    d=y['elapsed_s']-x['elapsed_s'];time.append(d);p['completion_time_delta_s']=d
            rows.append(p)
        comparisons.append({'a':a,'b':b,**_contrast(settings[a],settings[b]),'planned_pairs':len(sa),
            'executed_pairs':len(loss),'both_scope_complete_pairs':len(time),'pairs':rows,
            'loss_delta_s':_effect(loss),'completion_time_delta_s':_effect(time),'scope_completion_delta':_effect(complete),
            'protective_stop_delta':_effect(stops),'authority_transfer_delta':_effect(transfers)})
    return {'schema_version':1,'replication_unit':'simulation seed (not independent human participants)',
        'warning':'Descriptive pilot; empirical tail estimates and bootstrap intervals with very few or deterministic seeds do not support general inference.',
        'loss_definition':{'failure_penalty_s':failure_penalty_s,'incomplete_task_penalty_s':incomplete_task_penalty_s,'alpha':alpha,
            'incomplete_time':'declared episode horizon or actual elapsed, whichever greater','technical_failure':'count separately; no fabricated loss',
            'safety':'reported independently; not a reward tradeoff'},
        'conditions':conditions,'comparisons':comparisons,'trial_rows':[by[k] for k in sorted(by)]}


def _format(v): return '—' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)


def write_report(run_dir, output, **options):
    manifest_hash, data=verified_trials(run_dir)
    result=summarize(data,**options);result['source_manifest_sha256']=manifest_hash
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    atomic_write(dest/'analysis.json',result)
    with (dest/'trial_losses.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['trial_rows'][0]));writer.writeheader();writer.writerows(result['trial_rows'])
    # Self-contained offline analytical plot. Bars are scaled to the actual
    # measured loss mean and use a shared zero origin, with exact values shown.
    cond=result['conditions']; maximum=max((x['loss_maximum_s'] or 0 for x in cond),default=0) or 1.
    entries=[]
    for x in cond:
        mean=x['loss_s']['mean']; tail=x['empirical_upper_cvar_s']
        label=html.escape(x['condition']); width=100*(mean or 0)/maximum; tw=100*(tail or 0)/maximum
        entries.append(f'<p><strong>{label}</strong> · {x["scope_completed"]}/{x["executed"]} executed scopes complete · {x["not_run"]} missing · {x["technical_failure"]} technical failures</p>'
            f'<div class="track"><div class="mean" style="width:{width:.5f}%"></div></div><small>Mean loss {_format(mean)} s</small>'
            f'<div class="track"><div class="tail" style="width:{tw:.5f}%"></div></div><small>Empirical CVaR {_format(tail)} s</small>')
    changes=[]
    for x in result['comparisons']:
        delta=x['loss_delta_s'];ci=delta['bootstrap_95_interval']
        changes.append('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in (x['a'],x['b'],x['classification'],x['executed_pairs'],_format(delta['mean']),_format(ci),_format(delta['paired_standardized_dz'])))+'</tr>')
    body='''<!doctype html><html lang="en"><meta charset="utf-8"><title>HRC paired research analysis</title><style>
body{font:16px system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 24px;color:#192b3a;background:#f6f8fa}h1{font-size:28px}h2{margin-top:28px}small{display:block;color:#354b5a;margin-top:3px}.track{height:16px;background:#e4e9ed;border-radius:3px;margin-top:7px}.mean{height:100%;background:#285b82}.tail{height:100%;background:#a65c21}table{border-collapse:collapse;width:100%;background:white;font-size:14px}th,td{padding:8px;border-bottom:1px solid #d4dce2;text-align:left;overflow-wrap:anywhere}p{line-height:1.5}.note{border-left:4px solid #a65c21;padding-left:12px}</style><body>'''
    body+=f'<h1>Matched simulation analysis</h1><p class="note">{html.escape(result["warning"])}</p><h2>Realized analysis loss (seconds)</h2><p>Shared axis: 0 to {maximum:.3f} s. Failure and incomplete-task penalties are uniform analysis conventions, not policy settings.</p>'+''.join(entries)
    body+='<h2>Paired contrasts (B − A)</h2><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in ('A','B','Contrast','Executed pairs','Mean loss Δ (s)','Bootstrap interval (s)','Paired dz'))+'</tr></thead><tbody>'+''.join(changes)+'</tbody></table><p>Missing and technical failures are counted separately; no physical loss imputed. Time comparisons only include pairs with both scopes complete. Safety remains an independent outcome.</p></body></html>'
    (dest/'analysis.html').write_text(body,encoding='utf-8')
    atomic_write(dest/'analysis_manifest.json',{'schema_version':1,'source_manifest_sha256':manifest_hash,'source_trials':{t['id']:sha for t,_,sha in data},'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}})
    return result
