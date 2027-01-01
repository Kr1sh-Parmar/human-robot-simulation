"""Verify the native adaptive-transfer episode without modifying its trace.

Checks the configured A4 interruption, declared authority costs, causal outcome
ordering, both leaders and executors available at both decisions, score changes,
physical task success and reservation release. This is a demonstration, not an
inference of broad superiority or a calibrated model of actual human leadership.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def verify(report: dict) -> dict:
    trace = report['decision_trace']
    final = report['final']['collaboration']
    events = report['task_events']
    safety = report['safety_events']
    outcomes = report['outcome_trace']
    config = report['config']
    authority = config['models']['authority']
    params = authority['parameters']
    scene = config['scene']['parameters']
    before, after = (next((d for d in trace if d['decision']['selected_action_id'] == f'A4:{agent}'), None)
                     for agent in ('human', 'robot'))
    if not before or not after:
        return {'acceptance': False, 'checks': {'both_a4_decisions_exist': False},
                'terminal_tasks': final['tasks'], 'authority_switches': sum(d['switched'] for d in trace)}

    def scores(record):
        return {e['candidate']['action_id']: e['score'] for e in record['common_evaluations'] if e['candidate']['feasible']}

    def proposals(record):
        return {p['leader_id']: p for p in record['proposals']}

    pre, post = scores(before), scores(after)
    bp, ap = proposals(before), proposals(after)
    first_tick, next_tick = before['selection']['tick'], after['selection']['tick']
    failed = next((o for o in outcomes if o['task']=='A4' and o['attempt']==1), None)
    succeeded = next((o for o in outcomes if o['task']=='A4' and o['attempt']==2), None)
    release = next((e for e in events if e['attempt_id']=='A4:1' and e['kind']=='failure_released'), None)
    verify_success = next((e for e in events if e['attempt_id']=='A4:2' and e['kind']=='verified_success'), None)
    stop = next((e for e in safety if e['kind']=='protective_stop'), None)
    resume = next((e for e in safety if e['kind']=='resume'), None)
    both_actions = {'A4:human','A4:robot'}
    both_leaders = all(set(ps) == {'human','robot'} and all(p['available'] for p in ps.values()) for ps in (bp,ap))
    same_proposals = all(ps.get('human', {}).get('decision', {}).get('selected_action_id') == 'A4:human' and
                         ps.get('robot', {}).get('decision', {}).get('selected_action_id') == 'A4:robot' for ps in (bp,ap)) if both_leaders else False
    scored = both_actions <= set(pre) and both_actions <= set(post) and all(math.isfinite(s[a]) for s in (pre,post) for a in both_actions)
    before_gain = pre['A4:human'] - pre['A4:robot'] - params['switch_cost_s'] if scored else None
    after_gain = post['A4:human'] - post['A4:robot'] - params['switch_cost_s'] if scored else None
    limit = params['hysteresis_s']
    checks = {
        'exact_adaptive_policy_and_success_duration_mode': authority['id']=='adaptive' and scene['duration_observation_mode']=='successful_only',
        'both_leaders_available_before_and_after': both_leaders,
        'both_executors_feasible_before_and_after': scored,
        'same_disagreement_proposals': same_proposals and before['disagreement'] and after['disagreement'],
        'hysteresis_retains_human_initially': before['selection']['leader_id']=='human' and before['selection']['previous_leader_id']=='human' and before['selection']['reason']=='hysteresis_keep_incumbent' and not before['switched'] and scored and 0 < before_gain <= limit,
        'configured_interruption_after_actual_first_dispatch': stop is not None and stop['tick']==scene['interruption_tick'] and stop['tick']==first_tick+1,
        'failure_observed_and_reservation_released_before_second_dispatch': bool(failed and release and stop and resume and not failed['success'] and failed['agent']=='human' and failed['completed_tick']==release['tick'] and stop['tick'] <= failed['completed_tick'] <= next_tick and resume['tick'] <= next_tick and scene['sensor_delay_ticks']==0),
        'human_common_score_increases_robot_score_unchanged': scored and post['A4:human'] > pre['A4:human'] and math.isclose(post['A4:robot'],pre['A4:robot'],abs_tol=1e-10,rel_tol=1e-10),
        'risk_driven_human_to_robot_authority_switch': after['selection']['previous_leader_id']=='human' and after['selection']['leader_id']=='robot' and after['selection']['reason']=='minimum_common_objective_with_transfer' and after['switched'] and scored and after_gain > limit,
        'actual_robot_retry_verified': bool(succeeded and verify_success and succeeded['agent']=='robot' and succeeded['success'] and next_tick < succeeded['completed_tick']==verify_success['tick']),
        'four_supported_tasks_successfully_completed': all(final['tasks'][task]=='succeeded' for task in ('A1','A2','A3','A4')) and not final['assembly_complete'],
        'no_outstanding_reservations': not final['reservations'] and not final['executor_reservations'],
        'one_protective_stop': sum(e['kind']=='protective_stop' for e in safety)==1,
        'source_unchanged': report['provenance']['source_unchanged'],
        'leader_and_executor_independent_elsewhere': any(d['selection']['leader_id']=='human' and d['decision']['selected_action_id']=='A2:robot' for d in trace)
    }
    return {'acceptance': all(checks.values()), 'checks': checks, 'first_decision_tick': first_tick, 'retry_decision_tick': next_tick,
            'before_common_scores': pre, 'after_common_scores': post, 'adjusted_robot_improvement_before': before_gain,
            'adjusted_robot_improvement_after': after_gain,'authority_switches': sum(d['switched'] for d in trace),
            'failed_outcome': failed, 'succeeded_outcome': succeeded, 'terminal_tasks': final['tasks'],
            'terminal_leader':final['leader'], 'minimum_clearance_m':final['minimum_clearance_m']}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    raw=args.trace.read_bytes()
    summary=verify(json.loads(raw))
    summary['trace_sha256']=hashlib.sha256(raw).hexdigest()
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2,allow_nan=False))
    return 0 if summary['acceptance'] else 1


if __name__=='__main__':
    raise SystemExit(main())
