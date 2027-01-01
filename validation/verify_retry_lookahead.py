"""Native intrusion checkpoint: verify actual causal re-decision after failure.

Stop just after the second A2 attempt is admitted. This is deliberately a
checkpoint, not a successful terminal episode or an algorithm superiority claim.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco
import numpy
from hrc_studio.config import load_config
from hrc_studio.collaboration import CollaborationSession

ROOT = Path(__file__).resolve().parents[1]


def fingerprints():
    paths = sorted(
        list(ROOT.glob("src/hrc_studio/**/*.py"))
        + [p for p in ROOT.glob("assets/**/*") if p.is_file()]
        + list(ROOT.glob("configs/assembly_collaboration_retry_lookahead.json"))
        + [Path(__file__).resolve()]
    )
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main(output):
    if output.exists():
        raise FileExistsError(output)
    before = fingerprints()
    start = perf_counter()
    session = CollaborationSession(load_config(ROOT / "configs/assembly_collaboration_retry_lookahead.json"))
    samples = []
    previous_decisions = 0
    previous_outcomes = 0
    previous_belief_tick = None
    while session.tick < 3000 and not session.finished:
        session.advance(1)
        belief = session.belief
        # Distinguish a new physical outcome from periodic public observation
        # updates. Read the belief already updated by the scheduler; do not
        # call the observation pipeline out of its normal cadence.
        current_belief_tick = belief.tick if belief is not None else None
        if (len(session.decisions) != previous_decisions or len(session.outcomes) != previous_outcomes
                or (current_belief_tick is not None and current_belief_tick != previous_belief_tick
                    and session.outcomes)):
            estimate = next(e for e in belief.estimates if (e.agent_id, e.task_id) == ("robot", "A2"))
            samples.append({"physics_tick": session.tick, "belief_tick": belief.tick,
                            "decisions": len(session.decisions), "outcomes": len(session.outcomes),
                            "estimate": asdict(estimate)})
        previous_decisions = len(session.decisions)
        previous_outcomes = len(session.outcomes)
        previous_belief_tick = current_belief_tick
        if (len(session.decisions) >= 2 and any(a.id == "A2:2" for a in session.coordinator.attempts)):
            break
    report = session.research_record()
    decisions = report["decision_trace"]
    outcomes = report["outcome_trace"]
    ledger = report["task_events"]
    failures = [x for x in outcomes if x["task"] == "A2" and x["attempt"] == 1 and not x["success"]]
    first = next((x["decision"] for x in decisions if x["decision"]["selected_action_id"] == "A2:robot"), {})
    retry = decisions[1]["decision"] if len(decisions) >= 2 else {}
    fail_tick = failures[0]["completed_tick"] if failures else None
    before_delivery = [x for x in samples if fail_tick is not None and x["outcomes"] == 1
                       and x["belief_tick"] < fail_tick + session.delay]
    after_delivery = [x for x in samples if fail_tick is not None and x["belief_tick"] >= fail_tick + session.delay]
    checks = {
        "configured_lookahead": session.policy.policy_id == "retry_lookahead",
        "selected_first_with_backup": first.get("policy_id") == "retry_lookahead" and
            "('A2:robot', 'A2:robot')" in first.get("reason", ""),
        "actual_failed_first_attempt": bool(failures),
        "prior_unchanged_before_delayed_outcome": bool(before_delivery) and
            all(abs(x["estimate"]["failure_probability"] - .1) < 1e-12 for x in before_delivery),
        "posterior_updates_only_after_delivery": bool(after_delivery) and
            all(abs(x["estimate"]["failure_probability"] - 2./11.) < 1e-12 for x in after_delivery),
        "retry_selected_without_unavailable_third_attempt": retry.get("policy_id") == "retry_lookahead" and
            retry.get("selected_action_id") == "A2:robot" and "('A2:robot', None)" in retry.get("reason", ""),
        "retry_dispatched_after_failure_released": any(e["attempt_id"] == "A2:1" and e["kind"] == "failure_released" for e in ledger)
            and any(e["attempt_id"] == "A2:2" and e["kind"] == "dispatch" and e["tick"] > fail_tick
                    for e in ledger) if fail_tick is not None else False,
        "no_masked_action_scored": all(e["score"] is None for d in decisions for e in d["decision"]["evaluations"]
                                     if not e["candidate"]["feasible"]),
    }
    after = fingerprints()
    checks["source_unchanged"] = before == after
    report.update({"checkpoint_only": True, "checkpoint_acceptance": all(checks.values()),
                   "checks": checks, "belief_samples": samples,
                   "provenance": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                                  "numpy": numpy.__version__, "source_sha256": before,
                                  "source_unchanged": before == after, "wall_s": perf_counter()-start}})
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps({"tick": session.tick, "checks": checks, "decisions": [(x["decision"]["tick"], x["decision"]["reason"]) for x in decisions], "wall_s": report["provenance"]["wall_s"]}, indent=2))
    return 0 if report["checkpoint_acceptance"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(main(parser.parse_args().output))
