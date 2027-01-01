"""Predeclared scenario-robustness matrix, run isolated native physics trials.
Unlike the allocation-only matched design, scenario factors may differ between
conditions, but the worker-model comparison is paired within each condition.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import multiprocessing
import re

from hrc_studio.config import parse_config
from hrc_studio.experiments.matched import (
    atomic_write, digest, exclusive_run, provenance, read, _execute_trial, _load_result,
)


def parse_design(raw):
    if set(raw) != {"schema_version", "purpose", "calibration", "cases"} or raw["schema_version"] != 1:
        raise ValueError("invalid robustness design")
    trials = []
    ids = set()
    factors = {}
    for case in raw["cases"]:
        if set(case) != {"id", "condition", "worker_model", "question", "config"}:
            raise ValueError("invalid case fields")
        if not re.fullmatch("[a-z][a-z0-9_]{0,63}", case["id"]) or case["id"] in ids:
            raise ValueError("invalid or duplicate case ID")
        ids.add(case["id"])
        if not case["question"].strip():
            raise ValueError("case must state a research question")
        c = parse_config(case["config"])
        if c.scene_id != "assembly_collaboration_demo" or c.backend != "mujoco" or c.timestep_ns != 2_000_000:
            raise ValueError("native collaboration with fixed 2 ms timestep required")
        cfg = c.to_dict()
        worker = cfg["models"].get("human_behaviour", {})
        if worker.get("id") != {"synthetic":"synthetic_worker","empirical":"empirical_timing_worker"}.get(case["worker_model"]):
            raise ValueError("worker-model metadata mismatch")
        # Require only the human behaviour model and display label to vary within a condition.
        fixed = {k: v for k, v in cfg.items() if k != "name"}
        fixed["models"] = {k:v for k,v in fixed["models"].items() if k != "human_behaviour"}
        signature = digest(fixed)
        prior = factors.setdefault(case["condition"], {"signature":signature,"workers":set()})
        if prior["signature"] != signature or case["worker_model"] in prior["workers"]:
            raise ValueError("worker-model comparisons must be matched and unique")
        prior["workers"].add(case["worker_model"])
        trials.append({**case, "seed":c.seed, "config":cfg, "config_sha256":c.fingerprint})
    if len(factors) < 2 or any(x["workers"] != {"synthetic","empirical"} for x in factors.values()):
        raise ValueError("need both worker models in >=2 conditions")
    return trials


def acceptance(payload):
    if payload["status"] != "executed":
        return {"executed":False, "passed":False}
    trace = payload["trace"]
    final = trace["final"]
    metrics = payload["metrics"]
    trial = payload["trial"]
    c = trial["config"]
    state = final["collaboration"]
    ticks = final["tick"]
    events = trace["scenario_events"]
    kinds = {e["kind"] for e in events}
    checks = {
        "executed":True,
        "matched_config":trace["config_sha256"] == trial["config_sha256"],
        "bounded":0 < ticks <= c["physics"]["max_steps"],
        "terminal":bool(metrics["terminal_reason"]),
        "no_task_reservations":not state["reservations"],
        "no_executor_reservations":not state["executor_reservations"],
        "no_false_full_assembly":not state["assembly_complete"],
        "no_protective_stop":metrics["protective_stops"] == 0,
        "human_absence_observed":"human_unavailable" in kinds,
    }
    if trial["condition"] == "recoverable":
        checks.update(
            physical_fault_injected={"grasp_actuator_fault_started","grasp_actuator_fault_finished"} <= kinds,
            failed_attempt_recorded=metrics["failed_attempts"] >= 1,
            return_observed="human_available" in kinds,
            scoped_completion=metrics["supported_scope_complete"] and metrics["tasks_completed"]==3,
            native_worker_pacing=bool(trace["private_worker_trace"]),
        )
    elif trial["condition"] == "missing_deadline":
        checks.update(
            explicit_deadline=ticks==c["physics"]["max_steps"] and metrics["terminal_reason"]=="episode limit reached",
            no_dispatch_completion=metrics["attempts"]==0 and metrics["tasks_completed"]==0 and not trace["decision_trace"],
            no_false_scoped_completion=not metrics["supported_scope_complete"],
        )
    else:
        checks["known_acceptance_condition"]=False
    checks["passed"]=all(checks.values())
    return checks


def run(raw, out, workers=2):
    trials = parse_design(raw)
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_run(out):
        manifest = {"schema_version":1, "design":raw, "trials":trials, "provenance":provenance(),
                    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "trajectory_interval_ticks":500}
        mh = digest(manifest)
        mf = out/"manifest.json"
        if mf.exists():
            if read(mf) != manifest: raise RuntimeError("holdout changed")
        else:
            if any(out.glob("*.json")): raise RuntimeError("unidentified prior results")
            atomic_write(mf,manifest)
        results={}
        pending=[]
        for t in trials:
            dest=out/(t["id"]+".json")
            if dest.exists():
                results[t["id"]]=_load_result(dest,t,mh)
            else:
                pending.append(t)
        def summary():
            rows=[]
            for t in trials:
                p=results.get(t["id"])
                if p:
                    row={"id":t["id"],"condition":t["condition"],"worker_model":t["worker_model"],"seed":t["seed"],
                         "status":p["status"],"wall_s":p["wall_s"],"acceptance":acceptance(p)}
                    row.update({k:p[k] for k in ("metrics","error","error_type") if k in p})
                    rows.append(row)
            complete=len(rows)==len(trials)
            report={"manifest_sha256":mh,"planned":len(trials),"retained":len(rows),"complete":complete,
                    "passed":complete and all(r["acceptance"]["passed"] for r in rows),"rows":rows}
            atomic_write(out/"summary.json",report)
            return report
        summary()
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            futures={pool.submit(_execute_trial,t,mh,manifest["provenance"],out/"pause.request",500):t for t in pending}
            for future in as_completed(futures):
                t=futures[future]; p=future.result()
                if p is None: continue
                if p["trial"] != t or p["manifest_sha256"] != mh or provenance()!=manifest["provenance"]:
                    raise RuntimeError("trial identity or frozen source mismatch")
                atomic_write(out/(t["id"]+".json"),{"payload":p,"sha256":digest(p)})
                results[t["id"]]=p
                print(t["id"],p["status"],acceptance(p),flush=True)
                summary()
        return summary()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=2,choices=range(1,5))
    args=parser.parse_args()
    result=run(read(args.design),args.output,args.workers)
    raise SystemExit(0 if result["passed"] else 1)
