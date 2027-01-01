"""Merge disjoint, identically versioned grasp matrix shards into one report."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from verify_manipulation import DESIGN_SEED, accepted, design

IDENTITY_KEYS=("python","mujoco","numpy","source_hashes","scene_sha256")


def merge(paths):
    cases=design()
    if not paths: raise ValueError("no shard files")
    results={}
    identity=None
    for path in paths:
        data=json.loads(path.read_text(encoding="utf8"))
        if data["schema_version"]!=2 or data["design_seed"]!=DESIGN_SEED or data["planned_cases"]!=cases:
            raise ValueError(f"matrix design mismatch: {path}")
        prov={key:data["provenance"][key] for key in IDENTITY_KEYS}
        if identity is None: identity=prov
        if identity!=prov: raise ValueError(f"runtime/source mismatch: {path}")
        selected=data["selected_trials"]
        if len(set(selected))!=len(selected) or any(i not in range(100) for i in selected):
            raise ValueError(f"invalid selected trial range: {path}")
        if len(data["results"])!=data["attempted"]:
            raise ValueError(f"attempt count mismatch: {path}")
        if data["run_complete"] and len(data["results"])!=len(selected):
            raise ValueError(f"complete shard length mismatch: {path}")
        for row in data["results"]:
            i=row["trial"]
            if i not in selected or i in results:
                raise ValueError(f"duplicate or unselected trial {i}: {path}")
            if any(row[key]!=value for key,value in cases[i].items()):
                raise ValueError(f"trial input mismatch {i}: {path}")
            if accepted(row["result"])!=row["acceptance_pass"]:
                raise ValueError(f"incorrect physical acceptance field {i}: {path}")
            results[i]=row
    passes=sum(row["acceptance_pass"] for row in results.values())
    complete=sorted(results)==list(range(100))
    return {"schema_version":2,"design_seed":DESIGN_SEED,"planned_cases":cases,
            "selected_trials":list(range(100)),"attempted":len(results),"successes":passes,
            "run_complete":complete,"release_100_trial_gate":complete and passes>=95,
            "provenance":identity,"source_shards":[str(p) for p in paths],
            "results":[results[i] for i in sorted(results)]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("shards",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): p.error("output already exists")
    report=merge(args.shards)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(f"{report['successes']}/{report['attempted']} accepted; gate={report['release_100_trial_gate']}")


if __name__=="__main__":
    main()
