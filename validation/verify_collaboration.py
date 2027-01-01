"""Run an end-to-end scoped collaboration episode and retain decision/physics evidence."""
import argparse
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


def source_fingerprint():
    """Retain start/end provenance, and explicitly flag a live code edit."""
    files = sorted((*ROOT.glob("src/hrc_studio/**/*.py"), *ROOT.glob("assets/workcells/*.xml")))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new trace path")
    source_before=source_fingerprint()
    session = CollaborationSession(load_config(args.config))
    started = perf_counter()
    while not session.finished:
        session.advance(1000)
        state = session.record()["collaboration"]
        print(session.tick, state["tasks"], "overlap", state["overlap_ticks"], "stops", state["safety_events"], flush=True)
    elapsed=perf_counter()-started
    source_after=source_fingerprint()
    report=session.research_record()
    report["provenance"]={"python":platform.python_version(),"mujoco":mujoco.__version__,"numpy":numpy.__version__,
        "source_sha256_at_start":source_before,"source_unchanged":source_before==source_after,
        "changed_paths":sorted(k for k in source_before.keys()|source_after.keys() if source_before.get(k)!=source_after.get(k)),
        "wall_s":elapsed}
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
    print(session.completion_reason, "wall_s", elapsed)
