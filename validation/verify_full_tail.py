"""End-to-end validation of the bounded A1/A2 tail overlap full assembly.

Run against a frozen project copy; output may be outside that copy.
The validator samples the native clock and geometry, never commands agents.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from hrc_studio.collaboration import CollaborationSession
from hrc_studio.config import load_config
from hrc_studio.task.verification import verify_placement


ROOT = Path(__file__).resolve().parents[1]


def fingerprint():
    """Hash all copied native inputs and code, excluding generated caches."""
    paths = [p for directory in ("src/hrc_studio", "assets", "configs", "data")
             for p in (ROOT / directory).rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths.append(Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output")
    before = fingerprint()
    config = ROOT / "configs/assembly_collaboration_tail_overlap.json"
    session = CollaborationSession(load_config(config))
    d, m = session.backend.data, session.backend.model
    wrist = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "human_hand")
    joints = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"panda_joint{i}")
              for i in range(1, 8)]
    if wrist < 0 or min(joints) < 0:
        raise RuntimeError("native motion sample names missing")
    qaddr = np.array([m.jnt_qposadr[j] for j in joints], dtype=int)
    actual, substantial = 0, 0
    max_joint, max_wrist = 0., 0.
    overlap_clearance = None
    start = perf_counter()
    while not session.finished:
        q, h, n = d.qpos[qaddr].copy(), d.xpos[wrist].copy(), session.overlap_ticks
        session._tick()  # trusted sampling; same authoritative loop as advance()
        if session.overlap_ticks > n:
            dq, dh = float(np.linalg.norm(d.qpos[qaddr] - q)), float(np.linalg.norm(d.xpos[wrist] - h))
            max_joint, max_wrist = max(max_joint, dq), max(max_wrist, dh)
            if dq > 1e-7 and dh > 1e-7:
                actual += 1
            if dq > 2e-5 and dh > 1e-4:
                substantial += 1
            reading = session.safety.last_reading
            if reading is not None and reading.human_robot_distance_m is not None:
                gap = reading.human_robot_distance_m
                overlap_clearance = gap if overlap_clearance is None else min(gap, overlap_clearance)
        if session.tick % 2000 == 0:
            state = session.record()["collaboration"]
            print(session.tick, state["tasks"], "overlap", state["overlap_ticks"],
                  "safety events", state["safety_events"], flush=True)
    elapsed = perf_counter() - start
    report = session.research_record()
    state = report["final"]["collaboration"]
    snapshot = session.backend.snapshot()
    # Recheck every individual physical target directly at terminal state.
    final_checks = [{"part": placement.part, **asdict(verify_placement(
        placement, snapshot, held_parts=session._held()))}
        for placement in session.graph.by_id["A8"].completion]
    after = fingerprint()
    report["provenance"] = {"snapshot_root": str(ROOT), "python": platform.python_version(),
        "mujoco": mj.__version__, "numpy": np.__version__, "source_sha256_at_start": before,
        "source_unchanged": before == after,
        "changed_paths": sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k)),
        "wall_s": elapsed}
    report["overlap_measurement"] = {"actual_simultaneous_displacement_ticks": actual,
        "substantial_simultaneous_displacement_ticks": substantial,
        "actual_delta_threshold": 1e-7, "substantial_joint_delta_rad": 2e-5,
        "substantial_wrist_delta_m": 1e-4, "max_joint_delta_rad": max_joint,
        "max_wrist_delta_m": max_wrist, "min_sampled_overlap_clearance_m": overlap_clearance,
        "monitor_measurement_cap_m": session.safety.config.measurement_limit_m}
    report["terminal_physical_checks"] = final_checks
    report["full_tail_acceptance"] = bool(
        session.finished and state["assembly_complete"] and len(state["tasks"]) == 8
        and all(x == "succeeded" for x in state["tasks"].values())
        and state["overlap_ticks"] > 0 and substantial > 0 and not state["reservations"]
        and not state["active"] and not session.safety.events and all(c["passed"] for c in final_checks)
        and before == after)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("terminal", report["full_tail_acceptance"], session.tick, session.completion_reason,
          "overlap", state["overlap_ticks"], "actual/substantial", actual, substantial,
          "wall", elapsed, flush=True)
    return 0 if report["full_tail_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
