"""Matched native experiments, resumable at episode boundaries.

One immutable base scene and seed set; conditions change only the allocation
proposal and authority mode. Never infer completion from a bounded run.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import tempfile
from time import perf_counter
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from ..config import parse_config, ConfigError

_ID = re.compile(r"[a-z][a-z0-9_-]{0,47}\Z")
_MODES = {"adaptive", "shared", "fixed_human", "fixed_robot"}
ROOT = Path(__file__).resolve().parents[3]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_write(path, value):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def provenance():
    import mujoco, numpy
    files = sorted(p for directory in (ROOT / "src/hrc_studio", ROOT / "assets", ROOT / "data")
                   for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix not in {".pyc", ".pyo"})
    return {"python": platform.python_version(), "mujoco": mujoco.__version__, "numpy": numpy.__version__,
            "platform": platform.platform(),
            "files": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def design(raw):
    if not isinstance(raw, dict) or not {"schema_version", "base", "seeds", "conditions"} <= set(raw) or set(raw)-{"schema_version", "base", "seeds", "conditions", "trajectory_interval_ticks"} or type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ConfigError("expected matched experiment schema version 1")
    base = parse_config(raw["base"])
    interval = raw.get("trajectory_interval_ticks")
    if interval is not None and (type(interval) is not int or not 1 <= interval <= base.max_steps):
        raise ConfigError("trajectory_interval_ticks must be an integer within episode limit")
    if base.scene_id != "assembly_collaboration_demo" or base.backend != "mujoco" or base.timestep_ns != 2_000_000:
        raise ConfigError("matched experiments require native collaboration scene")
    if "authority" in dict(base.models) or "allocation" in dict(base.models):
        raise ConfigError("choose allocation and authority in conditions only")
    if "authority_mode" in base.scene_parameters:
        raise ConfigError("choose authority in conditions only")
    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ConfigError("unique nonempty uint64 seed set required")
    conditions = raw["conditions"]
    if not isinstance(conditions, list) or len(conditions) < 2:
        raise ConfigError("at least two conditions required")
    ids = set()
    signatures = set()
    trials = []
    for c in conditions:
        if not isinstance(c, dict) or set(c) != {"id", "authority", "allocation"} or not isinstance(c["id"], str) or not _ID.fullmatch(c["id"]) or c["id"] in ids:
            raise ConfigError("invalid or duplicate condition ID")
        if not isinstance(c["authority"], str) or c["authority"] not in _MODES:
            raise ConfigError("invalid authority mode")
        signature = digest({"authority": c["authority"], "allocation": c["allocation"]})
        if signature in signatures:
            raise ConfigError("duplicate condition settings")
        ids.add(c["id"]); signatures.add(signature)
        for seed in seeds:
            config = base.to_dict()
            config["name"] = f"{c['id']} seed {seed}"
            config["seed"] = seed
            config["scene"]["parameters"]["authority_mode"] = c["authority"]
            config["models"]["allocation"] = c["allocation"]
            parsed = parse_config(config)
            trials.append({"id": f"{c['id']}--{seed}", "condition": c["id"], "seed": seed,
                           "config": parsed.to_dict(), "config_sha256": parsed.fingerprint})
    return sorted(trials, key=lambda x: (x["seed"], x["condition"]))


def metrics(report):
    final = report["final"]
    state = final["collaboration"]
    supported = {x[0] for x in state["validated_capabilities"]}
    tasks = state["tasks"]
    completed = {k for k, v in tasks.items() if v == "succeeded"}
    outcomes = report["outcome_trace"]
    return {"terminal_reason": state["reason"], "assembly_complete": state["assembly_complete"],
            "supported_scope_complete": bool(supported) and supported <= completed and not state["reservations"],
            "tasks_completed": len(completed), "supported_tasks": len(supported),
            "simulated_s": final["time_s"], "attempts": len(outcomes),
            "failed_attempts": sum(not x["success"] for x in outcomes),
            "authority_transfers": sum(x["switched"] for x in report["decision_trace"]),
            "protective_stops": sum(e["kind"] == "protective_stop" for e in report["safety_events"]),
            "minimum_clearance_m": state["minimum_clearance_m"], "overlap_s": state["overlap_s"],
            "reservations_remaining": len(state["reservations"])}


@contextmanager
def exclusive_run(directory):
    lock = directory / ".run.lock"
    try:
        with lock.open("x", encoding="ascii") as f:
            f.write(str(os.getpid()))
    except FileExistsError as exc:
        raise RuntimeError("run locked; confirm prior runner is stopped before removing stale .run.lock") from exc
    try:
        yield
    finally:
        lock.unlink()


def _load_result(path, trial, manifest_hash):
    envelope = read(path)
    payload = envelope["payload"]
    if envelope["sha256"] != digest(payload) or payload["trial"] != trial or payload["manifest_sha256"] != manifest_hash:
        raise RuntimeError(f"trial integrity mismatch: {path.name}")
    return payload


def _execute_trial(trial, manifest_hash, expected_provenance, pause_path, interval=None):
    """Top-level spawn-safe worker; writes nothing into the run directory."""
    from ..collaboration import CollaborationSession
    if pause_path.exists():
        return None
    if provenance() != expected_provenance:
        raise RuntimeError("source or input changed before worker trial")
    started = perf_counter()
    payload = {"trial": trial, "manifest_sha256": manifest_hash}
    try:
        session = CollaborationSession(parse_config(trial["config"]))
        trajectory = []
        def sample(record):
            c=record['collaboration']
            frame={'tick':record['tick'],'time_s':record['time_s'],
                'qpos':record['qpos'],'qvel':record['qvel'],'body_positions':record['body_positions'],
                'state_sha256':record['state_sha256'],'contacts':record['contacts'],
                'tasks':c['tasks'],'active':c['active'],'leader':c['leader'],
                'minimum_clearance_m':c['minimum_clearance_m']}
            # A replay frame is a pose record, not a resumable checkpoint.
            # Human and intrusion bodies are driven by mocap, so qpos alone
            # cannot reproduce their geometry. Record their complete poses.
            d=session.backend.data
            frame.update(replay_schema_version=1, layout_asset=c['layout_asset'],
                mocap_pos=d.mocap_pos.tolist(), mocap_quat=d.mocap_quat.tolist(),
                body_quaternions=d.xquat.tolist(), equality_active=d.eq_active.tolist(),
                physics_time_s=float(d.time))
            frame['replay_sha256']=digest(frame)
            trajectory.append(frame)
        if interval is not None: sample(session.record())
        while not session.finished:
            if pause_path.exists():
                # No incomplete episode receives a terminal result; resume will
                # restart this exact trial from its declared keyed seed.
                return None
            steps=1000 if interval is None else min(1000,interval-session.tick%interval)
            record=session.advance(steps)
            if interval is not None and (session.tick%interval==0 or session.finished): sample(record)
        report = session.research_record()
        if interval is not None:
            report['offline_physical_trajectory']=trajectory
            report['trajectory_interval_ticks']=interval
        payload.update(status="executed", metrics=metrics(report), trace=report)
    except Exception as exc:
        payload.update(status="technical_failure", error_type=type(exc).__name__, error=str(exc))
    payload["wall_s"] = perf_counter() - started
    if provenance() != expected_provenance:
        raise RuntimeError("source or input changed during worker trial; no result credited")
    return payload


def run(raw, directory, *, max_new=None, workers=1):
    """Run/resume matched episodes, with a single durable writer.

    Worker count is execution metadata, not an experimental factor. Use a
    pause.request file to stop between bounded physics chunks. Completed
    episodes are atomically retained; paused partial episodes are restarted.
    """
    trials = design(raw)
    if max_new is not None and (type(max_new) is not int or max_new < 1):
        raise ValueError("max_new must be positive")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer in [1,16]")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    pause = directory / "pause.request"
    with exclusive_run(directory):
        manifest = {"schema_version": 1, "design": raw, "trials": trials, "provenance": provenance()}
        manifest_hash = digest(manifest)
        path = directory / "manifest.json"
        if path.exists():
            if read(path) != manifest:
                raise RuntimeError("resume refused: design, inputs, runtime or source changed")
        else:
            if any(directory.glob("*.json")):
                raise RuntimeError("output directory contains JSON but no matching manifest")
            atomic_write(path, manifest)
        results = {}
        pending = []
        # Validate every retained result before launching any new episodes.
        for trial in trials:
            target = directory / (trial["id"] + ".json")
            if target.exists():
                results[trial["id"]] = _load_result(target, trial, manifest_hash)
            else:
                pending.append(trial)
        if max_new is not None:
            pending = pending[:max_new]
        if pause.exists():
            pending = []

        def checkpoint():
            ordered = [results[t["id"]] for t in trials if t["id"] in results]
            summary = {"manifest_sha256": manifest_hash, "expected_trials": len(trials),
                       "retained_trials": len(ordered), "complete": len(ordered) == len(trials),
                       "pause_requested": pause.exists(),
                       "rows": [{k: v for k, v in r.items() if k not in {"trace", "manifest_sha256"}} for r in ordered]}
            atomic_write(directory / "summary.json", summary)
            return summary

        def commit(trial, payload):
            if payload is None:
                return
            if payload["trial"] != trial or payload["manifest_sha256"] != manifest_hash:
                raise RuntimeError("worker returned wrong trial identity")
            if provenance() != manifest["provenance"]:
                raise RuntimeError("source or input changed during run; no result credited")
            target = directory / (trial["id"] + ".json")
            if target.exists() or trial["id"] in results:
                raise RuntimeError("duplicate trial result")
            atomic_write(target, {"payload": payload, "sha256": digest(payload)})
            results[trial["id"]] = payload
            checkpoint()

        checkpoint()
        args = (manifest_hash, manifest["provenance"], pause, raw.get("trajectory_interval_ticks"))
        if workers == 1:
            try:
                for trial in pending:
                    if pause.exists(): break
                    commit(trial, _execute_trial(trial, *args))
            except KeyboardInterrupt:
                pause.touch(exist_ok=True)
        elif pending:
            # Explicit spawn isolates native MuJoCo scene objects on Windows
            # and avoids unsafe sharing of initialized state on other OSes.
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = {pool.submit(_execute_trial, t, *args): t for t in pending}
                try:
                    for future in as_completed(futures):
                        commit(futures[future], future.result())
                except KeyboardInterrupt:
                    pause.touch(exist_ok=True)
                    # Workers notice the marker on their next physics chunk;
                    # preserve completed results and do not credit cancelled work.
                    for future, trial in futures.items():
                        if future.cancel(): continue
                        if trial["id"] not in results:
                            commit(trial, future.result())
                except BaseException:
                    pause.touch(exist_ok=True)
                    for future in futures: future.cancel()
                    raise
        return checkpoint()
