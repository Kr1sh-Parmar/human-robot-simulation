"""Versioned, worker-grouped dataset adapter for the public timing proxy.

The target is Grab-to-R1-start elapsed seconds, not human manipulation time,
fatigue or task failure. Prediction-time inputs are strictly earlier completed
proxy intervals from that same worker and inferred session.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Iterable

from ..human.calibration import (DEFAULT_DATA, TimingDataset, TimingRow, WORKERS,
                                 completed_history, load_timing_rows)

TRAIN_WORKERS = ("CW1", "CW2", "CW3")
HOLDOUT_WORKER = "CW4"
FEATURE_VERSION = "causal_history_log_v1"
FEATURE_NAMES = ("has_history", "log1p_history_count", "last_log_s",
                 "recent3_mean_log_s", "session_mean_log_s")


@dataclass(frozen=True, slots=True)
class TimingExample:
    row: TimingRow
    history_s: tuple[float, ...]

    @property
    def target_s(self) -> float:
        return self.row.duration_s

    @property
    def identity(self) -> tuple[str, int]:
        return self.row.worker, self.row.source_row


def make_examples(rows: Iterable[TimingRow]) -> tuple[TimingExample, ...]:
    """Preserve identities; never include same-row, future or incomplete labels."""
    ordered = tuple(sorted(rows, key=lambda row: (row.worker, row.source_row)))
    identities = [(row.worker, row.source_row) for row in ordered]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate timing row identity")
    if any(row.worker not in WORKERS or row.duration_s <= 0 for row in ordered):
        raise ValueError("expected known public worker and positive duration")
    return tuple(TimingExample(row, completed_history(ordered, row)) for row in ordered)


def split_examples(data: TimingDataset) -> tuple[tuple[TimingExample, ...], tuple[TimingExample, ...]]:
    """History computation is deliberately separate for development and holdout."""
    if any(r.worker not in WORKERS for r in data.rows):
        raise ValueError("unexpected public worker")
    training = make_examples(r for r in data.rows if r.worker in TRAIN_WORKERS)
    holdout = make_examples(r for r in data.rows if r.worker == HOLDOUT_WORKER)
    if {e.row.worker for e in training} != set(TRAIN_WORKERS) or not holdout:
        raise ValueError("missing required training/holdout worker")
    return training, holdout


def load_verified_data(directory: str | Path = DEFAULT_DATA) -> TimingDataset:
    """Reject changed CSV inputs rather than silently evaluating another dataset."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
    if (manifest.get("doi") != "10.5281/zenodo.15340717" or
            manifest.get("license") != "cc-by-4.0"):
        raise ValueError("unrecognized dataset provenance manifest")
    expected = {entry["path"]: entry["sha256"] for entry in manifest["files"]
                if entry["path"] in {w + ".csv" for w in WORKERS}}
    data = load_timing_rows(directory)
    if dict(data.file_hashes) != expected:
        raise ValueError("dataset CSV hash mismatch against acquisition manifest")
    return data


def encode_history(history_s: Iterable[float], cold_fill_log_s: float) -> tuple[float, ...]:
    values = tuple(history_s)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("history requires positive finite completed durations")
    if type(cold_fill_log_s) not in (int, float) or not math.isfinite(cold_fill_log_s):
        raise ValueError("cold fill must be finite")
    if not values:
        return (0., 0., cold_fill_log_s, cold_fill_log_s, cold_fill_log_s)
    logs = tuple(math.log(v) for v in values)
    recent = logs[-3:]
    return (1., math.log1p(len(logs)), logs[-1], sum(recent)/len(recent), sum(logs)/len(logs))


def example_fingerprint(examples: Iterable[TimingExample]) -> str:
    """Hash identities and extracted values in actual training/evaluation order."""
    payload = [(e.row.worker, e.row.source_row, e.row.session, e.row.start_s,
                e.row.end_s, e.history_s) for e in examples]
    return sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
