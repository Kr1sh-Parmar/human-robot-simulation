"""Causal, worker-grouped calibration of a public assembly timing proxy.

Source: Lago Alvarez (2025), Zenodo 15340717, CC BY 4.0.
Feature: collaborative R1 start minus Grab. It includes possible waiting,
and is not a pure human manipulation time or a measurement of fatigue.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import csv
import hashlib
import math
from pathlib import Path
import statistics as st
from typing import Iterable

DOI = "10.5281/zenodo.15340717"
LICENSE = "CC BY 4.0"
FEATURE = "R1 start minus Grab (seconds)"
DEFAULT_DATA = Path(__file__).resolve().parents[3] / "data/public/lago_alvarez_2025"
WORKERS = ("CW1", "CW2", "CW3", "CW4")
Z90 = 1.6448536269514722


def _timestamp(value: str) -> int:
    h, m, s = map(int, value.strip().split("."))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError(f"invalid timestamp {value!r}")
    return h * 3600 + m * 60 + s


@dataclass(frozen=True, slots=True)
class TimingRow:
    worker: str
    source_row: int
    unit: int
    session: int
    start_s: int
    end_s: int

    @property
    def duration_s(self) -> float:
        return float(self.end_s - self.start_s)


@dataclass(frozen=True, slots=True)
class TimingExclusion:
    worker: str
    source_row: int
    reason: str
    raw_duration_s: int | None = None


@dataclass(frozen=True, slots=True)
class TimingDataset:
    rows: tuple[TimingRow, ...]
    exclusions: tuple[TimingExclusion, ...]
    file_hashes: tuple[tuple[str, str], ...]


def load_timing_rows(path: str | Path = DEFAULT_DATA) -> TimingDataset:
    """Preserve CSV row identity and order. Infer conservative session resets.

    A decrease in Grab timestamp or non-increasing unit number begins a new
    segment. Parse errors break continuity. Exclude nonpositive intervals;
    preserve signed raw duration and reason in the exclusion record.
    """
    rows: list[TimingRow] = []
    exclusions: list[TimingExclusion] = []
    hashes: list[tuple[str, str]] = []
    for worker in WORKERS:
        p = Path(path) / (worker + ".csv")
        hashes.append((p.name, hashlib.sha256(p.read_bytes()).hexdigest()))
        session = 0
        previous_start = previous_unit = None
        with p.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            required = {"Units processed", "Grab", "R1 start"}
            if not required <= set(reader.fieldnames or ()):
                raise ValueError(f"{worker}: expected columns {required}")
            for source_row, raw in enumerate(reader, start=2):
                try:
                    unit = int(raw["Units processed"])
                    start = _timestamp(raw["Grab"])
                    end = _timestamp(raw["R1 start"])
                    if unit < 1:
                        raise ValueError("invalid unit")
                except (ValueError, TypeError, KeyError, AttributeError):
                    exclusions.append(TimingExclusion(worker, source_row, "missing_or_invalid"))
                    session += 1
                    previous_start = previous_unit = None
                    continue
                if previous_start is not None and (
                    start < previous_start or unit <= previous_unit
                ):
                    session += 1
                previous_start, previous_unit = start, unit
                if end <= start:
                    exclusions.append(TimingExclusion(worker, source_row, "nonpositive_interval", end - start))
                    continue
                rows.append(TimingRow(worker, source_row, unit, session, start, end))
    return TimingDataset(tuple(rows), tuple(exclusions), tuple(hashes))


@dataclass(frozen=True, slots=True)
class TimingPrediction:
    mean_s: float
    sd_s: float
    median_s: float
    interval_90_s: tuple[float, float]


@dataclass(frozen=True, slots=True)
class TimingFit:
    """Moment-estimated hierarchical Gaussian model of log timing proxy.

    Worker-specific log mean is drawn from N(mu, between_log_variance).
    Within-worker residual is N(0, within_log_variance). Prediction updates
    that random intercept only using explicitly supplied completed durations.
    The fitted hyperparameters never update using held-out workers.
    """
    training_workers: tuple[str, ...]
    count: int
    mu: float
    within_log_variance: float
    between_log_variance: float
    training_median_s: float
    training_mean_s: float
    training_sd_s: float

    def __post_init__(self) -> None:
        workers = tuple(self.training_workers)
        if len(workers) < 2 or len(set(workers)) != len(workers) or not set(workers) <= set(WORKERS):
            raise ValueError("at least two distinct known training workers required")
        object.__setattr__(self, "training_workers", workers)
        if type(self.count) is not int or self.count < 2 * len(workers):
            raise ValueError("invalid observation count")
        for name in ("mu", "within_log_variance", "between_log_variance",
                     "training_median_s", "training_mean_s", "training_sd_s"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.within_log_variance <= 0 or self.between_log_variance < 0:
            raise ValueError("invalid variance")
        if self.training_median_s <= 0 or self.training_mean_s <= 0 or self.training_sd_s < 0:
            raise ValueError("invalid training moments")

    def log_predictive(self, history_s: Iterable[float] = ()) -> tuple[float, float]:
        values = tuple(history_s)
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("history requires positive finite completed durations")
        within, between = self.within_log_variance, self.between_log_variance
        if between == 0:
            return self.mu, within
        posterior_variance = 1.0 / (1.0 / between + len(values) / within)
        posterior_mean = posterior_variance * (
            self.mu / between + sum(math.log(v) for v in values) / within
        )
        return posterior_mean, within + posterior_variance

    def predict(self, history_s: Iterable[float] = ()) -> TimingPrediction:
        mu, variance = self.log_predictive(history_s)
        return TimingPrediction(
            math.exp(mu + variance / 2),
            math.sqrt(math.expm1(variance) * math.exp(2 * mu + variance)),
            math.exp(mu),
            (math.exp(mu - Z90 * math.sqrt(variance)), math.exp(mu + Z90 * math.sqrt(variance))),
        )

    def as_dict(self) -> dict:
        result = asdict(self)
        result["training_workers"] = list(self.training_workers)
        return result

    @classmethod
    def from_dict(cls, raw: dict) -> TimingFit:
        if not isinstance(raw, dict):
            raise ValueError("fit must be an object")
        try:
            return cls(**raw)
        except TypeError as exc:
            raise ValueError("invalid timing fit field") from exc


def fit_timing_model(rows: Iterable[TimingRow], training_workers: Iterable[str]) -> TimingFit:
    workers = tuple(sorted(training_workers))
    if len(workers) < 2 or len(set(workers)) != len(workers) or not set(workers) <= set(WORKERS):
        raise ValueError("at least two distinct known training workers required")
    groups = {worker: [] for worker in workers}
    for row in rows:
        if row.worker in groups:
            if row.duration_s <= 0:
                raise ValueError("fit requires positive intervals")
            groups[row.worker].append(row.duration_s)
    if any(len(group) < 2 for group in groups.values()):
        raise ValueError("at least two rows per training worker")
    logs = {worker: [math.log(v) for v in values] for worker, values in groups.items()}
    means = [st.mean(values) for values in logs.values()]
    variances = [st.variance(values) for values in logs.values()]
    within = max(1e-6, st.mean(variances))
    sampling_noise = st.mean(v / len(xs) for v, xs in zip(variances, logs.values(), strict=True))
    between = max(0.0, st.variance(means) - sampling_noise)
    pooled = [v for values in groups.values() for v in values]
    return TimingFit(workers, len(pooled), st.mean(means), within, between,
                     st.median(pooled), st.mean(pooled), st.stdev(pooled))


def completed_history(rows: Iterable[TimingRow], target: TimingRow) -> tuple[float, ...]:
    """Only earlier source rows in same inferred session, completed at start."""
    return tuple(
        row.duration_s for row in rows
        if row.worker == target.worker and row.session == target.session
        and row.source_row < target.source_row and row.end_s <= target.start_s
    )


def _metrics(actual: list[float], predictions: list[TimingPrediction]) -> dict:
    n = len(actual)
    if n == 0 or n != len(predictions):
        raise ValueError("invalid evaluation lengths")
    errors = [p.mean_s - a for a, p in zip(actual, predictions, strict=True)]
    median_errors = [p.median_s - a for a, p in zip(actual, predictions, strict=True)]
    return {
        "n": n,
        "mae_s": st.mean(abs(e) for e in errors),
        "median_prediction_mae_s": st.mean(abs(e) for e in median_errors),
        "rmse_s": math.sqrt(st.mean(e * e for e in errors)),
        "coverage_90": st.mean(p.interval_90_s[0] <= a <= p.interval_90_s[1]
                               for a, p in zip(actual, predictions, strict=True)),
        "mean_interval_width_s": st.mean(p.interval_90_s[1] - p.interval_90_s[0] for p in predictions),
    }


def evaluate_leave_one_worker_out(data: TimingDataset) -> dict:
    """Worker-held-out evaluation, with deterministic within-session history.

    Calls the held-out fit before touching any test inputs. Baseline is the
    pooled training mean and SD (normal central-interval approximation).
    Report cold and causally updated lognormal forecasts.
    """
    folds = []
    for held in WORKERS:
        fit = fit_timing_model(data.rows, (w for w in WORKERS if w != held))
        test = [row for row in data.rows if row.worker == held]
        # The normal baseline's lower time is clipped to zero.
        baseline = TimingPrediction(fit.training_mean_s, fit.training_sd_s, fit.training_median_s,
                                    (max(0.0, fit.training_mean_s - Z90 * fit.training_sd_s),
                                     fit.training_mean_s + Z90 * fit.training_sd_s))
        history = [completed_history(test, row) for row in test]
        actual = [row.duration_s for row in test]
        folds.append({
            "held_out_worker": held, "fit": fit.as_dict(),
            "session_count": len({r.session for r in test}),
            "cold_rows": sum(not h for h in history),
            "max_history_count": max(map(len, history)),
            "baseline": _metrics(actual, [baseline] * len(test)),
            "cold": _metrics(actual, [fit.predict()] * len(test)),
            "causal": _metrics(actual, [fit.predict(h) for h in history]),
        })
    model_names = ("baseline", "cold", "causal")
    macro = {
        group: {key: st.mean(f[group][key] for f in folds)
                for key in folds[0][group] if key != "n"}
        for group in model_names
    }
    return {
        "schema_version": 1, "source_doi": DOI, "license": LICENSE,
        "feature": FEATURE, "file_sha256": dict(data.file_hashes),
        "rows": len(data.rows), "exclusions": [asdict(x) for x in data.exclusions],
        "folds": folds, "macro_worker_average": macro,
    }
