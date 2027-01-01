"""NumPy ridge regression fitted on causal timing-history features.

Prediction of log(Grab-to-R1-start seconds) is trained with worker-grouped
cross-validation; the fourth worker remains untouched by the fit, train-only
feature preprocessing, selection and residual calibration. The model is
small by design and serialized as validated data, not pickle/executable code.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from ..human.calibration import TimingPrediction, TimingDataset, Z90
from ..registry import ModelRegistration, ModelRegistry
from .dataset import (FEATURE_NAMES, FEATURE_VERSION, TRAIN_WORKERS, TimingExample,
                      encode_history, example_fingerprint, make_examples)

MODEL_ID = "ridge_timing_history"
MODEL_VERSION = "1"
SCHEMA_VERSION = 1
ALPHA_GRID = (.01, .1, 1., 10., 100.)
_N_FEATURES = len(FEATURE_NAMES)


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _digest_format(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True, slots=True)
class RidgeTimingFit:
    """Fitted predictor; input is a sequence of causally delivered seconds."""
    training_workers: tuple[str, ...]
    training_count: int
    training_data_sha256: str
    training_source_sha256: tuple[tuple[str, str], ...]
    alpha: float
    cold_fill_log_s: float
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    intercept_log_s: float
    coefficients: tuple[float, ...]
    residual_log_variance: float

    def __post_init__(self):
        if tuple(self.training_workers) != TRAIN_WORKERS:
            raise ValueError("model must use frozen CW1-CW3 training groups")
        if type(self.training_count) is not int or self.training_count < 3:
            raise ValueError("invalid training count")
        if not _digest_format(self.training_data_sha256):
            raise ValueError("invalid training data fingerprint")
        hashes = tuple(tuple(p) for p in self.training_source_sha256)
        if tuple(p[0] for p in hashes if len(p) == 2) != tuple(w + ".csv" for w in TRAIN_WORKERS) or \
                len(hashes) != 3 or any(len(p) != 2 or not _digest_format(p[1]) for p in hashes):
            raise ValueError("invalid training CSV fingerprints")
        object.__setattr__(self, "training_workers", tuple(self.training_workers))
        object.__setattr__(self, "training_source_sha256", hashes)
        for name in ("alpha", "residual_log_variance"):
            object.__setattr__(self, name, _finite(getattr(self, name), name, positive=True))
        if self.alpha not in ALPHA_GRID:
            raise ValueError("unknown ridge regularization value")
        for name in ("cold_fill_log_s", "intercept_log_s"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        for name in ("feature_mean", "feature_scale", "coefficients"):
            raw = tuple(getattr(self, name))
            if len(raw) != _N_FEATURES:
                raise ValueError("vector length does not match feature schema")
            object.__setattr__(self, name, tuple(_finite(v, name, positive=(name == "feature_scale")) for v in raw))

    def predict_log(self, history_s: Iterable[float] = ()) -> tuple[float, float]:
        vector = encode_history(history_s, self.cold_fill_log_s)
        mu = self.intercept_log_s + math.fsum(w * (x-m)/s for w,x,m,s in zip(
            self.coefficients, vector, self.feature_mean, self.feature_scale, strict=True))
        if not math.isfinite(mu):
            raise ValueError("non-finite prediction")
        return mu, self.residual_log_variance

    def predict(self, history_s: Iterable[float] = ()) -> TimingPrediction:
        mu, var = self.predict_log(history_s)
        try:
            mean = math.exp(mu+var/2)
            median = math.exp(mu)
            sd = mean * math.sqrt(math.expm1(var))
            interval = (math.exp(mu-Z90*math.sqrt(var)), math.exp(mu+Z90*math.sqrt(var)))
        except OverflowError as exc:
            raise ValueError("history outside representable forecast range") from exc
        if not all(math.isfinite(v) and v > 0 for v in (mean, median, sd, *interval)):
            raise ValueError("history outside representable forecast range")
        return TimingPrediction(mean, sd, median, interval)

    def exceedance_probability(self, history_s: Iterable[float], threshold_s: float) -> float:
        threshold = _finite(threshold_s, "threshold_s", positive=True)
        mu, var = self.predict_log(history_s)
        return .5 * math.erfc((math.log(threshold)-mu)/math.sqrt(2*var))

    def as_dict(self) -> dict:
        body = asdict(self)
        # Round trips are JSON-compatible and fingerprint-stable.
        return {"schema_version": SCHEMA_VERSION, "model_id": MODEL_ID,
                "model_version": MODEL_VERSION, "feature_version": FEATURE_VERSION,
                "feature_names": list(FEATURE_NAMES), "parameters": json.loads(json.dumps(body))}

    @property
    def fingerprint(self) -> str:
        return sha256(json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_dict(cls, raw: dict) -> RidgeTimingFit:
        if not isinstance(raw, dict) or set(raw) != {"schema_version", "model_id", "model_version",
                                                      "feature_version", "feature_names", "parameters"}:
            raise ValueError("invalid model artifact fields")
        if (type(raw["schema_version"]) is not int or raw["schema_version"] != SCHEMA_VERSION or
                raw["model_id"] != MODEL_ID or raw["model_version"] != MODEL_VERSION or
                raw["feature_version"] != FEATURE_VERSION or raw["feature_names"] != list(FEATURE_NAMES)):
            raise ValueError("unsupported model or feature schema")
        if not isinstance(raw["parameters"], dict):
            raise ValueError("invalid model parameters")
        try:
            return cls(**raw["parameters"])
        except (TypeError, IndexError) as exc:
            raise ValueError("invalid model parameter fields") from exc

    @classmethod
    def load(cls, path: str | Path) -> RidgeTimingFit:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))


@dataclass(frozen=True, slots=True)
class _Linear:
    fill: float
    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coef: np.ndarray

    def predictions(self, examples: tuple[TimingExample, ...]) -> np.ndarray:
        x = np.array([encode_history(e.history_s, self.fill) for e in examples], dtype=np.float64)
        return self.intercept + ((x - self.mean)/self.scale) @ self.coef


def _fit_linear(examples: tuple[TimingExample, ...], alpha: float) -> _Linear:
    if not examples:
        raise ValueError("empty fit dataset")
    y = np.log(np.array([e.target_s for e in examples], dtype=np.float64))
    # Both missing-value fill and standardization are estimated exclusively
    # within each development-fold training partition, not before splitting.
    fill = float(np.median(y))
    x = np.array([encode_history(e.history_s, fill) for e in examples], dtype=np.float64)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale < 1e-12, 1., scale)
    z = (x-mean)/scale
    intercept = float(y.mean())
    # Minimize sum(log residual**2) + alpha * ||coef||**2; intercept unpenalized.
    coef = np.linalg.solve(z.T @ z + alpha*np.eye(_N_FEATURES), z.T @ (y-intercept))
    return _Linear(fill, mean, scale, intercept, coef)


def fit_ridge(data: TimingDataset) -> tuple[RidgeTimingFit, dict]:
    """Freeze CW4 outside all fit stages; retain group-CV losses and counts."""
    examples = make_examples(r for r in data.rows if r.worker in TRAIN_WORKERS)
    if {e.row.worker for e in examples} != set(TRAIN_WORKERS):
        raise ValueError("missing training worker")
    source = dict(data.file_hashes)
    if any(w + ".csv" not in source for w in TRAIN_WORKERS):
        raise ValueError("missing training CSV hashes")
    candidates = []
    for alpha in ALPHA_GRID:
        folds = []
        for held in TRAIN_WORKERS:
            training = tuple(e for e in examples if e.row.worker != held)
            valid = tuple(e for e in examples if e.row.worker == held)
            linear = _fit_linear(training, alpha)
            residual = linear.predictions(valid) - np.log([e.target_s for e in valid])
            folds.append({"validation_worker": held, "training_workers": [w for w in TRAIN_WORKERS if w != held],
                          "training_count": len(training), "validation_count": len(valid),
                          "log_mse": float(np.mean(residual**2))})
        candidates.append({"alpha": alpha, "folds": folds, "macro_worker_log_mse": float(np.mean([f["log_mse"] for f in folds]))})
    best = min(candidates, key=lambda c: (c["macro_worker_log_mse"], c["alpha"]))
    # Out-of-fold train-worker log MSE supports an approximate predictive
    # residual distribution; heldout coverage is measured, not guaranteed.
    linear = _fit_linear(examples, best["alpha"])
    fit = RidgeTimingFit(TRAIN_WORKERS, len(examples), example_fingerprint(examples),
                         tuple((w+".csv", source[w+".csv"]) for w in TRAIN_WORKERS),
                         best["alpha"], linear.fill, tuple(map(float, linear.mean)),
                         tuple(map(float, linear.scale)), linear.intercept, tuple(map(float, linear.coef)),
                         max(1e-6, best["macro_worker_log_mse"]))
    diagnostics = {"alpha_grid": list(ALPHA_GRID), "selection_metric": "macro worker log MSE",
                   "regularization_objective": "sum squared log error + alpha * squared standardized coefficients",
                   "residual_variance_method": "selected model development-group OOF macro log MSE",
                   "selected_alpha": fit.alpha, "candidates": candidates}
    return fit, diagnostics


def register_timing_predictor(registry: ModelRegistry):
    """Trusted data-only model factory ready for observation integration (7B)."""
    def factory(parameters):
        if set(parameters) != {"artifact"}:
            raise ValueError("predictor parameters require exactly one embedded JSON artifact")
        return RidgeTimingFit.from_dict(parameters["artifact"])

    registry.register(ModelRegistration("predictor", MODEL_ID, MODEL_VERSION, factory,
        lambda parameters: factory(parameters), ("completed_timing_proxy_history_s",), "s"))
