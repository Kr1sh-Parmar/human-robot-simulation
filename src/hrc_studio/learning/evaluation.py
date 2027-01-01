"""Frozen grouped development/holdout evaluation of causal regression."""
from __future__ import annotations

from dataclasses import asdict
import math
import statistics as st

import numpy as np

from ..human.calibration import (DOI, LICENSE, FEATURE, Z90, TimingPrediction,
                                  fit_timing_model, TimingDataset)
from .dataset import (TRAIN_WORKERS, HOLDOUT_WORKER, make_examples, example_fingerprint)
from .timing_regression import RidgeTimingFit, fit_ridge

# Exceeding this proxy-duration threshold is NOT a task-failure label.
THRESHOLD_S = 10.


def _prediction(mu, variance):
    mean = math.exp(mu+variance/2)
    return TimingPrediction(mean, mean*math.sqrt(math.expm1(variance)), math.exp(mu),
        (math.exp(mu-Z90*math.sqrt(variance)), math.exp(mu+Z90*math.sqrt(variance))))


def _probability(mu, variance):
    return .5*math.erfc((math.log(THRESHOLD_S)-mu)/math.sqrt(2*variance))


def _metrics(rows, name):
    if not rows:
        return {"n": 0}
    actual = [r["actual_s"] for r in rows]
    predicted = [r["models"][name] for r in rows]
    errors = [p["mean_s"]-a for p,a in zip(predicted,actual,strict=True)]
    logerrors = [math.log(p["median_s"])-math.log(a) for p,a in zip(predicted,actual,strict=True)]
    exceedance = [a > THRESHOLD_S for a in actual]
    probability = [p["p_exceed_10s"] for p in predicted]
    return {"n": len(rows), "mae_mean_s": st.mean(map(abs, errors)),
            "mae_median_s": st.mean(abs(p["median_s"]-a) for p,a in zip(predicted,actual,strict=True)),
            "rmse_mean_s": math.sqrt(st.mean(e*e for e in errors)),
            "rmse_log_median": math.sqrt(st.mean(e*e for e in logerrors)),
            "interval_90_coverage": st.mean(p["interval_90_s"][0] <= a <= p["interval_90_s"][1]
                                            for p,a in zip(predicted,actual,strict=True)),
            "interval_90_mean_width_s": st.mean(p["interval_90_s"][1]-p["interval_90_s"][0] for p in predicted),
            "brier_exceeds_10s": st.mean((p-int(a))**2 for p,a in zip(probability,exceedance,strict=True)),
            "mean_probability_exceeds_10s": st.mean(probability), "fraction_exceeds_10s": st.mean(exceedance)}


def train_and_evaluate(data: TimingDataset) -> tuple[RidgeTimingFit, dict]:
    # No holdout labels or features are constructed until every learned-model
    # parameter and baseline is frozen. Positive targets only as declared by
    # calibration loader; exclusions retained and no holdout outlier clipping.
    fit, diagnostics = fit_ridge(data)
    train = make_examples(r for r in data.rows if r.worker in TRAIN_WORKERS)
    baseline = fit_timing_model(data.rows, TRAIN_WORKERS)
    train_logs = [math.log(e.target_s) for e in train]
    pooled_mu, pooled_var = st.mean(train_logs), max(1e-6, st.variance(train_logs))
    held = make_examples(r for r in data.rows if r.worker == HOLDOUT_WORKER)
    if not held:
        raise ValueError("missing held-out worker")
    rows = []
    for e in held:
        predictions = {}
        specs = {"ridge_history": fit.predict_log(e.history_s),
                 "pooled_lognormal": (pooled_mu, pooled_var),
                 "bayesian_causal": baseline.log_predictive(e.history_s)}
        for name,(mu,var) in specs.items():
            pred = _prediction(mu,var)
            predictions[name] = {**asdict(pred), "p_exceed_10s": _probability(mu,var)}
        rows.append({"worker": e.row.worker, "source_row": e.row.source_row,
                     "session": e.row.session, "history_count": len(e.history_s),
                     "actual_s": e.target_s, "models": predictions})
    names = tuple(rows[0]["models"])
    partitions = {"all": rows, "cold": [r for r in rows if not r["history_count"]],
                  "history_available": [r for r in rows if r["history_count"]]}
    sessions = {str(s): {name: _metrics([r for r in rows if r["session"] == s], name) for name in names}
                for s in sorted({r["session"] for r in rows})}
    return fit, {"schema_version": 1, "dataset": {"doi": DOI, "license": LICENSE,
        "target": FEATURE, "file_sha256": dict(data.file_hashes), "included_rows": len(train)+len(held),
        "exclusions": [asdict(e) for e in data.exclusions]},
        "split": {"training_workers": list(TRAIN_WORKERS), "holdout_worker": HOLDOUT_WORKER,
                  "training_count": len(train), "holdout_count": len(held),
                  "training_data_sha256": example_fingerprint(train), "holdout_data_sha256": example_fingerprint(held)},
        "numpy_version": np.__version__, "model_sha256": fit.fingerprint, "fit_diagnostics": diagnostics,
        "metrics": {part: {name: _metrics(part_rows,name) for name in names} for part,part_rows in partitions.items()},
        "sessions": sessions, "proxy_threshold_s": THRESHOLD_S, "predictions": rows,
        "limitations": ["Only one independent held-out worker in this locked split",
                         "Timing proxy contains potential waiting; not simulator task duration/fatigue/failure",
                         "Probabilities describe >10 s in this proxy, never physical success or failure",
                         "90% lognormal intervals approximate, do not imply calibrated real-world uncertainty"]}
