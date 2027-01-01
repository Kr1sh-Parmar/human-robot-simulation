"""Actual public-data learning, leakage tests, and data-only reload contract."""
from dataclasses import replace
import copy
import json
import math
from pathlib import Path

import pytest

from hrc_studio.config import ModelSpec, ConfigError
from hrc_studio.human.calibration import TimingRow
from hrc_studio.learning.dataset import (DEFAULT_DATA, TRAIN_WORKERS, HOLDOUT_WORKER,
    load_verified_data, make_examples, split_examples, encode_history, example_fingerprint)
from hrc_studio.learning.evaluation import train_and_evaluate
from hrc_studio.learning.timing_regression import (RidgeTimingFit, fit_ridge, MODEL_ID,
    MODEL_VERSION, register_timing_predictor)
from hrc_studio.registry import ModelRegistry


@pytest.fixture(scope="module")
def data():
    return load_verified_data()


@pytest.fixture(scope="module")
def fitted(data):
    return train_and_evaluate(data)


def test_locked_split_and_dataset_manifest(data):
    train, test = split_examples(data)
    assert len(train) == 721 and len(test) == 182 and len(data.exclusions) == 3
    assert {e.row.worker for e in train} == set(TRAIN_WORKERS)
    assert {e.row.worker for e in test} == {HOLDOUT_WORKER}
    assert not set(e.identity for e in train) & set(e.identity for e in test)
    assert all(e.target_s > 0 for e in train + test)
    assert max(e.target_s for e in test) == 65  # Do not clip held-out outliers.
    assert example_fingerprint(train) == example_fingerprint(split_examples(data)[0])


def test_timestamp_gate_and_current_future_label_poisoning():
    target = TimingRow("CW4", 10, 9, 1, 100, 110)
    old = TimingRow("CW4", 2, 1, 1, 80, 90)
    overlap = TimingRow("CW4", 3, 2, 1, 91, 101)
    different_session = TimingRow("CW4", 4, 3, 0, 70, 80)
    future = TimingRow("CW4", 11, 10, 1, 20, 40)
    other = TimingRow("CW1", 2, 1, 1, 80, 90)
    boundary = TimingRow("CW4", 9, 8, 1, 95, 100)
    rows = [target, old, different_session, overlap, future, other, boundary]
    get_target = lambda xs: next(e for e in make_examples(xs) if e.identity == ("CW4",10))
    assert get_target(rows).history_s == (10., 5.)
    poison = [replace(r,end_s=r.end_s+400) if r in (target, future, other, overlap) else r for r in rows]
    transformed = get_target(poison)
    assert transformed.history_s == (10., 5.)
    assert transformed.target_s != get_target(rows).target_s
    assert encode_history(transformed.history_s, 2.) == encode_history(get_target(rows).history_s, 2.)
    with pytest.raises(ValueError, match="duplicate"):
        make_examples(rows+[target])


def test_holdout_poison_does_not_change_preprocessing_cv_or_model(data, fitted):
    fit, report = fitted
    poison = replace(data, rows=tuple(replace(r, end_s=r.end_s+1000) if r.worker == HOLDOUT_WORKER else r for r in data.rows),
        file_hashes=tuple((p,"0"*64) if p == "CW4.csv" else (p,h) for p,h in data.file_hashes))
    altered, diagnostics = fit_ridge(poison)
    assert altered == fit and altered.fingerprint == fit.fingerprint
    assert diagnostics == report["fit_diagnostics"]
    assert all(f["validation_worker"] not in f["training_workers"] and HOLDOUT_WORKER not in f["training_workers"]
               for c in diagnostics["candidates"] for f in c["folds"])


def test_exact_reload_and_factory(fitted, tmp_path):
    model,_ = fitted
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.as_dict(), allow_nan=False), encoding="utf-8")
    loaded = RidgeTimingFit.load(path)
    assert loaded == model and loaded.fingerprint == model.fingerprint
    for history in ([], [4.,8.], [5.]*9):
        assert loaded.predict(history) == model.predict(history)
        assert loaded.exceedance_probability(history, 10.) == model.exceedance_probability(history, 10.)
    registry = ModelRegistry()
    register_timing_predictor(registry)
    spec = ModelSpec(MODEL_ID, MODEL_VERSION, json.dumps({"artifact":model.as_dict()}))
    with pytest.raises(ConfigError, match="unavailable observations"):
        registry.construct("predictor", spec, available_observations=frozenset())
    other = registry.construct("predictor", spec,
        available_observations=frozenset({"completed_timing_proxy_history_s"}))
    assert other.predict([4.,8.]) == model.predict([4.,8.])
    for mutator in (lambda x:x.update(schema_version=True), lambda x:x.update(feature_version="unknown"),
                    lambda x:x["parameters"].update(training_workers=["CW1","CW2","CW4"]),
                    lambda x:x["parameters"].update(feature_scale=[0.]*5),
                    lambda x:x["parameters"].update(residual_log_variance=float("nan")),
                    lambda x:x["parameters"].update(coefficients=[1.] * 4)):
        artifact = copy.deepcopy(model.as_dict()); mutator(artifact)
        with pytest.raises(ValueError): RidgeTimingFit.from_dict(artifact)
    for bad in ([float("inf")],[-1.],[0.],[True]):
        with pytest.raises(ValueError): model.predict(bad)


def test_heldout_metrics_and_probability_contract(fitted):
    model, report = fitted
    counts = report["split"]
    assert (counts["training_count"],counts["holdout_count"]) == (721,182)
    assert len(report["predictions"]) == 182
    assert report["model_sha256"] == model.fingerprint
    all_metrics = report["metrics"]["all"]
    for name, metrics in all_metrics.items():
        assert metrics["n"] == 182
        assert 0 <= metrics["brier_exceeds_10s"] <= 1
        assert 0 <= metrics["interval_90_coverage"] <= 1
        assert math.isfinite(metrics["rmse_mean_s"]) and metrics["rmse_mean_s"] >= metrics["mae_mean_s"]
        assert report["metrics"]["cold"][name]["n"] + report["metrics"]["history_available"][name]["n"] == 182
        assert sum(m[name]["n"] for m in report["sessions"].values()) == 182
    assert all(p["actual_s"] > 0 and p["worker"] == HOLDOUT_WORKER for p in report["predictions"])
    assert model.exceedance_probability([5.,8.], 100.) < model.exceedance_probability([5.,8.], 1.)


def test_tampered_data_refuses_evaluation(tmp_path):
    folder=tmp_path / "data"
    folder.mkdir()
    for name in ("manifest.json", "CW1.csv", "CW2.csv", "CW3.csv", "CW4.csv"):
        blob=(DEFAULT_DATA/name).read_bytes()
        if name=="CW4.csv":
            blob=blob.replace(b"0.00.", b"0.01.",1)
            # Ensure deterministic mismatch even if source formatting changes.
            blob += b"\n"
        (folder/name).write_bytes(blob)
    with pytest.raises(ValueError,match="hash mismatch"):
        load_verified_data(folder)
