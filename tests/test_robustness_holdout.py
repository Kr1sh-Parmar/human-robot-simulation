"""Robustness matrix structure and pairing validation (native runs are separate)."""
from copy import deepcopy
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import pytest

from hrc_studio.experiments.matched import read

ROOT=Path(__file__).resolve().parents[1]
spec=spec_from_file_location("robustness_holdout",ROOT/"validation/run_robustness_holdout.py")
module=module_from_spec(spec); spec.loader.exec_module(module)


def design():
    return read(ROOT/"configs/robustness_holdout_20261221.json")


def test_predeclared_workers_paired_within_two_conditions():
    trials=module.parse_design(design())
    assert len(trials)==4
    assert {t["seed"] for t in trials}=={845019,845021}
    assert len({t["config_sha256"] for t in trials})==4
    assert all(t["config"]["models"]["human_behaviour"]["parameters"]["fit"]["training_workers"]==["CW1","CW2","CW3"]
               for t in trials if t["worker_model"]=="empirical")


def test_pair_confound_rejected():
    d=design()
    d["cases"][1]["config"]["scene"]["parameters"]["sensor_delay_ticks"]+=1
    with pytest.raises(ValueError,match="matched"):
        module.parse_design(d)


def test_identity_mismatch_and_incomplete_pairs_rejected():
    d=design()
    d["cases"][0]["worker_model"]="empirical"
    with pytest.raises(ValueError,match="metadata mismatch"):
        module.parse_design(d)
    d=design(); d["cases"].pop()
    with pytest.raises(ValueError,match="both worker"):
        module.parse_design(d)


def test_technical_failure_never_passes():
    assert module.acceptance({"status":"technical_failure"})=={"executed":False,"passed":False}
def test_empirical_fit_matches_only_declared_public_training_groups():
    from hrc_studio.human.calibration import load_timing_rows, fit_timing_model
    d=design()
    ds=load_timing_rows()
    fit=fit_timing_model(ds.rows,("CW1","CW2","CW3"))
    assert d["calibration"]["files_sha256"]==dict(ds.file_hashes)
    for t in module.parse_design(d):
        if t["worker_model"]=="empirical":
            assert t["config"]["models"]["human_behaviour"]["parameters"]["fit"]==fit.as_dict()
