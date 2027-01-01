"""Train/export/evaluate the frozen CW1-CW3 model against held-out CW4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from hrc_studio.learning.dataset import load_verified_data
from hrc_studio.learning.evaluation import train_and_evaluate
from hrc_studio.learning.timing_regression import RidgeTimingFit
import hrc_studio.learning.dataset as dataset_module
import hrc_studio.learning.evaluation as eval_module
import hrc_studio.learning.timing_regression as ridge_module
import hrc_studio.human.calibration as calibration_module


def dump(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory (never overwrite)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory exists; choose a new name")
    model, report = train_and_evaluate(load_verified_data())
    report["python_version"] = platform.python_version()
    root = Path(__file__).resolve().parents[1]
    paths = [Path(module.__file__).resolve() for module in (dataset_module,eval_module,ridge_module,calibration_module)] + [Path(__file__).resolve()]
    report["source_sha256"] = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths}
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "model.json", model.as_dict())
    loaded = RidgeTimingFit.load(args.output / "model.json")
    samples = [(), (4., 8.), (5.,)*6]
    report["reload_parity"] = (loaded == model and loaded.fingerprint == model.fingerprint and
        all(loaded.predict(sample) == model.predict(sample) for sample in samples))
    report["reload_samples"] = len(samples)
    report["model_file_sha256"] = sha256((args.output/"model.json").read_bytes()).hexdigest()
    if not report["reload_parity"]:
        raise RuntimeError("artifact reload parity failed")
    dump(args.output / "evaluation.json", report)
    print(json.dumps({"output": str(args.output), "fit": model.as_dict(), "metrics": report["metrics"]["all"],
                      "reload_parity": report["reload_parity"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
