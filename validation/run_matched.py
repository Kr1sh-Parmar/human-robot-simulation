from pathlib import Path
import argparse
import json
from hrc_studio.experiments.matched import read, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run/resume matched native collaboration trials")
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="clear a prior pause request; only when no runner is active")
    args = parser.parse_args()
    if args.resume:
        if (args.output / ".run.lock").exists(): parser.error("run locked; cannot resume an active or stale lock")
        (args.output / "pause.request").unlink(missing_ok=True)
    result = run(read(args.design), args.output, max_new=args.max_new, workers=args.workers)
    print(json.dumps(result, indent=2, allow_nan=False))
