from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from . import __version__
from .config import ConfigError, load_config, save_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HRC Lab Studio")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate a versioned project configuration")
    validate.add_argument("project")
    normalize = commands.add_parser("normalize", help="validate and save canonical project data")
    normalize.add_argument("project")
    normalize.add_argument("output")
    run = commands.add_parser("run", help="run the selected physical scene headlessly")
    run.add_argument("project")
    run.add_argument("--steps", type=int, default=500)
    run.add_argument("--trace", help="write sampled state trace JSONL")
    run.add_argument("--sample-every", type=int, default=10)
    studio = commands.add_parser("studio", help="open native desktop studio")
    studio.add_argument("project")
    args = parser.parse_args(argv)
    try:
        if args.command == "studio":
            from .ui import launch
            return launch(args.project)
        config = load_config(args.project)
        if args.command == "run":
            from .session import create_session
            if not 1 <= args.steps <= config.max_steps or args.sample_every < 1:
                raise ConfigError("steps must be within project limit and sample-every positive")
            session = create_session(config)
            if args.trace:
                # Exclusive creation avoids overwriting a previous experimental trace.
                with Path(args.trace).open("x", encoding="utf-8") as out:
                    out.write(json.dumps({"kind": "manifest", "version": __version__, "config": config.to_dict(),
                                          "config_sha256": config.fingerprint}, allow_nan=False) + "\n")
                    out.write(json.dumps(session.record(), allow_nan=False) + "\n")
                    while session.tick < args.steps and not session.finished:
                        before = session.tick
                        rec = session.advance(min(args.sample_every, args.steps - session.tick))
                        if session.tick <= before and not session.finished:
                            raise RuntimeError("session did not advance the authoritative clock")
                        out.write(json.dumps(rec, allow_nan=False) + "\n")
            else:
                session.advance(args.steps)
            kind = "collaboration_run" if config.scene_id == "assembly_collaboration_demo" else "physics_foundation_run"
            print(json.dumps({"kind": kind, "config_sha256": config.fingerprint,
                              "state": session.record()}, indent=2, allow_nan=False))
            return 0
        if args.command == "normalize":
            save_config(config, args.output)
        print(json.dumps({"valid": True, "schema_version": 1, "name": config.name,
                          "sha256": config.fingerprint}, indent=2))
        return 0
    except (ConfigError, OSError, RuntimeError, ImportError, ValueError) as exc:
        print(f"Studio error: {exc}", file=sys.stderr)
        return 2


