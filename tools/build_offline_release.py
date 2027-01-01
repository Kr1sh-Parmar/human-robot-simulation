"""Build/verify a private offline Windows development kit, never an EXE installer.

Build from the project's Python 3.12 x64 venv after filling release/wheelhouse.
Verification uses only the Python standard library and runs pre-install.
"""
from __future__ import annotations

import argparse
from collections import Counter
import email.parser
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import struct
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "RELEASE-MANIFEST.json"
TOP_LEVEL = (
    "AGENTS.md", "PLAN.md", "STATUS.md", "README.md", "pyproject.toml",
    "requirements-lock.txt", "requirements-gymnasium-lock.txt",
)
LICENSED_DATA = (
    "CW1.csv", "CW2.csv", "CW3.csv", "CW4.csv", "MW1.csv", "MW2.csv",
    "MW3.csv", "MW4.csv", "manifest.json", "zenodo-record.json",
)
# Research tests/validators require these data-only model artifacts and their
# small evaluation records. Native episode traces are intentionally omitted.
MODEL_EVIDENCE = (
    "timing_ridge_20261221/model.json",
    "timing_ridge_20261221/evaluation.json",
    "ppo_surrogate_20261221/model.json",
    "ppo_surrogate_20261221/training.json",
    "ppo_surrogate_20261221/evaluation.json",
)
FRANKA_REFERENCES = (
    "franka_arm.xacro", "franka_hand.xacro", "franka_robot.xacro",
    "joint_limits.yaml", "panda.urdf.xacro", "LICENSE", "NOTICE",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_path(value: str) -> PurePosixPath:
    # Reject normalization ambiguity, Windows drive overrides, alternate data
    # streams, backslashes, traversal, empty components and dotted endings.
    if not isinstance(value, str) or not value or ":" in value or "\\" in value:
        raise ValueError(f"unsafe relative path: {value!r}")
    components = value.split("/")
    if any(not c or c in {".", ".."} or c.rstrip(" .") != c for c in components):
        raise ValueError(f"unsafe relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value:
        raise ValueError(f"unsafe relative path: {value!r}")
    return path


def safe_file(root: Path, value: str) -> Path:
    rel = relative_path(value)
    path = root.joinpath(*rel.parts)
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"absent or outside allowed root: {value}")
    # A private kit must not unexpectedly package linked workspace content.
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)():
            raise ValueError(f"linked path is not accepted: {value}")
    return path


def allowed_source_files(root: Path) -> dict[str, Path]:
    names = set(TOP_LEVEL)
    for pattern in ("Launch-*.cmd", "configs/*.json", "docs/*.md",
                    "tests/test_*.py", "validation/*.py", "validation/*.md",
                    "tools/*.py", "assets/workcells/*.xml"):
        names.update(p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file())
    for pattern in ("*.py", "*.xml", "*.md"):
        names.update(p.relative_to(root).as_posix() for p in (root / "src/hrc_studio").rglob(pattern)
                     if "__pycache__" not in p.parts and p.is_file())
    for basename in ("Install-Offline.cmd", "Validate-Offline.cmd"):
        names.add("tools/" + basename)

    panda_manifest = "assets/robots/franka_emika_panda.manifest.json"
    names.add(panda_manifest)
    panda = json.loads(safe_file(root, panda_manifest).read_text(encoding="utf-8-sig"))
    if panda["license"] != "Apache-2.0":
        raise ValueError("unexpected Panda model license")
    for entry in panda["files"]:
        name = "assets/robots/franka_emika_panda/" + relative_path(entry["path"]).as_posix()
        path = safe_file(root, name)
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Panda source manifest mismatch: {name}")
        names.add(name)
    data_prefix = "data/public/lago_alvarez_2025/"
    record = json.loads(safe_file(root, data_prefix + "zenodo-record.json").read_text(encoding="utf-8-sig"))
    if record["id"] != 15340717 or record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("unexpected public calibration dataset version/license")
    data_manifest = json.loads(safe_file(root, data_prefix + "manifest.json").read_text(encoding="utf-8-sig"))
    for entry in data_manifest["files"]:
        name = data_prefix + relative_path(entry["path"]).as_posix()
        path = safe_file(root, name)
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"public timing source manifest mismatch: {name}")
    names.update(data_prefix + name for name in LICENSED_DATA)
    names.update("validation/references/franka_ros_35e1f65/" + name for name in FRANKA_REFERENCES)
    names.update("validation/results/" + name for name in MODEL_EVIDENCE)
    return {name: safe_file(root, name) for name in sorted(names)}


def normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def required_wheels(root: Path) -> dict[str, str]:
    requirements = {}
    for lock in ("requirements-lock.txt", "requirements-gymnasium-lock.txt"):
        for line in safe_file(root, lock).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.!+_-]+", line):
                raise ValueError(f"Non-pinned lock entry: {line}")
            name, version = line.split("==", 1)
            name = normalized_name(name)
            if name in requirements and requirements[name] != version:
                raise ValueError(f"conflicting lock versions: {name}")
            requirements[name] = version
    return requirements


def windows_python_312() -> bool:
    return (sys.platform == "win32" and sys.version_info[:2] == (3, 12)
            and struct.calcsize("P") == 8 and platform.machine().upper() == "AMD64")


def wheel_identity(path: Path) -> tuple[str, str]:
    with zipfile.ZipFile(path) as wheel:
        records = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA") and n.count("/") == 1]
        if len(records) != 1:
            raise ValueError(f"wheel METADATA ambiguous: {path.name}")
        meta = email.parser.BytesParser().parsebytes(wheel.read(records[0]))
        if not meta["Name"] or not meta["Version"]:
            raise ValueError(f"wheel metadata lacks name/version: {path.name}")
        return normalized_name(meta["Name"]), meta["Version"]


def allowed_wheels(root: Path, wheelhouse: Path) -> dict[str, Path]:
    if not windows_python_312():
        raise ValueError("build requires x64 Windows Python 3.12")
    # Build-time dependency only (pinned packaging wheel is in the native venv).
    # Verification of the assembled kit needs no installed third-party packages.
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version
    expected = required_wheels(root)
    actual = {}
    files = {}
    supported = set(sys_tags())
    for path in sorted(wheelhouse.glob("*.whl")):
        safe_file(wheelhouse, path.name)
        name, version = wheel_identity(path)
        if name not in expected:
            # Not a locked dependency: do not ship it even if in wheelhouse.
            continue
        parsed_name, parsed_version, _, tags = parse_wheel_filename(path.name)
        if parsed_name != name or parsed_version != Version(version):
            raise ValueError(f"filename/metadata mismatch: {path.name}")
        if not (tags & supported):
            raise ValueError(f"wheel not compatible with current Windows x64 Python 3.12: {path.name}")
        if Version(expected[name]) != parsed_version or name in actual:
            raise ValueError(f"incorrect version or ambiguous duplicate wheel: {path.name}")
        actual[name] = version
        files["wheelhouse/" + path.name] = path
    missing = set(expected) - set(actual)
    if missing:
        raise ValueError("wheelhouse incomplete: " + ", ".join(sorted(missing)))
    return files


def file_entry(root: Path, path: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha256(path)}


def verify(package: Path, *, strict: bool = True) -> dict:
    package = package.resolve()
    manifest_path = safe_file(package, MANIFEST)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("target") != "win-amd64-cpython-3.12":
        raise ValueError("unsupported manifest schema/target")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty/invalid manifest")
    names = [relative_path(e["path"]).as_posix() for e in entries]
    if MANIFEST.casefold() in {n.casefold() for n in names} or len({n.casefold() for n in names}) != len(names):
        raise ValueError("duplicate/self-referential manifest")
    for e in entries:
        path = safe_file(package, e["path"])
        if path.stat().st_size != e["bytes"] or sha256(path) != e["sha256"]:
            raise ValueError("package hash/size mismatch: " + e["path"])
    if strict:
        actual = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()}
        expected = set(names) | {MANIFEST}
        if actual != expected:
            raise ValueError(f"manifest file set mismatch; missing={sorted(expected - actual)}, "
                             f"unexpected={sorted(actual - expected)}")
    locks = required_wheels(package)
    actual_wheels = Counter(wheel_identity(package / n) for n in names if n.startswith("wheelhouse/"))
    if actual_wheels != Counter((k, v) for k, v in locks.items()):
        raise ValueError("wheel versions do not exactly match optional + base pins")
    return {"files": len(entries), "bytes": sum(e["bytes"] for e in entries),
            "wheels": sum(actual_wheels.values()), "manifest_sha256": sha256(manifest_path)}


def build(root: Path, wheelhouse: Path, name: str, *, archive: bool = False) -> dict:
    if not re.fullmatch(r"HRC-Studio-[A-Za-z0-9_-]+", name):
        raise ValueError("use a new release name HRC-Studio-<tag> (letters, digits, _, -)")
    release = root / "release"
    # Do not overwrite an existing kit or touch anything outside this project.
    if release.is_symlink() or getattr(release, "is_junction", lambda: False)():
        raise ValueError("linked release directory")
    release.mkdir(exist_ok=True)
    if not release.resolve().is_relative_to(root.resolve()):
        raise ValueError("release directory outside project")
    stage = release / name
    archive_path = release / f"{name}.zip"
    if stage.exists() or (archive and archive_path.exists()):
        raise FileExistsError("stage/archive already exists; choose a new name")

    files = allowed_source_files(root)
    # Install/validation wrappers must run from the root of the packaged kit.
    for cmd in ("Install-Offline.cmd", "Validate-Offline.cmd"):
        files[cmd] = files["tools/" + cmd]
    files.update(allowed_wheels(root, wheelhouse))
    hashes_before = {name: sha256(path) for name, path in files.items()}
    stage.mkdir(exist_ok=False)
    entries = []
    for name, source in sorted(files.items()):
        destination = stage.joinpath(*relative_path(name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        entry = file_entry(stage, destination)
        if entry["sha256"] != hashes_before[name]:
            raise ValueError(f"source changed while copying {name}; incomplete stage retained")
        entries.append(entry)
    if any(sha256(path) != hashes_before[name] for name, path in files.items()):
        raise ValueError("source changed during staging; incomplete stage retained")
    manifest = {
        "schema_version": 1,
        "name": stage.name,
        "target": "win-amd64-cpython-3.12",
        "scope": "Private offline Windows development kit; Python and compatible graphics drivers "
                 "required. Not standalone; public redistribution not cleared; clean-machine validation pending.",
        "includes": ["source/configs/tests/validation tooling", "licensed Panda and reference URDF files",
                     "CC-BY-4.0 timing dataset", "bounded synthetic and timing model artifacts",
                     "locked dependency wheelhouse"],
        "omits": ["Python installer", "venv", "native trial trajectories and generated experiment results",
                  "noncommercial RW4T candidate dataset", "papers and candidate metadata"],
        "files": entries,
    }
    with (stage / MANIFEST).open("x", encoding="utf-8") as writer:
        json.dump(manifest, writer, indent=2, ensure_ascii=False, allow_nan=False)
        writer.write("\n")
    result = verify(stage)
    result["stage"] = str(stage)
    if archive:
        with zipfile.ZipFile(archive_path, "x", allowZip64=True) as zipped:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    compression = zipfile.ZIP_STORED if path.suffix == ".whl" else zipfile.ZIP_DEFLATED
                    zipped.write(path, arcname=f"{stage.name}/{path.relative_to(stage).as_posix()}",
                                 compress_type=compression)
        with zipfile.ZipFile(archive_path) as zipped:
            if zipped.testzip() is not None:
                raise ValueError("archive CRC mismatch")
        result["archive"] = str(archive_path)
        result["archive_sha256"] = sha256(archive_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--wheelhouse", type=Path, default=ROOT / "release/wheelhouse")
    b.add_argument("--archive", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--package", type=Path, default=ROOT)
    v.add_argument("--allow-runtime-files", action="store_true",
                   help="Verify frozen inputs after install; ignore additional runtime files.")
    v.add_argument("--require-target", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        result = build(ROOT, args.wheelhouse.resolve(), args.name, archive=args.archive)
    else:
        if args.require_target and not windows_python_312():
            raise SystemExit("Windows x64 Python 3.12 required.")
        result = verify(args.package, strict=not args.allow_runtime_files)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


