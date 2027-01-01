"""Focused offline kit integrity tests; source wheel verification is separate."""
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kit", ROOT / "tools/build_offline_release.py")
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)


@pytest.mark.parametrize("name", ["", "../outside", "a/../../b", "a//b", "a/./b",
                                  "C:/file", "a\\b", "file:stream", "/absolute", "x."])
def test_unsafe_path_rejected(name):
    with pytest.raises(ValueError, match="unsafe relative"):
        kit.relative_path(name)


def mini_kit(root):
    (root / "requirements-lock.txt").write_text("demo-package==1.0\n")
    (root / "requirements-gymnasium-lock.txt").write_text("# not required\n")
    (root / "payload.txt").write_text("sample payload\n")
    (root / "wheelhouse").mkdir()
    with zipfile.ZipFile(root / "wheelhouse/demo_package-1.0-py3-none-any.whl", "x") as z:
        z.writestr("demo_package-1.0.dist-info/METADATA", "Name: demo-package\nVersion: 1.0\n")
        # Vendored metadata should not be confused with the wheel itself.
        z.writestr("demo_package/_vendor/extra-1.0.dist-info/METADATA", "Name: extra\nVersion: 1.0\n")
    files = [kit.file_entry(root, p) for p in sorted(root.rglob("*")) if p.is_file()]
    manifest = {"schema_version": 1, "target": "win-amd64-cpython-3.12", "files": files}
    (root / kit.MANIFEST).write_text(json.dumps(manifest))
    return manifest


def test_integrity_rejects_changed_original_even_after_install(tmp_path):
    mini_kit(tmp_path)
    assert kit.verify(tmp_path)["files"] == 4
    (tmp_path / "runtime.txt").write_text("generated")
    with pytest.raises(ValueError, match="manifest file set mismatch"):
        kit.verify(tmp_path)
    assert kit.verify(tmp_path, strict=False)["wheels"] == 1
    (tmp_path / "payload.txt").write_text("tampered")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        kit.verify(tmp_path, strict=False)


def test_manifest_cannot_include_duplicate_casefold_or_traversal(tmp_path):
    m = mini_kit(tmp_path)
    m["files"].append({"path":"PAYLOAD.TXT", "bytes":0, "sha256":""})
    (tmp_path / kit.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ValueError, match="duplicate"):
        kit.verify(tmp_path)
    m["files"][-1]["path"] = "../outside"
    (tmp_path / kit.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ValueError, match="unsafe relative"):
        kit.verify(tmp_path)


def test_manifest_can_be_consistent_but_wrong_dependency_version(tmp_path):
    m = mini_kit(tmp_path)
    path = tmp_path / "requirements-lock.txt"
    path.write_text("demo-package==2.0\n")
    i = next(i for i,e in enumerate(m["files"]) if e["path"] == path.name)
    m["files"][i] = kit.file_entry(tmp_path, path)
    (tmp_path / kit.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ValueError, match="wheel versions"):
        kit.verify(tmp_path)
