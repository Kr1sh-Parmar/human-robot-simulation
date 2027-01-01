"""Private source/evidence snapshot, explicitly not an installer."""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FOLDERS=('src','assets','data','configs','docs','tests','tools','validation')
TOP=('AGENTS.md','README.md','PLAN.md','STATUS.md','pyproject.toml','requirements-lock.txt','requirements-gymnasium-lock.txt','.gitignore')
EXCLUDE={'__pycache__','.pytest_cache','.git','.run.lock','pause.request'}

def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();out=a.output.resolve()
    if out.exists():p.error('choose a new source ZIP')
    if list((ROOT/'validation/results').rglob('.run.lock')):p.error('settle all active trial runs before snapshotting')
    paths=[ROOT/n for n in TOP]+sorted(ROOT.glob('Launch-*.cmd'))
    for name in FOLDERS:
        paths.extend(x for x in (ROOT/name).rglob('*') if x.is_file() and not any(c in EXCLUDE for c in x.relative_to(ROOT).parts) and x.suffix not in ('.pyc','.pyo') and not x.is_symlink())
    assert all(x.is_file() and x.resolve().is_relative_to(ROOT) for x in paths)
    entries={}
    for x in paths:
        raw=x.read_bytes();entries[x.relative_to(ROOT).as_posix()]={'sha256':sha(raw),'bytes':len(raw)}
    manifest={'schema_version':1,'scope':'Private research source and validation evidence. Excludes venv, wheels and installer/archive binaries; not standalone or public redistribution clearance. Historical results have their own provenance.','files':dict(sorted(entries.items()))}
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,meta in manifest['files'].items():
            raw=(ROOT/name).read_bytes();assert len(raw)==meta['bytes'] and sha(raw)==meta['sha256'],f'changed during snapshot: {name}'
            z.writestr(name,raw)
        z.writestr('SOURCE-EVIDENCE-MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        loaded=json.loads(z.read('SOURCE-EVIDENCE-MANIFEST.json'));assert loaded==manifest
        assert set(z.namelist())==set(entries)|{'SOURCE-EVIDENCE-MANIFEST.json'}
        for name,meta in entries.items():
            raw=z.read(name);assert sha(raw)==meta['sha256'] and len(raw)==meta['bytes']
    print(json.dumps({'path':str(out),'files':len(entries),'bytes':out.stat().st_size,'sha256':sha(out.read_bytes())},indent=2))
if __name__=='__main__':main()
