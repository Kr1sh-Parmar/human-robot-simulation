"""Inventory pinned wheel license metadata and embedded notices; not legal clearance."""
from __future__ import annotations
import argparse, hashlib, json, re, zipfile
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT=Path(__file__).resolve().parents[1]

def norm(name):return re.sub(r'[-_.]+','-',name).lower()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);a=parser.parse_args()
    pins={}
    for path in [ROOT/'requirements-lock.txt',ROOT/'requirements-gymnasium-lock.txt']:
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                name,ver=line.strip().split('==');pins[norm(name)]=ver
    records=[];seen=set();errors=[]
    for path in sorted((ROOT/'release/wheelhouse').glob('*.whl')):
        with zipfile.ZipFile(path) as z:
            metas=[n for n in z.namelist() if n.endswith('.dist-info/METADATA') and n.count('/') == 1]
            if len(metas)!=1:errors.append(f'{path.name}: invalid metadata count');continue
            m=BytesParser(policy=default).parsebytes(z.read(metas[0]));name=m['Name'];v=m['Version'];key=norm(name)
            if key in seen or pins.get(key)!=v:errors.append(f'{name}: duplicate or pin mismatch')
            seen.add(key)
            try:installed=version(name)
            except PackageNotFoundError:installed=None
            if installed!=v:errors.append(f'{name}: installed mismatch {installed!r} vs {v!r}')
            notices=[]
            for n in z.namelist():
                if n.endswith('/'):continue
                base=n.rsplit('/',1)[-1].lower()
                if '/licenses/' in n.lower() or re.match(r'^(licen[cs]e|copying|copyright|notice)([._-]|$)',base):
                    raw=z.read(n);notices.append({'path':n,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
            declared=m.get('License-Expression') or m.get('License') or ''
            classifiers=[x for x in m.get_all('Classifier',[]) if x.startswith('License ::')]
            records.append({'name':name,'version':v,'installed':installed,'wheel':path.name,'wheel_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'license_expression':m.get('License-Expression'),'declared_license_summary':str(declared)[:200],'license_classifiers':classifiers,'license_files_declared':m.get_all('License-File',[]),'embedded_license_and_notice_files':notices,'needs_manual_review':not bool(declared or classifiers) or not bool(notices)})
    if seen!=pins.keys():errors.append('missing pinned wheels: '+repr(sorted(pins.keys()-seen)))
    res={'scope':'Local installed version, pinned wheel metadata and hashes; not legal opinion, SBOM transitive scan, binary attribution completeness or redistribution clearance. No new installation archive.','pin_count':len(pins),'wheel_count':len(records),'errors':errors,'records':records}
    with a.output.open('x',encoding='utf-8') as f:json.dump(res,f,indent=2,ensure_ascii=True)
    print('pins',len(pins),'wheels',len(records),'manual reviews',[r['name'] for r in records if r['needs_manual_review']],'errors',errors)
    return int(bool(errors))
if __name__=='__main__':raise SystemExit(main())

