from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/public/lago_alvarez_2025'
ROBOTS = ROOT / 'assets/robots'


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seconds(value: str) -> int:
    h, m, s = map(int, value.split('.'))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError(f'invalid timestamp: {value!r}')
    return h * 3600 + m * 60 + s


def verify_data(*, create: bool) -> list[tuple[int, int, int]]:
    record = json.loads((DATA / 'zenodo-record.json').read_text(encoding='utf-8-sig'))
    if record['id'] != 15340717 or record['metadata']['license']['id'] != 'cc-by-4.0':
        raise ValueError('unexpected dataset version/license')
    raw = []
    rows = []
    for obj in sorted(record['files'], key=lambda o: o['key']):
        path = DATA / obj['key']
        algo, expected = obj['checksum'].split(':', 1)
        if path.stat().st_size != obj['size'] or digest(path, algo) != expected:
            raise ValueError(f'upstream digest mismatch: {path}')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, delimiter=';')
            data = list(reader)
            headers = reader.fieldnames
        raw.append({'path': path.name, 'bytes': path.stat().st_size,
                    'upstream_checksum': obj['checksum'], 'sha256': digest(path, 'sha256'),
                    'rows': len(data), 'columns': headers})
        if path.stem.startswith('CW'):
            worker = int(path.stem[2:])
            for row in data:
                rows.append((worker, int(row['Units processed']),
                             seconds(row['R1 start']) - seconds(row['Grab'])))
    manifest = {'schema_version': 1, 'record_id': record['id'], 'doi': record['doi'],
                'license': record['metadata']['license']['id'], 'date_acquired': '2026-12-18',
                'record_sha256': digest(DATA / 'zenodo-record.json', 'sha256'),
                'files': raw, 'collaborative_tempo_proxy': {'rows': len(rows),
                'negative_rows': sum(v < 0 for _, _, v in rows)}}
    dest = DATA / 'manifest.json'
    if create:
        dest.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    elif json.loads(dest.read_text(encoding='utf-8')) != manifest:
        raise ValueError('dataset manifest mismatch')
    print(f"Dataset: {len(raw)} files match upstream size and checksums; {len(rows)} collaborative rows, {sum(v < 0 for _, _, v in rows)} negative tempo proxies")
    return rows


def verify_asset() -> None:
    manifest = json.loads((ROBOTS / 'franka_emika_panda.manifest.json').read_text(encoding='utf-8'))
    model = ROBOTS / 'franka_emika_panda'
    files = {p.relative_to(model).as_posix() for p in model.rglob('*') if p.is_file()}
    expected = {p['path'] for p in manifest['files']}
    if files != expected:
        raise ValueError('asset file set mismatch')
    for obj in manifest['files']:
        path = model / obj['path']
        if path.stat().st_size != obj['bytes'] or digest(path, 'sha256') != obj['sha256']:
            raise ValueError(f'asset digest mismatch: {path}')
    if not (model / 'LICENSE').exists() or manifest['license'] != 'Apache-2.0':
        raise ValueError('model licence missing')
    print(f"Asset: {len(files)} files match SHA-256 manifest; commit {manifest['source_commit']}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Verify frozen source assets and empirical data')
    parser.add_argument('--create-data-manifest', action='store_true', help='Initial acquisition only; checks upstream digests before creating manifest')
    parser.add_argument('--compare-v1', type=Path, help='Optional previous-release derived intervals.csv')
    args = parser.parse_args()
    verify_asset()
    rows = verify_data(create=args.create_data_manifest)
    if args.compare_v1:
        with args.compare_v1.open(encoding='utf-8-sig', newline='') as stream:
            old = [(int(r['worker']), int(r['unit']), int(r['grab_to_r1_seconds'])) for r in csv.DictReader(stream)]
        if old != rows:
            raise ValueError('v1 timing feature reproduction differs')
        print(f'v1 timing feature reproduction: all {len(old)} ordered rows match raw CSV')

if __name__ == '__main__':
    main()
