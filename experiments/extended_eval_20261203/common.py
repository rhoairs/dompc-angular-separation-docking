"""Integrity checks and paths for the independent extended evaluation."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FROZEN = EXP / 'compact_obca_trust_20261202'
BASE = EXP / 'generalization_20261201'
RESULTS = HERE / 'results'
GATE = ('development_1', 'development_2', 'A04', 'B05', 'C04', 'D04')
GROUP_SIZES = {'A': 13, 'B': 13, 'C': 12, 'D': 12}
SOURCE_NAMES = ('regression.json', 'benchmark.json', 'run_obca.py', 'compact_model.py',
                'local_search.py', 'obca_geometry.py', 'obca_reeds_shepp.py', 'local_walls.py',
                'run_protocol.py')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(update=False):
    archived = read(FROZEN / 'results/final/protocol.json')
    expected = archived['manifests'] | archived['sources']
    assert set(expected) == set(SOURCE_NAMES)
    rows = {}
    for name in SOURCE_NAMES:
        value = sha(FROZEN / name)
        rows[name] = dict(expected=expected[name], actual=value, match=value == expected[name])
    if update:
        write(HERE / 'sha256_verify.json', rows)
    if not all(row['match'] for row in rows.values()):
        raise RuntimeError('Frozen code or scenario manifest mismatch')
    return rows


def manifest():
    path = HERE / 'benchmark_50.json'
    assert sha(path) == read(HERE / 'benchmark_50_sha256.json')['sha256']
    cases = read(path)
    assert len(cases) == 50 and len({c['id'] for c in cases}) == 50
    assert cases[:20] == read(FROZEN/'benchmark.json')
    assert all(sum(c['group']==g for c in cases)==n for g,n in GROUP_SIZES.items())
    assert min(c['precheck']['clearance_lower_bound_m'] for c in cases)>=.08
    return cases
