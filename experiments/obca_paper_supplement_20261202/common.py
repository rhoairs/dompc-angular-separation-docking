"""Paths and integrity checks for the frozen publication supplement."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FROZEN=HERE.parent/'compact_obca_trust_20261202'
RESULTS=HERE/'results'
BASELINE=HERE.parent/'generalization_20261201'/'results'/'benchmark'
BENCHMARK=FROZEN/'results'/'final'/'gate2'/'parallel'


def read(path):
    return json.loads(path.read_text())


def assert_frozen():
    protocol=read(FROZEN/'results'/'final'/'protocol.json')
    checks=protocol['manifests'] | protocol['sources']
    for name,sha in checks.items():
        actual=hashlib.sha256((FROZEN/name).read_bytes()).hexdigest()
        if actual!=sha:
            raise RuntimeError(f'Frozen source changed: {name}')
    return checks
