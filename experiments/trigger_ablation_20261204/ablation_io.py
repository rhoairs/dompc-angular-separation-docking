"""Read-only archive access and the ten-file provenance checks."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ROOT = EXPERIMENTS.parent
FROZEN = EXPERIMENTS / "compact_obca_trust_20261202"
EXT = EXPERIMENTS / "extended_eval_20261203"
BASE = EXPERIMENTS / "generalization_20261201"
DEV = ("development_1", "development_2")
ARMS = ("DOMPC", "No-Search", "Reactive-Stitch", "Full Proposed")
NEW_ARMS = ARMS[1:3]


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as fp:
        return sha256(fp.read()).hexdigest()


def verify(stage=None):
    contract = read(FROZEN / "results/final/protocol.json")
    required = set((
        "regression.json", "benchmark.json", "run_obca.py", "compact_model.py",
        "local_search.py", "obca_geometry.py", "obca_reeds_shepp.py", "local_walls.py", "run_protocol.py",
    ))
    hashes = contract["manifests"] | contract["sources"]
    assert set(hashes) == required, "Unexpected frozen protocol schema"
    expected = {FROZEN / name: h for name, h in hashes.items()}
    expected[EXT / "benchmark_50.json"] = read(EXT / "benchmark_50_sha256.json")["sha256"]
    evidence = {}
    for path, want in expected.items():
        actual = sha(path) if path.is_file() else None
        evidence[str(path.relative_to(ROOT))] = dict(expected=want, actual=actual, match=actual == want)
    if stage:
        path = HERE / "sha256_verify.json"
        record = read(path) if path.exists() else {}
        if stage == "after":
            initial = record["before"]
            assert initial["passed"] and set(initial["files"]) == set(evidence)
            for name, row in evidence.items():
                row["matches_before"] = row["actual"] == initial["files"][name]["actual"]
                row["match"] &= row["matches_before"]
        record[stage] = dict(time_local=datetime.now().astimezone().isoformat(),
                             passed=all(row["match"] for row in evidence.values()), files=evidence)
        write(path, record)
    failed = [name for name, row in evidence.items() if not row["match"]]
    if failed:
        raise RuntimeError(f"Frozen SHA-256 mismatch: {failed}")
    return evidence


def cases():
    manifest = read(EXT / "benchmark_50.json")
    prior = read(FROZEN / "benchmark.json")
    dev = {case["id"]: case for case in read(FROZEN / "regression.json")}
    assert len(manifest) == len({c["id"] for c in manifest}) == 50
    assert manifest[:20] == prior and all(c["precheck"]["clearance_lower_bound_m"] >= .08 for c in manifest)
    return manifest + [dev[name] for name in DEV]


def method_path(case, arm, index=None, serial=False):
    identifier = case["id"]
    if arm in NEW_ARMS:
        return HERE / ("serial" if serial else "parallel") / arm / identifier / "obca"
    if arm == "Full Proposed":
        if identifier in DEV:
            return FROZEN / "results/final/gate1" / identifier / "obca"
        return ((FROZEN / "results/final/gate2/parallel" if index < 20 else
                 EXT / "results/benchmark/parallel") / identifier / "obca")
    if arm != "DOMPC" or identifier in DEV:
        raise ValueError((identifier, arm))
    return ((BASE / "results/benchmark" if index < 20 else EXT / "results/benchmark/parallel")
            / identifier / "official")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("before", "after"))
    stage = parser.parse_args().stage
    values = verify(stage)
    print(stage, f"{len(values)}/10 SHA-256 matched", flush=True)
