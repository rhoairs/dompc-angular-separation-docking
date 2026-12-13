"""Verify the original nine locks and the frozen 50-case manifest."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "experiments/compact_obca_trust_20261202"
EXTENDED = ROOT / "experiments/extended_eval_20261203"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(stage=None, ledger=HERE / "sha256_verify.json"):
    spec = json.loads((FROZEN / "results/final/protocol.json").read_text())
    original = spec["manifests"] | spec["sources"]
    expected_names = {"regression.json", "benchmark.json", "run_obca.py", "compact_model.py",
                      "local_search.py", "obca_geometry.py", "obca_reeds_shepp.py",
                      "local_walls.py", "run_protocol.py"}
    if set(original) != expected_names:
        raise RuntimeError("Nine-file freeze contract changed")
    paths = {FROZEN / name: value for name, value in original.items()}
    manifest = EXTENDED / "benchmark_50.json"
    expected = json.loads((EXTENDED / "benchmark_50_sha256.json").read_text())["sha256"]
    paths[manifest] = expected
    evidence = {str(p.relative_to(ROOT)): dict(expected=value, actual=digest(p))
                for p, value in paths.items()}
    if stage:
        content = json.loads(ledger.read_text()) if ledger.exists() else {}
        if stage == "after" and evidence != content.get("before"):
            raise RuntimeError("Frozen files differ from the verification at the start")
        content[stage] = evidence
        content[f"{stage}_time"] = datetime.now().astimezone().isoformat()
        temp = ledger.with_suffix(".tmp")
        temp.write_text(json.dumps(content, indent=2) + "\n")
        temp.replace(ledger)
    bad = [name for name, r in evidence.items() if r["expected"] != r["actual"]]
    if bad:
        raise RuntimeError(f"Frozen SHA-256 mismatch: {bad}")
    return {name: r["actual"] for name, r in evidence.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after", "check"))
    parser.add_argument("--ledger", type=Path, default=HERE / "sha256_verify.json")
    args = parser.parse_args()
    print(f"FROZEN_SHA256_OK {len(verify(args.stage if args.stage != 'check' else None, args.ledger))}/10")
