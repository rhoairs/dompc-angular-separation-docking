from pathlib import Path
import json

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = json.loads((EXP / 'configs/protocol.json').read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
