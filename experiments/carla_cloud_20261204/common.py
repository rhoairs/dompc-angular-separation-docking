"""Paths, frozen-file verification, and the simulation coordinate contract."""

import json
from pathlib import Path
import sys

import numpy as np
from integrity import EXTENDED, FROZEN, HERE, ROOT, digest as sha256, verify as verify_frozen

SOURCE_MAP = ROOT / "configs/track6/scenario.npz"
CASE_IDS = {"a06": "A06"}
DT = 0.01
SUBSTEP = 0.005
AUDIT_DT = 0.001
VEHICLE = dict(lf=3.6775, lb=0.8027184009552002, width=2.069, wheelbase=2.875, steer_max=0.60)
BLUEPRINTS = ("vehicle.mercedes.sprinter", "vehicle.audi.etron", "vehicle.tesla.model3")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def case_data(key):
    source = (EXTENDED / "benchmark_50.json" if key == "a06" else
              FROZEN / ("regression.json" if key.startswith("dev") else "benchmark.json"))
    return next(c for c in read_json(source) if c["id"] == CASE_IDS[key])


def cloud_import_paths():
    for relative in ("workspace/library", "experiments/rl_pretrain_20261030",
                     "experiments/generalization_20261201", "experiments/compact_obca_trust_20261202",
                     "experiments/trigger_ablation_20261204"):
        sys.path.insert(0, str(ROOT / relative))


def wrap_pi(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


class CoordinateFrame:
    def __init__(self, translation=(0., 0.), gamma_rad=0.):
        self.translation = np.asarray(translation, dtype=float)
        self.gamma = float(gamma_rad)
        c, s = np.cos(self.gamma), np.sin(self.gamma)
        self.matrix = np.array([[c, -s], [s, c]]) @ np.diag([1., -1.])

    @classmethod
    def from_manifest(cls, manifest):
        frame = manifest["frame"]
        return cls(frame["translation_m"], frame["gamma_rad"])

    def points_to_carla(self, xy):
        return np.asarray(xy) @ self.matrix.T + self.translation

    def points_to_mpc(self, xy):
        return (np.asarray(xy) - self.translation) @ self.matrix

    def pose_to_carla(self, pose):
        xy = self.points_to_carla(pose[:2])
        return [*xy.tolist(), float(np.rad2deg(wrap_pi(self.gamma - pose[2])))]

    def pose_to_mpc(self, pose):
        xy = self.points_to_mpc(pose[:2])
        return np.array([*xy, wrap_pi(self.gamma - np.deg2rad(pose[2]))])
