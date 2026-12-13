"""Run one frozen docking case and controller per process."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FROZEN = EXPERIMENTS / "compact_obca_trust_20261202"
EXTENDED = EXPERIMENTS / "extended_eval_20261203"
MAIN = ("DOMPC", "No-Search", "Reactive-Stitch", "Full Proposed")
STRUCTURAL = {
    "No-Wall-No-Trust": "compact_obca_20261202",
    "Four-Corner-No-Trust": "compact_obca_refine_20261202",
}


def cases():
    files = (FROZEN / "regression.json", EXTENDED / "benchmark_50.json")
    return {case["id"]: case for path in files for case in json.loads(path.read_text())}


def run(args, case, output):
    sys.path.insert(0, str(ROOT / "workspace/library"))
    sys.path.insert(0, str(EXPERIMENTS / "rl_pretrain_20261030"))

    if args.method == "DOMPC":
        sys.path.insert(0, str(EXPERIMENTS / "carla_cloud_20261204"))
        from carla_plant import adapted_run
        sys.path.insert(0, str(EXPERIMENTS / "generalization_20261201"))
        import runner as baseline

        return adapted_run(baseline, "dompc", output / "build/dompc", max_ticks=args.ticks)(
            case, "official", output
        )
    if args.noise_level:
        sys.path.insert(0, str(EXTENDED))
        import numpy as np
        from controller_wrapper import GoalObservation, route_b

        sensor = GoalObservation(case["goal"], args.noise_level, args.seed)
        metrics = route_b(sensor)(case, output, args.ticks)
        np.savetxt(
            output / case["id"] / "obca" / "goal_observations_10hz.csv",
            sensor.records,
            delimiter=",",
            header=("tick,distance_true_m,active,scale,noise_x_m,noise_y_m,noise_yaw_rad,"
                    "target_x_m,target_y_m,target_yaw_rad"),
            comments="",
        )
        return metrics
    if args.method == "Dual-OBCA":
        sys.path.insert(0, str(EXPERIMENTS / "obca_paper_supplement_20261202"))
        from ablation_runner import make_runner

        return make_runner("dual").run(case, output, args.ticks)
    if args.method in STRUCTURAL:
        sys.path.insert(0, str(EXPERIMENTS / STRUCTURAL[args.method]))
        from run_obca import run as structural_run

        return structural_run(case, output, args.ticks)

    sys.path.insert(0, str(EXPERIMENTS / "trigger_ablation_20261204"))
    from trigger_wrapper import runner

    return runner(args.method)(case, output, args.ticks)


def main():
    manifest = cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--case", choices=manifest)
    parser.add_argument("--method", choices=(*MAIN, "Dual-OBCA", *STRUCTURAL), default="Full Proposed")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--ticks", type=int, help="Short integration check instead of a complete trial")
    parser.add_argument("--noise-level", choices=("Level-1", "Level-2", "Level-3"))
    parser.add_argument("--seed", type=int, choices=(10517, 20639, 30873), default=10517)
    args = parser.parse_args()
    if args.list_cases:
        print("\n".join(manifest))
        return
    if args.case is None:
        parser.error("specify --case or --list-cases")
    if args.ticks is not None and args.ticks < 2:
        parser.error("--ticks must be at least 2")
    if args.noise_level and args.method != "Full Proposed":
        parser.error("--noise-level applies to Full Proposed")
    case = manifest[args.case]
    if args.method in STRUCTURAL:
        cases_in_original_study = {"development_1", "development_2", "A04", "B05", "C04", "D04"}
        if args.case not in cases_in_original_study:
            parser.error("select one of the six Gate 1 cases for the structural ablation")
    subdir = args.method.lower().replace(" ", "-")
    if args.noise_level:
        subdir += f"-{args.noise_level.lower()}-seed-{args.seed}"
    run(args, case, args.output.resolve() / subdir)


if __name__ == "__main__":
    main()
