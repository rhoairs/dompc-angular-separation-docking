# Dynamic Objective MPC with Stabilized Angular Separation and Predictive Replanning for Cluttered Docking

[![DOI](https://zenodo.org/badge/github/1494937671.svg)](https://doi.org/10.5281/zenodo.25153825)

Xinyuan Yang, Gengshen Cui — Guilin University of Electronic Technology, Guilin 541004, China

This repository reproduces the simulations for the accompanying manuscript. Full Proposed extends Dynamic Objective MPC (DOMPC) with an angular parameterization of vehicle–obstacle separation, a dynamic angle trust region, and rectangular support-function constraints for nearby walls. The controller uses its 70-step prediction to detect potential contact and loss of progress. It then searches for a local path with a Dial-bucket Dijkstra distance field, Hybrid A*, and Reeds–Shepp connections. An accepted path enters the same MPC instance after a deterministic delay of three control cycles.

## Reported results

| Evaluation | Result |
| --- | ---: |
| Full Proposed, all 50 scenarios | 88.0% docking success |
| Full Proposed, 30 independent holdout scenarios | 83.3% docking success |
| Full Proposed vs. equal-budget Reactive-Stitch, all 50 scenarios | +30.0 percentage points |
| Angular-OBCA vs. Dual-OBCA, six representative cases | 52.4% lower pooled P95 acados solve time (20.88 → 9.94 ms) |
| Full Proposed, CARLA 0.9.16 A06 | Stable docking at 86.06 s, zero contact |

The P95 comparison covers acados solves. The vehicle state updates every 0.01 s in simulation. CARLA A06 uses a Seat Leon and the shared open-apron scene. The active docking walls and external obstacles are rigid bodies. The inactive approach lane marking at the apron has no rigid body. Simulation results depend on the stated geometry, vehicle, and evaluation settings.

## Repository layout

| Path | Contents |
| --- | --- |
| `tools/reproduce.py` | Headless, one-scenario entry point for the benchmark and ablations |
| `configs/` | Integrity checksums and the original track 6 geometry and configuration |
| `experiments/compact_obca_trust_20261202/` | Full Proposed, local search, 1 ms collision audit, Dev-1 and Dev-2, and the original 20 scenarios |
| `experiments/extended_eval_20261203/` | Frozen 50-scenario manifest, with the original 20 first and 30 holdout scenarios last, and the ChArUco AR(1) observation wrapper |
| `experiments/trigger_ablation_20261204/` | No-Search and Reactive-Stitch |
| `experiments/obca_paper_supplement_20261202/` | Dual-OBCA comparison |
| `experiments/compact_obca_20261202/`, `experiments/compact_obca_refine_20261202/` | No-wall and four-corner wall variants, both without the angular trust region |
| `experiments/carla_cloud_20261204/` | Optional CARLA A06 closed loop, flat OpenDRIVE map, scene manifest, and chassis calibration |
| `workspace/`, other `experiments/` modules | Upstream DOMPC and supporting simulation and controller code |

## Installation

Use Linux x86-64, Python 3.12 with its development headers, a C compiler, Make, CMake, Git, and curl. Run the build in a checkout whose absolute path has no spaces, or mount the repository at a path such as `/release` in a container. The generated acados Makefiles can contain unquoted paths.

Run these commands from the repository root.

```bash
sha256sum -c configs/frozen.sha256
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools<81' setuptools_scm wheel
python -m pip install -r requirements.txt

export ACADOS_SOURCE_DIR="$PWD/.deps/acados"
git clone --depth 1 --branch v0.4.4 --recurse-submodules https://github.com/acados/acados.git "$ACADOS_SOURCE_DIR"
test "$(git -C "$ACADOS_SOURCE_DIR" rev-parse HEAD)" = 5c98c317416a9bb335a99d1bf7933a04712ea72b
cmake -S "$ACADOS_SOURCE_DIR" -B "$ACADOS_SOURCE_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACADOS_SOURCE_DIR" \
  -DACADOS_PYTHON=ON -DACADOS_SILENT=ON -DACADOS_WITH_OPENMP=OFF \
  -DBLASFEO_TARGET=X64_AUTOMATIC -DHPIPM_TARGET=X64_AUTOMATIC
cmake --build "$ACADOS_SOURCE_DIR/build" --parallel 4
cmake --install "$ACADOS_SOURCE_DIR/build"

mkdir -p "$ACADOS_SOURCE_DIR/bin"
curl -fL --retry 3 -o "$ACADOS_SOURCE_DIR/bin/t_renderer" \
  https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux
printf '%s  %s\n' 390063f34a8e13620564b4a136012270168e1421dd7920a747048749e1d99718 \
  "$ACADOS_SOURCE_DIR/bin/t_renderer" | sha256sum -c
chmod +x "$ACADOS_SOURCE_DIR/bin/t_renderer"
python -m pip install --no-build-isolation -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"

export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Headless reproduction

```bash
python tools/reproduce.py --list-cases
python tools/reproduce.py --case development_1 --method 'Full Proposed' --ticks 3
python tools/reproduce.py --case A06 --method 'Full Proposed'
python tools/reproduce.py --case A06 --method DOMPC
python tools/reproduce.py --case A06 --method No-Search
python tools/reproduce.py --case A06 --method Reactive-Stitch
python tools/reproduce.py --case A04 --method Dual-OBCA
python tools/reproduce.py --case A04 --method No-Wall-No-Trust
python tools/reproduce.py --case A04 --method Four-Corner-No-Trust
python tools/reproduce.py --case A04 --method 'Full Proposed' --noise-level Level-1 --seed 10517
```

Omit `--ticks` for a complete run. Each method writes its own results under `runs/` by default, including per-case `metrics.json` and time series. The first run compiles the solver and may also compile Numba functions. Run first-time solver builds serially when sharing a checkout. Dev-1 and Dev-2 use the identifiers `development_1` and `development_2`. The three observation-noise levels accept seeds `10517`, `20639`, and `30873`. Compare solve times under the same single-process CPU load. The collision audit samples interpolated vehicle poses at 1 ms.

## Optional CARLA A06

Use the CARLA 0.9.16 Linux server and its matching Python 3.12 client. Start the server as an unprivileged user. The driver loads the supplied flat OpenDRIVE map and creates the rigid walls and obstacles from the A06 manifest. Run the three controllers sequentially against the same server, with the supplied Seat Leon calibration and shared 150 ms software delay.

```bash
# In the CARLA 0.9.16 distribution directory
./CarlaUE4.sh -RenderOffScreen -quality-level=Low -carla-port=2000
```

```bash
# In the repository root, with the Python environment active
python -m pip install carla==0.9.16
for method in dompc reactive obca; do
  python experiments/carla_cloud_20261204/02_run_closed_loop.py \
    --case a06 --method "$method" --sw-delay-ms 150 --output "runs/carla/a06-$method"
done
```

Each run records a CARLA log, frame telemetry, metrics, and the scene objects. The metrics include PhysX contact events and the 1 ms interpolated SAT clearances for both the nominal controller rectangle and the measured CARLA vehicle bounding box.

## Citation and licenses

```bibtex
@misc{yang2026dompc,
  author = {Yang, Xinyuan and Cui, Gengshen},
  title = {Dynamic Objective {MPC} with Stabilized Angular Separation and Predictive Replanning for Cluttered Docking},
  year = {2026},
  note = {Under review / Code release},
  doi = {10.5281/zenodo.25153825}
  url = {https://doi.org/10.5281/zenodo.25153825}
}
```

The project contributions use the MIT License in [LICENSE](LICENSE). The upstream DOMPC component from [Schumann et al.](https://github.com/uulm-mrm/dynamic_objective_mpc/tree/0a4e88fe28b04c3e6b276bd53ee80e6829e16709) retains its [Apache-2.0 license](workspace/LICENSE). The Reeds–Shepp adaptations retain the PythonRobotics MIT license in their respective `REEDS_SHEPP_LICENSE` files.
