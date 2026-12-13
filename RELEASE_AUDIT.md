# 本地开源包审阅清单

本包包含 Dev-1、Dev-2、原始基准 20 组和独立留出 30 组。50 组清单的前 20 条与原始基准逐项相同，留出 A/B/C/D 组分别有 8、8、7、7 例。A06 物理仿真使用论文归档的 Seat Leon 标定与 open_exit 实体布局。

## 副本路径清洗

| 文件与行号 | 改动 |
| --- | --- |
| `experiments/official_obstacle_20261130/run.py:15–16` | 从发布根目录的 `configs/track6/` 读取官方走廊数据。 |
| `experiments/carla_cloud_20261204/common.py:10–11` | 复用同一份官方地图，公开物理仿真场景限定为 A06。 |
| `experiments/carla_cloud_20261204/02_run_closed_loop.py:35,39` | 命令行默认场景为 `a06`，默认使用包内标定，仍可通过参数指定标定文件。 |
| `experiments/carla_cloud_20261204/calibration_a06.json:1` 起 | 从归档标定提取版本校验、车型、转向曲线、前进与倒车增益、后轴偏移和延迟。剔除原诊断图片路径、Vulkan ICD 路径、回放信息及非运行字段。 |
| `tools/reproduce.py` | 新增统一入口，生成的评估数据写入 `runs/`。冻结的控制器实现与场景定义按原字节复制。 |

根 MIT 许可证用于本项目贡献。保留与官方仓库快照一致的 `workspace/` 上游文件、原 Apache-2.0 许可证及三份 Reeds–Shepp MIT 声明。通过 README 给出的统一入口可以独立生成逐场景数据。旧的归档对比脚本仍依赖历史记录。

## 排除项与自检

- 排除 `paper/`、所有手稿、编译产物、缓存、项目环境、IDE 和 Git 元数据、历史训练与运行输出、逐帧 CSV、录像、动图、截图、安装包、凭据配置及超过 20 MB 的文件。
- 原工作区 10 项锁定文件与打包前及归档的 SHA-256 均一致，发布副本也通过 10 项校验。哈希与相对路径见 [configs/frozen.sha256](configs/frozen.sha256)。
- 全部 70 个 Python 文件通过 `python3 -m py_compile`，README 的 4 段 Shell 命令通过 `bash -n`。扫描未发现个人绝对路径、疑似凭据或排除项。
- Full Proposed、DOMPC、No-Search、Reactive-Stitch、Dual-OBCA、无壁面和四角壁面七个入口通过短程试跑。噪声入口通过短程试跑、10 Hz 零阶保持检查和采样文件生成检查。
- 发布副本完整重跑 A06 运动学闭环，87.71 s 停靠，零碰撞，1 次搜索并成功注入。最小外障／原走廊净空分别为 0.1645／0.5143 m。非计时轨迹和分离变量与归档逐比特一致，搜索事件、注入事件和换段时刻一致。
- CARLA A06 的场景与标定通过校验，驱动入口通过运动学冒烟。86.06 s 来自论文的 CARLA 物理归档。本轮验证未启动 CARLA 物理仿真。
- 试跑产生的日志、轨迹及构建目录已从发布副本清除。

## 体量与最大五项

共 91 个文件，总计 1,555,654 字节（1.484 MiB）。

| 路径 | 字节 |
| --- | ---: |
| `experiments/carla_cloud_20261204/scene_manifest_a06.json` | 832,065 |
| `experiments/extended_eval_20261203/benchmark_50.json` | 58,013 |
| `workspace/library/corridor_planning_lib/corridor_planner.py` | 39,451 |
| `workspace/library/corridor_planning_lib/mpc/ocp_settings.py` | 35,578 |
| `experiments/status4_solver_20261201/soft_obstacle.py` | 23,505 |

## 完整目录树

```text
dompc-angular-separation-docking/
├── configs/
│   ├── track6/
│   │   ├── configuration.json
│   │   └── scenario.npz
│   └── frozen.sha256
├── experiments/
│   ├── carla_cloud_20261204/
│   │   ├── 02_run_closed_loop.py
│   │   ├── calibration_a06.json
│   │   ├── carla_plant.py
│   │   ├── cloud_scene.py
│   │   ├── common.py
│   │   ├── flat_stage.xodr
│   │   ├── integrity.py
│   │   ├── scene_geometry.py
│   │   ├── scene_manifest_a06.json
│   │   └── vehicle_io.py
│   ├── compact_obca_20261202/
│   │   ├── REEDS_SHEPP_LICENSE
│   │   ├── compact_model.py
│   │   ├── local_search.py
│   │   ├── obca_geometry.py
│   │   ├── obca_reeds_shepp.py
│   │   └── run_obca.py
│   ├── compact_obca_refine_20261202/
│   │   ├── REEDS_SHEPP_LICENSE
│   │   ├── compact_model.py
│   │   ├── local_search.py
│   │   ├── local_walls.py
│   │   ├── obca_geometry.py
│   │   ├── obca_reeds_shepp.py
│   │   └── run_obca.py
│   ├── compact_obca_trust_20261202/
│   │   ├── results/
│   │   │   └── final/
│   │   │       └── protocol.json
│   │   ├── REEDS_SHEPP_LICENSE
│   │   ├── benchmark.json
│   │   ├── compact_model.py
│   │   ├── local_search.py
│   │   ├── local_walls.py
│   │   ├── obca_geometry.py
│   │   ├── obca_reeds_shepp.py
│   │   ├── regression.json
│   │   ├── run_obca.py
│   │   └── run_protocol.py
│   ├── extended_eval_20261203/
│   │   ├── benchmark_50.json
│   │   ├── benchmark_50_sha256.json
│   │   ├── common.py
│   │   └── controller_wrapper.py
│   ├── generalization_20261201/
│   │   ├── geometry.py
│   │   ├── hybrid.py
│   │   └── runner.py
│   ├── obca_paper_supplement_20261202/
│   │   ├── ablation_runner.py
│   │   ├── common.py
│   │   └── dual_obca.py
│   ├── official_obstacle_20261130/
│   │   ├── aisle.py
│   │   ├── layout.py
│   │   ├── run.py
│   │   ├── schedule.py
│   │   ├── tracking_cost.py
│   │   ├── warm_start.py
│   │   └── witness.py
│   ├── rl_pretrain_20261030/
│   │   ├── configs/
│   │   │   └── protocol.json
│   │   └── dompc_rl/
│   │       ├── __init__.py
│   │       ├── config.py
│   │       └── native.py
│   ├── status4_solver_20261201/
│   │   ├── experiment.py
│   │   ├── online_halfplanes.py
│   │   ├── online_seed.py
│   │   └── soft_obstacle.py
│   ├── topology_warm_start_20261201/
│   │   ├── closed_loop.py
│   │   ├── probe.py
│   │   └── search.py
│   └── trigger_ablation_20261204/
│       ├── ablation_io.py
│       └── trigger_wrapper.py
├── tools/
│   └── reproduce.py
├── workspace/
│   ├── library/
│   │   └── corridor_planning_lib/
│   │       ├── controllers/
│   │       │   └── pure_pursuit.py
│   │       ├── mpc/
│   │       │   ├── file_checker.py
│   │       │   ├── integrator_settings.py
│   │       │   ├── ocp_settings.py
│   │       │   └── real_vehicle_settings.py
│   │       ├── __init__.py
│   │       ├── corridor_planner.py
│   │       ├── data_structures.py
│   │       ├── dead_time_comp.py
│   │       ├── history.py
│   │       ├── param_setter.py
│   │       ├── params.py
│   │       ├── references.py
│   │       ├── transforms.py
│   │       ├── util.py
│   │       └── violations.py
│   ├── ros2/
│   │   └── scripts/
│   │       └── sim_vehicle.py
│   └── LICENSE
├── .gitignore
├── LICENSE
├── README.md
├── RELEASE_AUDIT.md
└── requirements.txt
```
