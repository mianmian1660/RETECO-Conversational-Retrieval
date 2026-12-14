# scripts/：shell 入口

只放 shell。Python 实现在 [src/](../src/README.md)。除 `fetch_jdk.sh` 外，所有脚本都会
`cd` 到仓库根目录，因此在任何目录下用 `bash scripts/<脚本>.sh` 都能跑。

## 一次性环境准备（在计算服务器 上执行）

| 脚本 | 作用 | 依赖 |
| --- | --- | --- |
| `bootstrap_server.sh` | 建检索侧 `.venv`（Python 3.12 + Pyserini）、记录依赖、下载试点数据与权重 | `scripts/fetch_jdk.sh`、`src/data/pilot.py`、`src/data/model.py` |
| `fetch_jdk.sh` | 下载并解出 JDK 21，写 `~/.local/jdks/java-home.txt` | 无 |
| `setup_sweep.sh` | 建 `.venv-sweep`（复用已有 Torch 只读路径），装十五方案依赖 | `.venv-generation` |

## 第一轮：选择性改写

| 脚本 | 作用 | 调用 | 一次性 |
| --- | --- | --- | --- |
| `pilot_baseline.sh` | 重算两域官方 train 基线，核对计划里的官方数字 | `vendor/starter_kit/official_baseline.py` | 是 |
| `run_pilot_rewrites.sh` | 两域试点全流程：冒烟 → 双卡改写 → 计分 → 内部验证 | `src/methods/rewrite.py`、`src/retrieval/rescore.py`、`src/common/selection.py`、`src/evaluation/validate_smoke.py` | 是 |
| `wait_and_run_pilot.sh` | 每 10 秒检查权重是否就位，齐全后接 `run_pilot_rewrites.sh` | 同上 | 是（仅首次下载权重时用） |
| `run_expanded_train.sh` | 11 域 train 扩跑 + 内部验证，决定是否冻结 | `src/data/track2.py`、`run_track2.sh`、`src/common/selection.py` | 否 |
| `run_final.sh` | 冻结后最终评测：dev → 策略 → 案例 → 验收 → 计时 | `src/data/track2.py`、`run_track2.sh`、`src/policy/final.py`、`src/evaluation/{cases,validate_runs,selection_errors,metrics}.py`、`run_all_timing.sh` | 否 |
| `run_track2.sh` | 单个划分的主流程：官方基线 → 双卡改写 → 逐域计分（被上面两个复用） | `vendor/starter_kit/official_baseline.py`、`src/methods/rewrite.py`、`src/retrieval/rescore.py` | 否 |
| `run_all_timing.sh` | 11 域 × 7 策略计时，两卡各一半 | `run_timing.sh`、`src/evaluation/timing.py` | 否 |
| `run_timing.sh` | 单域单卡：7 个策略依次计时，冷/热阶段分开 | `src/policy/benchmark.py` | 否 |

注意：`run_track2.sh` 的旧版本在注释里写过固定卡号，那只是历史记录；实际卡号由调用方
通过 `CUDA_VISIBLE_DEVICES` 决定。

## 第二轮：十五方案

没有 shell 入口，全部由任务账本驱动：

```bash
.venv/bin/python src/pipeline/orchestrate.py --root runs/method-sweep-20261202
```

环境用 `scripts/setup_sweep.sh` 准备；任务账本、冻结、复现分别在
`src/pipeline/{ledger,freeze,reproduce}.py`。

## 加新入口的规矩

- 只加 `.sh`，不要在 `scripts/` 放 `.py`。
- 文件头写清“做什么 / 用法 / 是否需要 GPU / 是否一次性”。
- 统一 `set -euo pipefail` 并 `cd "$(dirname "$0")/.."`。

## 第二轮五方案

所有命令从仓库根运行。`bash scripts/setup_round2.sh` 在服务器建立独立 `.venv-round2`，只新增固定版本的 PEFT、bitsandbytes 与 accelerate；不修改 `.venv-sweep` 或共享环境。

`src/pipeline/round2_run.py all` 是 Python 编排入口，调度 `ledger.py` 的 GPU 2/3 任务；代码和配置必须先经 Git 同步并核对提交号。开始前须完成 `round2_preflight.py`、`round2_chunks.py`，并准备固定修订模型。运行状态、日志和失败原因在新实验根的 `jobs/`。

完整新目录复跑：配置 `root` 指向新目录并完成 Git 同步后，在服务器仓库根执行：

```bash
.venv-sweep/bin/python src/pipeline/round2_bootstrap.py --dry-run
.venv-sweep/bin/python src/pipeline/round2_bootstrap.py
```

数据和固定版本模型、首轮 DIVER 前段索引仍留在服务器，只读复用；bootstrap 不覆盖任何已有实验目录。
