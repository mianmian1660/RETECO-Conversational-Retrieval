# src/：Python 实现（按职能分类）

`src/` 不是可安装的包，而是按职能分目录的脚本集合。每个文件既可被 import，也可直接执行：

```bash
python src/<目录>/<文件>.py --help     # 在仓库根目录执行
```

## 目录与文件

### common/ —— 跨流程共用
| 文件 | 作用 |
| --- | --- |
| `base.py` | 数据边界、指纹、排名、官方 BM25 接口、TREC 读写；`REPO` 指向仓库根（`parents[2]`） |
| `selection.py` | 同预算逻辑回归与对照策略的拟合并评估 |

### data/ —— 服务器取数、取模型
| 文件 | 作用 |
| --- | --- |
| `track2.py` | 按固定修订下载 11 域语料、对话、qrels；dev 锁在冻结之后 |
| `pilot.py` | 两域试点数据下载 |
| `model.py` | ConvSearch-R1 权重整仓下载（支持 `--metadata-only`） |
| `model_ranges.py` | 3B 权重分段并行下载、续传与 SHA256 验收 |
| `model_shards.py` | 十五方案专用模型下载：并行分段、断点续传、完整校验 |
| `bundle.py` | 官方资源一键下载入口（试点数据 + 权重） |

### methods/ —— 方法实现与生成
| 文件 | 作用 |
| --- | --- |
| `classical.py` | M01–M07：共享候选学习、语料词向量、历史选词、RM3 |
| `neural.py` | M08–M15：编码、提示迁移、MLP/DAN/BiGRU、DIVER/SPLADE 检索、Qwen 重排 |
| `rewrite.py` | 用作者权重改写追问（Transformers 后端，调用方钉住物理卡） |

`classical.py` 与 `neural.py` 各自横跨多个环节，是单体实现，不按子目录继续拆分。

### retrieval/ —— 检索与索引
| 文件 | 作用 |
| --- | --- |
| `rewrite_search.py` | 对 GPU 输出做官方 BM25 检索与 RRF 融合 |
| `index_benchmark.py` | 独立重建全部官方词法索引并记录耗时 |
| `rm3_calibration.py` | RM3 适配校准（保留原 TF 权重、移除反馈） |
| `baselines.py` | 冻结后全量重算 B0/B1，核验排名并记录预热后查询时间 |
| `rescore.py` | 改写文本重新检索、Top100 完整性与调用前特征 |

### policy/ —— 冻结前后的策略
| 文件 | 作用 |
| --- | --- |
| `final.py` | 读冻结配置，在全部 train 上拟合后一次性给 dev 打分（不调参） |
| `benchmark.py` | 同一批 dev 轮次上分别计时检索 / 选择 / 生成 |

### evaluation/ —— 审计、指标、报告
| 文件 | 作用 |
| --- | --- |
| `audit.py` | 独立数据/排序/指标审计（协议、基线导入、独立计分、bootstrap） |
| `metrics.py` | 从 TREC 与完整 qrels 重算指标，与记录逐项比对 |
| `validate_runs.py` | 提交前严格验收：自检 TREC + 官方格式检查器 |
| `validate_smoke.py` | biology 小段完整对话的端到端冒烟 |
| `cases.py` | 挑出可写进报告的典型案例 |
| `selection_errors.py` | 统计“选择改写”这个动作本身的对错 |
| `timing.py` | 汇总全域计时并断言测量条件一致 |
| `report.py` | 从独立审计结果生成主表、分域表、案例与产物清单 |
| `costs.py` | 真实计时、截断、回退、候选召回与种子/消融比较 |
| `diagnostics.py` | 只汇总已有产物：OOV、截断、回退、分数塌缩 |
| `rerank_probe.py` | 用 train 内验证输入隔离 Qwen3 BF16/position 数值问题 |

### pipeline/ —— 编排、账本、冻结、复现
| 文件 | 作用 |
| --- | --- |
| `orchestrate.py` | 全量实验依赖图：等资源、双卡排他、失败保留、可重启 |
| `ledger.py` | 任务账本：独立进程、卡号排他锁、不可覆盖日志 |
| `freeze.py` | 完整内部验证后冻结；缺方法/领域/索引时拒绝放行 dev |
| `reproduce.py` | 用冻结参数重训 NB，逐项核验完整 dev 的分数与排序 |

## 两条硬规则

**1. 跨目录 import 只有一种写法。** 每个文件头都有：

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

之后一律写从 `src/` 根出发的绝对路径：

```python
from common.base import REPO, config, dump, sha
from evaluation.audit import BASELINES, METRICS
import common.base as C
```

不要用相对导入（`src/` 不是包），也不要依赖 `PYTHONPATH`。新增文件照抄这 2 行。

**2. 深度变化要重算 `REPO`。** `src/` 下所有文件都在第二层，`parents[1]` 是 `src/`、`parents[2]` 才是仓库根。目前 `common/base.py`、`pipeline/ledger.py`、`methods/neural.py`、`evaluation/rerank_probe.py`、`retrieval/rescore.py` 显式使用 `parents[2]`；新增文件如果推导仓库根，务必核对。

## 与 shell 入口的关系

`scripts/` 的 shell 负责环境、卡号与顺序，`src/` 的 Python 负责计算。对应关系见
[scripts/README.md](../scripts/README.md)。round-1 代码使用 `Path('configs/...')`、
`Path('vendor/...')` 这类 cwd 相对路径，因此命令必须在**仓库根目录**执行。

## 第二轮 N01–N05

独立配置 `configs/round2_five.json`，服务器产物根 `runs/round2-five-20261202/`；不覆盖首轮。

- `common/round2.py`：完整历史接口、合法动作、精确锚点、train/valid 边界及 dev 冻结门。
- `retrieval/round2_chunks.py`：逐 token 全文覆盖、首块等价证明和新增块编码。
- `retrieval/round2_search.py`：冻结旧 DIVER 检索、全块父文档 MaxP、同生成的替换/追加控制。
- `methods/round2_generate.py`：N02、N03 的本地生成、实际初检反馈、逐字引用与 DIVER 过滤。
- `methods/round2_retpo.py`：固定修订的作者 RetPO 迁移对照；RETECO 历史接口适配。
- `methods/round2_candidates.py`：八来源上限的公共候选池，先规范化、去重，之后才检索打标签。
- `methods/round2_learning.py`：N04 的 QLoRA SFT/DPO（reference 为 SFT），N05 的 DeBERTa 窗口评分器。
- `pipeline/round2_run.py`：完整 fit/valid 依赖编排；`all` 在验证后调用 `round2_finalize.py` 冻结、三种子重拟合及 dev。
- `evaluation/round2_*.py`：输入/梯度检查、真实 train 效用、同池控制、独立 trec_eval 核验及分组统计报告。

模型选择只看完整对话留出的 valid 检索 nDCG，不按训练 loss 选。dev 门同时核对配置和冻结源码哈希。
任务失败停止依赖；账本保留命令、PID、GPU UUID、配置 SHA、退出码和日志。失败需先诊断后用新的任务名重试。

新目录完整复跑入口为 `pipeline/round2_bootstrap.py`：保持冻结参数与资源修订，只将配置中的 `root` 改为全新目录，经 Git 同步后先 `--dry-run` 核对，再启动。该入口拒绝覆盖已有实验，并建立预检、索引、候选、验证、训练三条依赖工作线；已有运行继续用 `round2_run.py all`。`evaluation/round2_backend.py` 在复用旧反馈缓存前验证全部初检 top5 与输入 token 等价。
