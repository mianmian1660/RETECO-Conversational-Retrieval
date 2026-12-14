# RETECO 2a · 多轮对话检索

用户追问时，应该先改写问题，还是让检索器看见更多文档内容？在 11 个领域、507,141 篇文档、858 轮开发集追问上，**收益最大的是把长文档分块，按得分最高的块给文档排序（MaxP）**。

| 同一评测协议 | 宏 nDCG@10 | Recall@100 | MRR@100 |
| --- | ---: | ---: | ---: |
| 全历史 BM25 | 0.43875 | 0.82171 | 0.46364 |
| DIVER | 0.49076 | 0.92619 | 0.50955 |
| DIVER + 全文分块（N01） | **0.53714** | **0.94283** | **0.55381** |

N01 相对 DIVER 提高 **0.04638**，对话级 bootstrap 95% 区间为 [0.02650, 0.06751]。至少有一个长相关文档的 336 轮从 0.37627 提高到 0.50064，相关文档全短的 522 轮从 0.55834 降至 0.55243。两组领域构成不同，无法单独归因于长度。方案来自开发集诊断，尚未在隐藏测试集上验证。

## 团队 Dev 排行榜

[查看排行榜](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/tree/leaderboard) · [查看自动检查和发布日志](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/actions/workflows/dev-board.yml)

**成员在各自服务器评分，GitHub 检查汇总文件，维护者手动合并。** 首次发布成功后会创建 `leaderboard` 分支。首页上方的历史结果只供参考，不自动计入新榜。榜单使用公开 dev，成绩均为自报，不能当成官方隐藏测试成绩。

| 我要做什么 | 从最新 main 新建分支 | PR 里放什么 |
| --- | --- | --- |
| 提交成绩 | `score/用户名-实验名` | 只新增 `leaderboard/submissions/用户名/实验名.json` |
| 分享方法 | `method/用户名-方法名` | 实现、可公开的配置、测试和复现说明 |

两类 PR 可独立审核。调参时保留本地记录，选出想展示的实验再上榜。不要提交语料、标签、原始排名、模型、主机信息、密钥或个人路径。仓库公开，提交前检查文件和提交历史。

### 1. 在自己的实验服务器准备数据

以下命令从团队仓库根目录运行，示例使用有仓库写权限的成员账号。第一次先克隆仓库，后续从更新 main 开始。评分只需 Python 3.12、uv 和 CPU。训练与推理环境由成员自己配置。

```bash
git switch main
git pull --ff-only origin main
python3 src/data/track2.py --split train
```

在 train 内按完整对话划分训练和验证，选好方法后固定代码、配置和种子。确认 GPU 授权及可用性，按机器设置 CUDA_VISIBLE_DEVICES。只使用当前查询、允许的历史和官方语料，禁止用当前答案、相关文档标签或文档 ID 规律预测。固定方案后准备 dev。下面的仓库配置用于下载器核对域列表，不能代替你自己的实验配置。

```bash
python3 src/data/track2.py --split dev --freeze configs/frozen_selective.json
```

默认目录为 `~/datasets/reteco/track2_recor`。已有数据可跳过下载，在评分命令加 `--data /path/to/track2_recor`。程序按[文件清单](configs/dev_manifest.json)核对 11 域的语料、查询、qrels。版本不符时请在新目录准备固定版本，避免覆盖已有实验。

### 2. 运行算法，导出预测

在方法分支提交实际运行的代码，保存完整提交号。运行自己的算法，导出到忽略目录，例如 `runs/maxp-v1/biology.trec`、`runs/maxp-v1/drones.trec`，其余域名见清单。每个域一个文件，每轮恰好 100 个不同的本域文档。下面仅示意前两行。

```text
ex_3025_turn_1 Q0 doc_123 1 100 maxp
ex_3025_turn_1 Q0 doc_456 2 99 maxp
```

六列依次为查询 ID、Q0、文档 ID、名次、分数、方法标识。每轮从 1 连续排到 100，分数有限且严格递减。遇到同分先确定顺序，再用 `101 - rank` 编码。可复用 [write_run](src/common/base.py)。保留原始预测和配置供复核。

### 3. 在干净的成绩分支评分

以下示例假设仍在刚完成实验的方法提交上，工作区已干净，预测和实验配置保存在忽略的 runs 目录。将示例账号、实验名、配置、硬件和种子改成实际值。若从别处运行实验，直接填写当时的完整 40 位代码提交号。

```bash
AUTHOR=alice
EXP=maxp-v1
CODE_SHA=$(git rev-parse HEAD)
git fetch origin main
git switch --no-track -c "score/$AUTHOR-$EXP" origin/main
uv run --no-project --python 3.12 --with pytrec-eval-terrier==0.5.11 \
  python src/evaluation/score_dev.py \
  --runs "runs/$EXP" --config "runs/$EXP/config.json" --commit "$CODE_SHA" \
  --author "$AUTHOR" --experiment "$EXP" --method "DIVER + MaxP" \
  --hardware "2x RTX 4090" --seed 42
python3.12 src/evaluation/leaderboard.py
```

账号用本人 GitHub 用户名小写，实验名用小写字母、数字和短横线。相同路径不会覆盖。评分程序检查全部话题和文档，按语料过滤 qrels，用 pytrec_eval 先求域内均值，再等权平均 11 域。按未舍入的 nDCG@10 降序排名，同分并列。Recall@100、MRR@100 和硬件供参考。配置与预测只记录哈希，复查时需保留原文件。

### 4. 提交成绩 PR

```bash
git add "leaderboard/submissions/$AUTHOR/$EXP.json"
git diff --cached
git commit -m "Dev score $AUTHOR $EXP"
git push -u origin "score/$AUTHOR-$EXP"
```

在 GitHub 点击 **Compare & pull request**，目标选 main。写明方法、实验代码链接、与基线相比改了什么、是否参考过 dev。进入 **Files changed** 确认只有一个新增 JSON。在 **Checks → Dev leaderboard → review** 查看检查，打开 Actions 本次运行的 Summary 预览排名。失败时在原 PR 分支修正并 push，无需另开 PR。若需重新生成，先把本分支尚未合并的 JSON 移出提交目录。

### 5. 审核、合并和更新

- **维护者**核对 PR 作者、代码版本、方法说明和异常分数。检查项包括单文件新增、目录归属、数据版本声明、11 域、总计 858 轮、数值范围和三个宏平均。GitHub 无法仅凭 JSON 证实原始预测、配置或硬件，必要时请成员现场复算。
- **手动合并**检查通过的 PR。合并后 Actions 从 main 的全部成绩重建榜单，只向 leaderboard 分支发布生成的 README。无需自行修改榜单。发布失败时查看 Actions 日志，确认允许工作流写入该分支，再从 main 重跑工作流。
- **更正历史成绩**请联系维护者单独处理。普通成绩 PR 禁止覆盖或删除已合并记录。仓库未强制启用分支保护，维护者应拒绝未通过检查的合并。
- **代码 PR** 从最新 main 新建方法分支，或继续原方法分支。只提交代码、配置、测试和复现说明，关联成绩 PR。不要从成绩分支继续写方法。无写权限的成员可在 fork 推送分支，向团队仓库 main 发 PR，作者目录规则相同。

## 展示与分工

| 要讲清的问题 | 实验发现 | 阅读入口 |
| --- | --- | --- |
| 预算只够改写一半追问，选哪些？ | 逻辑回归 0.42885，高于随机 0.39953，低于该阶段全历史 BM25 0.43787 | [选择策略](src/common/selection.py) · [代码导读](docs/代码导读.md) |
| 课内方法怎样与预训练模型比较？ | 十五方案统一计分，DIVER 领先混合召回 0.48220 和 Qwen 重排 0.44264 | [课内实现](docs/十五方案课内实现.md) · [GPU 方法](docs/十五方案GPU代码说明.md) |
| 全文分块有什么代价？ | 向量数增加 6.50%，新增建索引约 22 分钟，热查询约 38 毫秒 | [分块](src/retrieval/round2_chunks.py) · [检索](src/retrieval/round2_search.py) |
| 继续改写还有用吗？ | N04 三个种子都保留原问。N05 与 N01 组合为 0.53782，仅多 0.00068，未单独检验显著性 | [训练代码](src/methods/round2_learning.py) · [44 个动作审阅](docs/十五方案实验结果.md#固定样本人工审阅44个动作已完成) |
| 分数是否可靠？ | 341 个方法与领域组合独立复算，逐查询三指标最大误差为 0 | [评测说明](docs/十五方案评测核心代码说明.md) · [完整对照表](docs/十五方案实验结果.md#第二轮五方案结果) |

选择性改写与后续实验的 BM25 分数按各自协议报告，跨阶段不直接作差。报告中的历史提交号用于标识原实验版本，本仓库从整理后的快照开始。

最新五方案见 [配置](configs/round2_five.json) 和 [执行说明](src/README.md)。完整复跑依赖先前的索引、数据和模型，仓库只提供源码、配置与汇总结果。

## 目录结构

```
├── README.md
├── configs/               固定参数与冻结配置（JSON，入库）
├── scripts/               14 个 shell 入口
├── src/                   Python 实现，按职能分类
│   ├── common/            数据边界、指纹、BM25、run 读写；同预算选择
│   ├── data/              服务器取数、取模型
│   ├── methods/           方法实现与改写生成（M01–M07 / M08–M15）
│   ├── retrieval/         检索、索引、RM3 校准、基线重算、重检索
│   ├── policy/            冻结前后策略拟合与计时
│   ├── evaluation/        独立审计、指标复核、报告、诊断
│   └── pipeline/          依赖图编排、任务账本、冻结、复现
├── tests/                 合成不变量测试
├── vendor/                上游快照（starter kit、ConvSearch-R1 推理入口）
└── docs/                  关键文档入库，过程文档仅本地
```

入口清单见 [src/README.md](src/README.md) 与 [scripts/README.md](scripts/README.md)。

## 入口

| 工作 | 入口 |
| --- | --- |
| 固定参数、试点路线、最终冻结 | `configs/selective.json`、`configs/pilot_decision.json`、`configs/frozen_selective.json` |
| 十五方案冻结配置 | `configs/method_sweep.json` |
| 实际计时协议 | `configs/timing.json` |
| 服务器环境和资源准备 | `scripts/bootstrap_server.sh`、`scripts/fetch_jdk.sh`、`src/data/track2.py`、`src/data/model_ranges.py` |
| 完整对话小批与两域试点 | `scripts/run_pilot_rewrites.sh` |
| 全域 train 与内部验证 | `scripts/run_expanded_train.sh` |
| 最终 dev、策略、案例、核验和计时 | `scripts/run_final.sh` |
| 模型生成、重新检索计分 | `src/methods/rewrite.py`、`src/retrieval/rescore.py` |
| 逻辑回归与同预算策略 | `src/common/selection.py`、`src/policy/final.py` |
| 全域实际计时 | `scripts/run_all_timing.sh`、`src/policy/benchmark.py`、`src/evaluation/timing.py` |
| 格式、完整分母与独立指标核验 | `src/evaluation/validate_runs.py`、`src/evaluation/metrics.py` |
| 真实案例与选择错误 | `src/evaluation/cases.py`、`src/evaluation/selection_errors.py` |
| 十五方案全流程编排 | `src/pipeline/orchestrate.py`（任务账本 `src/pipeline/ledger.py`） |
| 冻结与复现 | `src/pipeline/freeze.py`、`src/pipeline/reproduce.py` |
| 固定上游来源与许可 | `vendor/UPSTREAM.md` |
| 代码导读与讲解抓手 | [docs/代码导读.md](docs/代码导读.md) |

合成不变量测试在 `tests/`，核验对话隔离、精确预算、dev 标签不参与选择及 TREC 输出一致性。

想按数据流读代码、或准备答辩讲解分工，从[代码导读](docs/代码导读.md)开始。

## 在本地验证

安装 uv 后，从仓库根目录运行下面的合成测试，无需 GPU、语料或模型。

```bash
uv run --no-project --python 3.12 --with scikit-learn==1.5.1 --with numpy==1.26.4 --with scipy==1.13.1 --with pytrec-eval-terrier python -m unittest discover -s tests
```

## 复跑

检索使用项目 .venv。生成环境默认使用 .venv-generation/bin/python，可通过 GENERATION_PYTHON 指定已安装模型依赖的解释器。运行前用 nvidia-smi 核对可用 GPU，并检查脚本和配置中的卡号。

所有命令都在**仓库根目录**执行（round-1 代码使用 `configs/`、`vendor/` 的 cwd 相对路径）。在服务器已有记录环境下，使用新目录重跑：

```bash
REPRO_ROOT="runs/reproduce-$(date -u +%Y%m%dT%H%M%SZ)"
bash scripts/run_expanded_train.sh "$REPRO_ROOT/train"
bash scripts/run_final.sh "$REPRO_ROOT/final" "$REPRO_ROOT/train"
```

只重跑最终评测时，可把第二个脚本的训练路径设为原产物 `runs/expanded/train`。最终 dev 产物在 `runs/final/dev/`，每域实际计时在 `runs/final/timing_all_domains/`，汇总为其中的 `summary.json`。

十五方案全流程（依赖图与任务账本）在服务器执行：

```bash
.venv/bin/python src/pipeline/orchestrate.py --root runs/method-sweep-20261202
```

## 工作约定

- 数据、qrels、模型、索引、缓存、run 文件留在服务器，不入 Git。
- 本轮十五方案实验仅使用物理 RTX 4090 **2、3**，每个作业记录 `nvidia-smi` 并绑定 `CUDA_VISIBLE_DEVICES`。旧实验脚本的历史卡号不构成本轮授权。
- 五方案由前期 dev 观察提出，内部验证按完整对话划分。当前轮 answer、gold、答案推理不进入查询、提示或特征。
- 官方基线与本组实测分开标注；数字可追溯到源码提交、配置、TREC 文件和完整 qrels。支持或否定假设都保留真实结果。

## 文档

入库的 6 份关键文档：

- [项目资料](docs/项目资料.md)——任务定义、数据与评估、方法候选、论文与路线
- [代码导读](docs/代码导读.md)——按数据流读代码、答辩讲解分工
- [十五方案实验结果](docs/十五方案实验结果.md)——主表、区间、消融、成本、修复记录
- [十五方案课内实现](docs/十五方案课内实现.md)——M01–M07 可讲解核心
- [十五方案GPU代码说明](docs/十五方案GPU代码说明.md)——预训练模型迁移与复跑入口
- [十五方案评测核心代码说明](docs/十五方案评测核心代码说明.md)——数据与评测模块讲解


## 资料

任务说明、数据格式、课程背景与论文调研见[项目资料](docs/项目资料.md)。课程展示时间、正式报告与成员分工以团队和教师后续确认信息为准。

- [RETECO 官方任务](https://datascienceuibk.github.io/RETECO/)
- [官方数据](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)
- [官方 starter kit](https://github.com/DataScienceUIBK/RETECO)
- [ConvSearch-R1 论文](https://aclanthology.org/2025.emnlp-main.1349/)
