# RETECO 2a · 多轮对话检索

用户追问时，应该先改写问题，还是让检索器看见更多文档内容？在 11 个领域、507,141 篇文档、858 轮开发集追问上，**收益最大的是把长文档分块，按得分最高的块给文档排序（MaxP）**。

| 同一评测协议 | 宏 nDCG@10 | Recall@100 | MRR@100 |
| --- | ---: | ---: | ---: |
| 全历史 BM25 | 0.43875 | 0.82171 | 0.46364 |
| DIVER | 0.49076 | 0.92619 | 0.50955 |
| DIVER + 全文分块（N01） | **0.53714** | **0.94283** | **0.55381** |

N01 相对 DIVER 提高 **0.04638**，对话级 bootstrap 95% 区间为 [0.02650, 0.06751]。至少有一个长相关文档的 336 轮从 0.37627 提高到 0.50064，相关文档全短的 522 轮从 0.55834 降至 0.55243。两组领域构成不同，无法单独归因于长度。方案来自开发集诊断，尚未在隐藏测试集上验证。

<a id="submit-dev"></a>
## 团队 Dev 排行榜

**[打开网页版排行榜](https://mianmian1660.github.io/RETECO-Conversational-Retrieval/)** · [Markdown 榜](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/tree/leaderboard) · [中央评分日志](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/actions/workflows/central.yml) · [官方数据](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)

在自己的服务器运行模型，向团队仓库提交加密预测。GitHub Actions 统一计算成绩。维护者手动合并后，网页与 Markdown 榜自动更新。首页显示榜首方法、提交人和领先分差。点击总分图中的方法可与榜首逐域对比。网页默认按 nDCG@10 排名。点击顶部指标或表头切换到 [Recall@100 榜](https://mianmian1660.github.io/RETECO-Conversational-Retrieval/?metric=recall) 或 [MRR@100 榜](https://mianmian1660.github.io/RETECO-Conversational-Retrieval/?metric=mrr)，冠军、名次、个人最佳、总分图和 CSV 会一起更新。重复点击当前列名可反向查看，名次不变。逐域对比还可以单独切换指标。首次发布前线上链接可能暂时不可用。

| 步骤 | 成员操作 | 产生的文件 |
| --- | --- | --- |
| 开发 | 在方法分支训练、推理并保存代码提交号 | 服务器上的 11 个 TREC 文件 |
| 提交 | 从最新 main 开成绩分支，运行提交脚本 | Release 上的密文和 PR 中的一份清单 |
| 预览 | 查看 Actions → Central Dev → Summary | 11 域宏平均，dev-results 中含网页与分域成绩 |
| 上榜 | 维护者核对结果并手动合并 | main 触发复算，自动发布到 Pages 与 leaderboard 分支 |

### 1. 先准备数据和环境

需要团队仓库写权限、Git、Python 3.12、uv、GitHub CLI（gh）。第一次先克隆团队仓库，设置本人的 Git 提交身份。从仓库根目录运行下列命令，下载只在实验服务器进行。个人不需要 workflow 权限。请勿在不受信任或共享账号的机器保存 GitHub 凭据。

```bash
git switch main
git pull --ff-only origin main
python3 src/data/track2.py --split train
```

先在 train 内按完整对话划分训练与验证，固定方法、配置和种子后再准备 dev。下载参数中的冻结文件用于核对领域列表，实验配置另存。已有对应版本的数据可跳过下载。

```bash
python3 src/data/track2.py --split dev --freeze configs/frozen_selective.json
```

默认数据目录为 `~/datasets/reteco/track2_recor`。各服务器独立设置 GPU 和环境，使用前核对 nvidia-smi 与授权卡号。预测只用当前问题、允许的历史和官方语料，禁止使用当前答案、标签和文档 ID 规律。公开 dev 用于探索性比较，中央复算不能阻止针对公开标签调参。

### 2. 运行自己的算法

方法代码在独立分支提交，记录真实运行版本。下例使用实验名 `bge-v1`，把配置复制到忽略的 `runs/bge-v1/config.json`，预测放在同目录，每域一个 `<domain>.trec`，例如 `biology.trec`、`drones.trec`。域名及数据版本见[清单](configs/dev_manifest.json)。

```text
ex_3025_turn_1 Q0 doc_123 1 100 bge
ex_3025_turn_1 Q0 doc_456 2 99 bge
```

以上只示意前两行。六列依次为查询 ID、Q0、文档 ID、名次、分数、方法标识。每轮恰好 100 个不同的本域文档，名次连续，分数有限且严格递减。先确定同分顺序再用 `101-rank` 编码，参见 [write_run](src/common/base.py)。保留原始文件供复核。

### 3. 提交预测，一次一个实验

使用本人账号在可信环境完成 `gh auth login`，确认 `gh auth status` 和 Git 推送都正常。若实验服务器不适合登录，可在那里运行 `submit_dev.py` 而不加 `--upload`，只把密文和清单送到可信设备，按下方手动步骤提交。

下面假设当前 HEAD 是实际实验版本，工作树干净，origin 是团队仓库。切换分支前确保预测与配置位于忽略的 runs 目录。实验名使用小写字母、数字、短横线，不能复用已有编号。

```bash
CODE_SHA=$(git rev-parse HEAD)
AUTHOR=$(gh api user --jq .login | tr '[:upper:]' '[:lower:]')
EXP=bge-v1
git fetch origin main
git switch --no-track -c "score/$AUTHOR-$EXP" origin/main
bash scripts/submit.sh "$EXP" --runs "runs/$EXP" --config "runs/$EXP/config.json" \
  --commit "$CODE_SHA" --method "BGE reranker" --hardware "RTX 3090" --seed 42
```

脚本会加密、上传、提交一份清单、推送成绩分支并创建 PR。不要手填分数。请在 `--method` 中写明模型和做法，例如 `BGE reranker` 可以写成 `BGE 重排 BM25 候选文档`，把内部编号留给实验名。历史实验的[展示名](configs/dev_method_names.json)按成员及实验编号匹配，不改变原成绩。实验名、账号、硬件、种子、方法、代码版本、配置和密文摘要会公开，请勿填写个人路径、主机名、密码或令牌。

<details><summary>分机提交或中途失败怎么办？</summary>

在实验服务器使用同一版本的团队代码，按实际情况替换变量与参数。

```bash
uv run --no-project --python 3.12 --with pynacl==1.6.2 python src/evaluation/submit_dev.py \
  --author "$AUTHOR" --experiment "$EXP" --runs "runs/$EXP" --config "runs/$EXP/config.json" \
  --commit "$CODE_SHA" --method "BGE reranker" --hardware "RTX 3090" --seed 42
```

在可信设备的成绩分支放入输出的两个文件，保持相对路径。只执行尚未成功的步骤，已上传的密文不要覆盖。

```bash
FILE="submissions/$AUTHOR/$EXP.json"
SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["bundle_sha256"])' "$FILE")
gh release upload dev-inbox-v2 "runs/inbox/$SHA.sealed"
git add -- "$FILE"
git diff --cached
git commit -m "Dev predictions $AUTHOR/$EXP"
git push -u origin HEAD
gh pr create --base main --title "Dev $AUTHOR/$EXP" --body "请核对中央复算结果"
```

如果预测有误，先移走本 PR 中尚未合并的清单，修复后重新打包上传，用新清单替换原文件并推送到同一分支。不要修改旧的已合并记录。代码 PR 从方法分支单独提交，附复现命令、配置和成绩 PR 链接。

</details>

### 4. 查看成绩与审核

- 成绩分支名必须以 `score/` 开头。Dev tests 成功后由 main 上的工作流触发评分。打开 [Actions](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/actions) 中对应的 **Central Dev** 运行，在 Summary 核对 PR 编号与最新提交号。普通 Dev tests 通过只代表基础测试成功。未出现中央复算、复算失败或提交混入代码时，请勿合并。
- 评分读取固定版本语料内的 qrels，以 pytrec_eval 计算各轮分数，先取域内均值，再等权平均 11 域。按未舍入的 nDCG@10 降序排名，同分并列。Recall@100、MRR@100 为辅助指标。硬件、种子和配置由成员声明。
- 维护者检查提交人与清单目录、实验说明、代码版本和结果后手动合并。等待 main 的 score、publish、pages 成功再刷新排行榜。原 [v1 自报记录](leaderboard/submissions/) 单独保留。历史 N01 等实验在新榜使用原始排名重新计算。
- 评分在团队仓库标准 Linux Runner 上执行。密文通过公开的 dev-inbox-v2 预发布暂存，私钥只放在受保护的 dev-scoring 环境中。请勿直接上传原始 TREC。只允许可信维护者修改评分逻辑、工作流和环境策略。普通代码 PR 无需读取私钥。
- 评分器只从成绩 PR 读取一份 JSON，不执行其分支代码。原始预测最多 32 MiB，压缩加密后最多 8 MiB。合并后由 leaderboard 分支保存带 HMAC 的 verified.json。旧记录和签名核验一致时复用该次中央结果。密文暂不自动删除，避免影响失败重试和重建。请在服务器保留原预测，密钥丢失时需重新提交。
- 新仓库部署需重新配对公钥与私钥、创建 dev-inbox-v2 预发布、将 Pages 来源设为 GitHub Actions，并限制 dev-scoring 和 github-pages 环境仅允许 main。不要复制现有私钥。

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
├── scripts/               15 个 shell 入口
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
uv run --no-project --python 3.12 --with scikit-learn==1.5.1 --with numpy==1.26.4 --with scipy==1.13.1 --with pytrec-eval-terrier==0.5.11 --with pynacl==1.6.2 python -m unittest discover -s tests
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
