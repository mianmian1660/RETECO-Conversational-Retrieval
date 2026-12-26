# RETECO 2a · 多轮对话检索

[官方任务](https://datascienceuibk.github.io/RETECO/task.html) · [数据集](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027) · [团队排行榜](https://mianmian1660.github.io/RETECO-Conversational-Retrieval/) · [队员同步与提交](#team)

## 最终方案与结题协作

**最终方案选用联合证据重排（`joint_evidence`，消融编号 `A111`）。** 给定当前问题和上文，系统从对应领域检索英文文档，返回有序文档列表。我们先用历史帮助找全候选，再用难负例训练重排器，区分“话题相关”和“能支持本轮回答”的文档。

| 公开 Dev，11 域、858 轮 | nDCG@10 | Recall@100 | MRR@100 |
|---|---:|---:|---:|
| SetRank 与 LightGBM 直接融合 | 0.694134 | 0.977378 | 0.708548 |
| **联合证据重排** | **0.716658** | **0.977378** | **0.732723** |

每轮固定同一批 100 篇。按未舍入值计算，宏 nDCG@10 提高 **0.022523**，95% 配对区间 [0.013769, 0.031748]。另在 Train 五折折外对照中，相同训练预算下，难负例比随机负例提高 **0.018326**。公开 Dev 曾用于项目诊断，0.740535 是 Train 折外分数。

| 想做什么 | 从这里开始 |
|---|---|
| 理解和讲解最终模型 | [流程图、公式与源码](docs/代码导读.md#final-method) · [预选配置](configs/top100_ranking.json) |
| 写实验与分析 | [最终结果、课内及论文对照、消融](docs/十五方案实验结果.md#final-results) · [Dev 主表](final/tables/dev_main.csv) · [Train 对照表](final/tables/train_contrasts.csv) |
| 分工写报告、做 PPT | [协作任务与五问答辩提纲](docs/项目资料.md#final-team) · [参考文献起始库](final/references.bib) |
| 取图、改图、核对数据 | [10 张图的 PNG 和矢量 PDF](final/figures/) · [13 份汇总表](final/tables/) · [核对与重绘命令](docs/代码导读.md#final-check) |

[![公开 Dev 固定候选比较与 11 域变化](final/figures/fig_dev_comparison.png)](final/figures/fig_dev_comparison.pdf)

在仓库根目录运行 `python3 src/evaluation/final_materials.py` 即可离线核对汇总值。写报告和做图无需下载模型、原始对话或预测文件。写作分支的协作步骤见[分工说明](docs/项目资料.md#final-team)，下文第 4 节供新增检索实验使用。

## 1. 任务

我们参加 SemEval-2027 RETECO 的 Track 2a。给定当前问题、此前的对话和对应领域的英文语料库，系统为**当前这一轮**找出支持回答的文档，按相关性从高到低返回文档 ID。无需生成回答。

> **用户**　什么是光合作用？
>
> **助手**　植物通过光合作用将光能转化为化学能。
>
> **用户**　那它在晚上还能进行吗？

在这个中文示例中，系统需要从历史推断“它”指光合作用，再检索光照条件和光合作用关系的文档。每次追问都要独立排名，即使同一篇文档能支持多轮问答。

## 2. 数据

11 个领域共 **507,141 篇文档**。Train 和 Dev 共用各领域的完整语料库，按完整对话划分。下表按领域和轮次统计公开 qrels 中的不同正例文档，整段对话的篇数取各轮并集。

| 划分 | 对话 | 目标轮 | 每轮平均相关篇数 | 单轮范围 | 整段对话最多 |
|---|---:|---:|---:|---:|---:|
| Train | 496 | 2,113 | 2.03 | 1–12 | 20 |
| Dev | 211 | 858 | 1.94 | 1–12 | 19 |

Dev 中有 487 轮只标注了 1 篇相关文档，371 轮标注了多篇。单轮 12 篇是公开数据的观测最大值，官方未公布隐藏集的数量上限。

<details><summary>11 个领域、文档数量和文件用途</summary>

| 领域目录 | 文档数 | 领域目录 | 文档数 |
|---|---:|---|---:|
| biology | 57,359 | drones | 16,381 |
| earth_science | 121,249 | economics | 50,220 |
| hardware | 26,308 | law | 20,027 |
| medicalsciences | 23,297 | politics | 16,712 |
| psychology | 52,835 | robotics | 61,961 |
| sustainable_living | 60,792 | | |

默认目录为 `~/datasets/reteco/track2_recor/<domain>/`。[数据清单](configs/dev_manifest.json)固定了领域、版本和 Dev 文件指纹。

| 文件 | 用途 |
|---|---|
| `documents.jsonl` | 该领域的完整文档库 |
| `benchmark_train.json`、`benchmark_dev.json` | 对话、历史、当前问题及参考标注 |
| `qrels_train.txt`、`qrels_dev.txt` | 每轮的二元相关性标注，供训练或评测使用 |

</details>

> **数据边界**　只在 Train 内按完整对话划分训练和验证，固定方法、配置与种子后再评测 Dev。预测时禁止使用当前轮答案、答案推理、gold 标签或文档 ID 规律。原始数据、模型、索引、缓存和明文预测留在实验服务器。

## 3. 怎么评测

[官方规则](https://datascienceuibk.github.io/RETECO/evaluation.html)按轮计算 nDCG@10，先在域内对所有轮取平均，再对 11 个领域等权平均。团队用 GitHub Actions 和 pytrec_eval 统一复算。

| 团队指标 | 回答的问题 |
|---|---|
| **nDCG@10**（官方主指标） | 前十名中有多少相关文档，它们排得够靠前吗？ |
| Recall@100 | 前一百名找回了该轮多少比例的标注相关文档？ |
| MRR@100 | 第一篇相关文档排在第几名？取名次倒数，前百未命中记零。 |

例如，三篇相关文档排在第 1、80、90 名或第 1、2、3 名，召回率和首篇排名都相同，nDCG@10 会奖励后一种排序。若一轮有 12 篇相关文档，前十全部相关就能得到满分，仍可能漏掉两篇。

<a id="team"></a>

## 4. 队员同步与提交

**先同步 main → 在方法分支开发 → 服务器复现 → 单独提交预测 → 关联代码 PR。** 每次切换分支前检查工作树。正在跑任务的目录保持原样，可在独立克隆中处理提交。

### 第一步　首次配置

准备团队仓库写权限、Git、GitHub CLI、uv 和 Python 3.12。在可信设备上运行 `gh auth login` 并设置本人 Git 身份。共享服务器不要保存个人 GitHub 凭据。

```bash
git clone https://github.com/mianmian1660/RETECO-Conversational-Retrieval.git
```

克隆后在团队仓库根目录执行后续命令。用 `git remote get-url origin` 核对目标是上面的团队仓库。

### 第二步　同步并创建方法分支

先用 `git status` 检查并保存未提交工作。将示例中的方法名换成自己的名称。

```bash
git switch main
git pull --ff-only origin main
AUTHOR=$(gh api user --jq .login | tr '[:upper:]' '[:lower:]')
METHOD="method/$AUTHOR-bge"
git switch -c "$METHOD"
```

已有方法分支时，改用 `git switch "$METHOD"`，再用 `git merge main` 同步主线。Python 实现放在 `src/`，Shell 入口放在 `scripts/`，可公开配置放在 `configs/`。

### 第三步　同步到实验服务器

在开发机用 `git add -- 文件路径` 逐项暂存，核对 `git diff --cached` 后提交并推送。

```bash
git commit -m "Add BGE reranking method"
git push -u origin HEAD
git rev-parse HEAD
```

在服务器的团队仓库设置相同的 METHOD 分支名，例如 `METHOD=method/alice-bge`。下面的 `git switch` 在首次使用时会自动跟踪同名远端分支。

```bash
git fetch origin
git switch "$METHOD"
git pull --ff-only origin "$METHOD"
git rev-parse HEAD
nvidia-smi
```

核对两端提交号一致，使用 `CUDA_VISIBLE_DEVICES` 限制到获分配的 GPU。仅在实验服务器下载数据，已有相同版本可跳过。

### 第四步　运行并检查预测

```bash
python3 src/data/track2.py --split train
# 在 Train 内完成验证，固定方法、配置和种子后执行下一行
python3 src/data/track2.py --split dev --freeze configs/frozen_selective.json
```

下载用的冻结文件只用于核对领域。按方法说明运行实验，把实际配置和预测放在受 Git 忽略的 `runs/<实验名>/` 下，提交前逐项检查。

- [ ] 保存实际代码 SHA、硬件、种子和 `config.json`。
- [ ] 同一目录有 11 个 `<domain>.trec`，覆盖 858 轮。话题 ID 会跨域重复，保留分域文件。
- [ ] 每轮恰好 100 篇不同的域内文档，名次从 1 到 100，分数有限且严格递减，可用 `101 - rank`。
- [ ] 每行六列 `<对话ID>_turn_<轮次ID> Q0 <文档ID> <名次> <分数> <方法名>`。

### 第五步　一个实验提交一个成绩 PR

以下命令适用于可以安全登录 GitHub 且保存着预测的设备。分机操作见下方折叠说明。在干净的方法分支记录实际运行版本，再从最新 main 建成绩分支。实验名用小写字母、数字和短横线，不能重复。按实际情况替换示例参数。

```bash
CODE_SHA=$(git rev-parse HEAD)
AUTHOR=$(gh api user --jq .login | tr '[:upper:]' '[:lower:]')
EXP=bge-v1
git fetch origin main
git switch --no-track -c "score/$AUTHOR-$EXP" origin/main
bash scripts/submit.sh "$EXP" --runs "runs/$EXP" --config "runs/$EXP/config.json" \
  --commit "$CODE_SHA" --method "BGE reranker" --hardware "RTX 3090" --seed 42
```

脚本加密上传预测并开 PR。仅提交 `submissions/<作者>/<实验名>.json`。方法说明、硬件和版本信息将公开，勿填个人路径、主机名或凭据。

<details><summary>分机提交或中途失败怎么办？</summary>

在服务器的方法分支设置 EXP、AUTHOR 和 CODE_SHA，核对实际硬件与参数。下面的命令只生成密文和清单，无需在服务器登录 GitHub。

```bash
uv run --no-project --python 3.12 --with pynacl==1.6.2 python src/evaluation/submit_dev.py \
  --author "$AUTHOR" --experiment "$EXP" --runs "runs/$EXP" --config "runs/$EXP/config.json" \
  --commit "$CODE_SHA" --method "BGE reranker" --hardware "RTX 3090" --seed 42
```

在可信设备按第 5 步设置同名变量并创建成绩分支，跳过 submit.sh。只转移生成的密文和清单，保持相对路径。只执行尚未成功的步骤，已上传的密文不要覆盖。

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

### 第六步　关联代码 PR 并核对复算

从方法分支向 main 单独开代码 PR，附配置、复现命令和成绩 PR 链接。成绩 PR 只含一份清单，保留历史记录。下一次开发从第二步开始。

维护者先检查 Dev tests，再到 [Central Dev](https://github.com/mianmian1660/RETECO-Conversational-Retrieval/actions/workflows/central.yml) 核对 PR 编号、最新提交号和复算结果。复算成功后手动合并。等待 main 的 score、publish、pages 成功后查看[团队排行榜](https://mianmian1660.github.io/RETECO-Conversational-Retrieval/)。

## 5. 目录与资料

| 入口 | 内容 |
|---|---|
| [src](src/) · [scripts](scripts/) · [configs](configs/) | 方法实现、运行入口、实验配置 |
| [项目资料](docs/项目资料.md) · [代码导读](docs/代码导读.md) | 任务背景、代码结构和分工 |
| [课内方法](docs/十五方案课内实现.md) · [GPU 方法](docs/十五方案GPU代码说明.md) · [评测实现](docs/十五方案评测核心代码说明.md) | 方法细节与复现 |
| [官方 Starter Kit](https://github.com/DataScienceUIBK/RETECO) · [上游版本](vendor/UPSTREAM.md) | 官方基线与依赖来源 |
