# DIVER MaxP + 分块数量校准（固定 α=0.005）

这是可独立运行的方法目录，不修改仓库原有算法、评分器、工作流或成绩记录。

文档最终分数为 `max(chunk cosine scores) + 0.005 * log2(chunk_count)`。全文按512 token分块、相邻重叠128 token，查询预算2048 token；块向量FP16保存、余弦评分FP32，最后校准FP64并固定同分顺序。First、MaxP和校准共享相同编码与索引。只使用允许的查询历史和官方语料，当前答案和标签不进入特征。

## 已得到的成绩与边界

| 本次同条件方法 | 宏 nDCG@10 | Recall@100 | MRR@100 |
|---|---:|---:|---:|
| MaxP | 0.5372633841 | 0.9427158756 | 0.5531967546 |
| 固定校准 | **0.5436435262** | **0.9463079083** | **0.5595010007** |

11域、507141篇文档、540126块、858轮Dev。α在428轮train内部验证上选择并冻结，验证nDCG从0.5913332057到0.5987830826。原先15配置中13种候选未超过MaxP；后续26配置只在内部验证选择，Dev报告5类冻结赢家，全部汇总见[provenance/results.json](provenance/results.json)。Dev先前已被观察，因此这是探索性公开Dev结果，尚未中央复算或隐藏集验证；不能当作无偏盲测或保证跨服务器分数完全相同。

原始A100全量计算2小时44分15秒；固定校准复用其完整真实分数，在CPU上独立复算，完整1286轮重放一致。此PR加了显式单卡运行检查，评分、分块和编码逻辑保持原样；此PR版本尚未在组员服务器从头GPU实跑。不要把新增入口的模拟资源检查测试说成4090实测。

## 组员服务器：从头复跑

先获取PR的方法分支（未合并也可运行），不切换或覆盖现有实验工作目录：

```bash
git clone --branch method/jason-maxp-chunkcount-calibrated --single-branch \
  https://github.com/mianmian1660/RETECO-Conversational-Retrieval.git reteco-jason-calibrated
cd reteco-jason-calibrated/src/methods/jason_maxp_calibrated
git rev-parse HEAD   # 保存本次真实运行代码版本
```

在自己的服务器选择**已经获得授权的一张GPU**。程序不设置物理卡号、不占用其他卡、不安装全局环境，也不停止其他任务。若服务器有调度器，须在其分配内运行下面的GPU命令；不要在登录节点运行推理。默认资源检查仍要求Slurm+A100，组员服务器使用显式参数`--execution-profile single-gpu`。两种模式都要求恰好一张可见且支持BF16的GPU。4090等卡仅做过资源判断分支的模拟测试，实际数值需要本次复跑核对。

使用新的私有工作目录（按服务器实际路径替换）和Python3.11。原A100峰值已分配tensor约7.70GiB，不等于总显存需求；完整4B权重约8GB，另外需要索引、分数、依赖和缓存磁盘，建议预留数十GB。CPU重放不加载4B权重。

```bash
WORK=/absolute/path/to/new-private-work
mkdir -p "$WORK"
export HF_HOME="$WORK/cache/huggingface"
export XDG_CACHE_HOME="$WORK/cache"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
python3.11 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
"$PY" -m pip install -r requirements.txt
"$PY" -m pip check
"$PY" scripts/check_release.py
"$PY" -m unittest discover -s tests -v
```

上述命令均从**本方法目录**执行，与团队提交工具的Python3.12环境分开。不要自动升级固定依赖，不改变模型dtype、查询预算、分块或α来追求某次Dev分数。

固定资源（下载命令本身不运行推理）：

```bash
"$PY" -m reteco_agg.assets --root "$WORK" --config configs/calibrated_frozen.json
DATA="$WORK/data/track2_recor"
MODEL="$WORK/models/diver"
```

数据固定`DataScience-UIBK/RETECO-SemEval2027@c21e10ba8aa60eaa201f60fc4604364469c5ec17`，模型固定`AQ-MedAI/Diver-Retriever-4B@ff7f8bc8d1827734dcf2bbfab99f065be618069a`。已有模型/数据也必须是这两个版本，且带本下载器生成的`asset_receipt.json`；缺回执不要伪造。可把DATA/MODEL指向已校验的资源，但不要改动共享资源。在线下载失败时从已有离线资源复制并核验，不要在计算作业里反复联网安装。

依次使用**三个不同输出目录**做CPU预检、真实小样本短测和正式全量。预检会核对所有资源SHA和完整分母。正式run内部也会先做真实短测再开始全量。所有GPU命令需在获配的单卡内执行；日志与结果全在WORK下：

```bash
"$PY" -m reteco_agg.pipeline preflight --cpu-only \
  --config configs/calibrated_frozen.json --data "$DATA" --model "$MODEL" --output "$WORK/preflight"

"$PY" -m reteco_agg.pipeline smoke --execution-profile single-gpu \
  --config configs/calibrated_frozen.json --data "$DATA" --model "$MODEL" \
  --output "$WORK/smoke" > "$WORK/smoke.log" 2>&1

# 先确认smoke/passed.json存在且日志无失败，再执行这一条。
"$PY" -m reteco_agg.pipeline run --execution-profile single-gpu \
  --config configs/calibrated_frozen.json --data "$DATA" --model "$MODEL" \
  --output "$WORK/full" > "$WORK/full.log" 2>&1
```

成功以`full/COMPLETE.json`的`status=complete`为准，结果在`full/dev/summary.json`；每个方法每域TREC在`full/dev/runs/<domain>/<method>.trec`。本次固定校准的ID为`chunkcount_calibrated_005`；焦点配置只跑First、MaxP和固定校准，不重搜α。不同GPU/批次环境可能造成细微排名变化，先比较新服务器上自己的MaxP对照，保留所有方法结果。

中断后先看`last_failure.json`、日志和现有进程；不要盲重启、删其他任务或在旧结果上覆盖。确需恢复时，先确认没有活动写入者，同一代码/配置/数据和环境才可复用原输出；不要擅自删除`RUNNING.lock`。更改环境或参数必须用全新输出目录。

## 已有本方法完整分数：CPU重放

```bash
"$PY" scripts/replay_calibrated.py --base-run /path/to/original/full \
  --feature-root /path/to/original/full/features --data "$DATA" --output "$WORK/replay"
```

必须是**此方法实现的完整特征及索引元数据**；不能把组员旧版索引或任意npz目录直接替代。脚本检查保存分数的SHA，拒绝已有输出目录，不做GPU推理。这次实验的原分数、索引和完整预测未入Git，可在学校本课程目录保留，不要上传原始TREC、语料或权重。

## 导出团队格式与之后评分

在完整run或CPU重放通过后导出（该命令会先验证858轮、每轮100个本域互异文档、连续排名和严格递减分数）：

```bash
"$PY" scripts/export_runs.py --run "$WORK/full" --data "$DATA" --output "$WORK/team-runs"
```

输出11个`<domain>.trec`、`config.json`和`export_manifest.json`，不会自动上传。CPU重放时把`--run`改为`$WORK/replay`。然后回到**团队仓库根目录**，按根README的独立成绩分支流程加密提交，`--runs`指向team-runs、`--config`指向其中config.json，`--commit`填本次实际运行HEAD。这个PR只交付方法代码，不修改成绩或提交原始预测。
