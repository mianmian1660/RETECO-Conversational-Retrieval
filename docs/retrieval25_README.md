# DIVER与BGE纯检索：5模型×5打分的独立实验入口

## 范围与完成标准

只运行DIVER0.6B、1.7B、初版4B、4B-1020和BGE-Reasoner-Embed-0928五个检索权重。每个模型比较首块、全文MaxP、MaxP加0.005log2块数、MaxP加先验、校准MaxP加先验。禁止生成、查询扩展、逐篇或列表重排；BGE名称含qwen3是其检索权重的官方名称，不另下载Qwen基座或生成模型。

源码、模型不可变修订和协议位于`configs/retrieval25.json`。固定公开数据c21e10ba8aa60eaa201f60fc4604364469c5ec17；11域507141篇文档，fit393对话1685轮、valid103对话428轮、dev211对话858轮。全部25个valid条件独立复算成功后才写GLOBAL_FROZEN.json；任何一模型阻塞都不放行Dev。完整交付为50份跨域结果、550个条件域组合、3215000行TREC，各轮三指标独立复算误差不超过1e-10。

历史分数只作复查；本代码或合成测试通过不代表真实全量已完成。真实状态以运行目录的账本、模型VALID_COMPLETE/DEV_COMPLETE及最终COMPLETE.json为准，不用历史结果填充本轮空缺。

## 当前执行环境适配（必须披露）

交接文档写的是队员Mac、私有zgy仓库和两张4090。本执行使用用户原有Windows D盘独立目录、学校sl20250133账号下的新课程目录和Slurm分配的单张A100；不继承文档的物理卡号、不直推队员main、不访问其他项目。代码从共享仓库独立方法分支同步，服务器使用同一提交的校验归档。

学校login1已实测无法连接HuggingFace、镜像和PyPI，故沿用此前已授权的离线转运：D盘只准备固定资产的转运缓存，服务器校验LFS SHA256或Git blob后运行。既有完整数据与初版4B校验权重可只读复用；新模型不能跨模型借用向量。旧环境不修改，课程新环境可通过只读路径复用旧私有依赖，再安装新环境自己的固定评分库。全部路径和回执归本课程所有，不在默认家目录写大缓存。

团队zgy上的原始split清单不在学校环境，不能声称核对过其7b71...原文件SHA。按交接指定算法逐域重建：字符串对话ID排序、NumPy1.26.4 default_rng(42)打乱、ceil(20%)完整对话作valid；保存完整新清单和哈希，核对三组计数及无交叉。该原文件不可得边界保留在data.json。

为维持已有实测底座，实际固定Python3.11、Torch2.6.0、Transformers4.51.3、Tokenizers0.21.1、NumPy1.26.4、SciPy1.13.1、pytrec-eval-terrier0.5.11。与交接里的历史3.10/4.57.6/0.22.2不同；每份真实模型必须重新通过小批兼容性、首块和池化检查后才进全库，不能用合成测试冒充五份实际权重兼容。

## 模型与编码核验

固定修订和每个文件的公开大小、LFS SHA或Git blob见`docs/retrieval25_model_metadata.json`。初版4B固定ff7f8bc8d1827734dcf2bbfab99f065be618069a。其余仓库当前真实提交也已冻结，不能使用浮动main。

所有模型统一BF16推理、左填充、最后有效token池化、FP32归一化。正文每块512（含特殊token），重叠128，不加查询指令；当前问题和最近可见历史总计2048。保存正文未截断长度、切片父映射和每篇有效块数。FP16向量在打分前转FP32，关闭TF32；校准直接对原始整数块数做FP64 log2，不先截前100。

已用五个固定版本的真实分词器核过短文、长文和查询预算：0.6B与BGE的Rust后处理器追加EOS，而其继承的Python build_inputs_with_special_tokens接口不会追加。入口据真实单序列后处理模板添加特殊符号，并逐篇核首块等于原生truncation；其余三个模型不额外加EOS。不能因为同属Qwen而统一假设特殊符号数为0。该检查不等于真实权重GPU运行已通过。

BGE模型卡示例使用数学指令、FP16演示和乘100展示分数。本实验按共同协议改为网页检索指令、BF16前向/FP32归一化、未乘100的余弦分数；0.005校准也在这一共同尺度。真实smoke核官方式单条最后token池化和归一化逻辑，不将其说成和模型卡原FP16数学演示逐位相同。

- [DIVER作者代码与模型清单](https://github.com/AQ-MedAI/Diver)
- [DIVER论文v5（本轮只比较检索组件）](https://arxiv.org/html/2508.07995v5)
- [BGE官方名称对应](https://github.com/VectorSpaceLab/agentic-search/blob/main/BGE-Reasoner/README.md)
- [BGE检索器模型卡](https://huggingface.co/hanhainebula/reason-embed-qwen3-8b-0928)

## 从仓库根目录运行

先建立自己的隔离环境，按requirements-retrieval25.txt固定版本。Torch需与驱动兼容的CUDA wheel；学校采用已验证cu124。不要把Windows环境复制到Linux，不改旧环境。模型/数据必须带固定版本的asset_receipt.json，程序还会核对公开资产清单，不能伪造回执跳过权重检查。

以下变量都按真实机器替换；RUN必须是新的独立运行目录。CODE_SHA保存运行方法分支的真实Git提交，不填上游参考提交。入口不会自动切换当前目录、下载其他模型或发起GitHub上传。

```bash
COURSE=/absolute/path/to/private-course
RUN="$COURSE/runs/diver-bge-UTC-COMMIT"
CODE_SHA=$(git rev-parse HEAD)
PY="$COURSE/.venv/bin/python"
export HF_HOME="$COURSE/cache/huggingface" XDG_CACHE_HOME="$COURSE/cache"
export TMPDIR="$COURSE/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
"$PY" src/pipeline/retrieval25_release.py
"$PY" -m unittest discover -s tests -p 'test_retrieval*.py' -v
"$PY" -m unittest discover -s tests -p 'test_suite_integration.py' -v
"$PY" src/pipeline/retrieval25.py plan --data "$COURSE/data/track2_recor" \
  --assets "$COURSE" --run "$RUN" --code-commit "$CODE_SHA"
"$PY" src/pipeline/retrieval25.py preflight --data "$COURSE/data/track2_recor" \
  --assets "$COURSE" --run "$RUN" --model diver_4 --code-commit "$CODE_SHA"
```

联网服务器可明确调用资源下载入口，一次只取指定的已冻结检索器；学校使用已校验的离线转运资产：

```bash
"$PY" src/retrieval/retrieval25_assets.py --config configs/retrieval25.json --root "$COURSE" --model diver_06
```

学校GPU必须经sbatch。每个模型先单独提交model-smoke（30分钟上限，少量真实数据），核对Slurm结束状态及smoke/passed.json后才提交model-valid正式全库、拟合和valid；缺少对应代码/模型的短测回执时正式入口拒绝运行。每次提交先预演同一条命令，再显式加--confirm-submit。各自作业只申请一张A100，不覆盖已有输出或干预他人作业。

```bash
"$PY" src/pipeline/retrieval25_submit.py --course "$COURSE" --run "$RUN" \
  --code-commit "$CODE_SHA" --phase model-smoke --model diver_4
# 检查预演后执行同一条，加 --confirm-submit；保存实际作业号。
# 真实短测通过后才提交同模型 --phase model-valid。
```

其他四个模型使用diver_4_1020、diver_06、diver_17、bge_0928。资源准备完成后再提交，不在GPU作业里联网。可加--afterok和本项目的准确前置作业号。全部valid任务成功后，提交--phase all：已完成验证会验证回执后直接复用，不覆盖先前成本记录；统一封存后跑五模型Dev并汇总。失败重试前先看本项目日志、ledger和sacct，确认旧任务结束。

首个真实短测锁定GPU完整名称、显存容量、驱动及依赖版本，之后短测与正式作业必须相同，不能因同属A100就混合40GB/80GB或不同驱动来比较成本。必要时对调度入口加`--node 实际短测节点名`；不写死历史物理卡号，仍由Slurm分配一张卡。全体冻结保存这份硬件清单与五份实际环境清单的哈希，Dev核对后才能继续。

`--domains drones`可只运行一个域排错，但会标PARTIAL，不会写完整模型验证或放行Dev；后续仍需补齐全部11域。恢复仅复用签名、token指纹和内容SHA一致的分片，损坏或未封存的查询检查点会报错。不得自动删除别人的锁，或用新ID掩盖未知写入。代码/模型/协议变化用新运行目录，重新验证并冻结受影响产物。

## 标准库先验：可独立分发

`src/policy/retrieval_prior.py`不导入旧先验、深度学习、NumPy、网络、模型或缓存。检索侧导出UTF-8 JSONL候选、fit白名单与独立fit标签、模型特有正文token长度和旁置manifest。字段与边界由代码校验，示例在`examples/retrieval25_prior/`，均为合成数据，不能用于正式模型。

候选字段domain、topic、doc_id、rank、doc_tokens；应用时另有整数tie_key。manifest携带三组完整对话roster、模型指纹、长度定义、分组映射、候选哈希；fit额外给标签哈希，apply额外给冻结先验哈希。标签仅fit入口可接收，额外候选字段会被拒绝。每模型50550个首块fit候选估八格(P+1)/(U+1)；同一份先验用于MaxP和校准MaxP，后者使用其自己的校准后名次。

```bash
python -I -S src/policy/retrieval_prior.py fit \
  --candidates examples/retrieval25_prior/fit.jsonl \
  --labels examples/retrieval25_prior/labels.jsonl \
  --manifest examples/retrieval25_prior/fit-manifest.json --output /new/path/prior.json
# 真实应用manifest必须绑定上述实际先验的SHA；示例应用脚本以动态生成匹配manifest演示。
python -I -S -m unittest discover -s tests -p test_retrieval_prior.py -v
python -I -S examples/retrieval25_prior/run_demo.py --output /new/path/synthetic-demo
```

真实导出文件在RUN/models/<model>/exports/<split>/<source>/，source为first（fit）或maxp/calibrated（valid/dev）。fit必须先完成全部11域；apply只重排前30，31至100保持原序。tie_key由每模型、每域、每划分、每个前百来源的文档并集排序后按default_rng42打乱整数生成并导出。输入来源、先验、长度或模型指纹不匹配均报错。

```bash
python -I -S src/policy/retrieval_prior.py apply --prior /run/models/MODEL/prior.json \
  --candidates /run/models/MODEL/exports/valid/maxp/candidates.jsonl \
  --manifest /run/models/MODEL/exports/valid/maxp/manifest.json \
  --source maxp --output /new/path/applied-maxp
```

把source及两个导出路径改为calibrated即可复跑组合条件。无需上一轮权重、推理代码或旧先验文件。每轮Recall不变的两条约束会在主评测中逐轮验证，不用宏平均抵消差异。

## 结果、成本与解释

RESULTS.csv为25行表，分别列valid/dev三指标、同模型MaxP差值、11域和轮数、独立复算、索引大小/建库时间、预热查询中位数/p95/吞吐、峰值显存、先验拟合与应用时间。per_query.json保留每轮结果；paired_comparisons.json包含配对增量、域内完整对话2000次bootstrap区间和互补性差值。区间未多重比较校正，公开Dev是探索性比较。

编码、索引和查询三个原始排名在同模型内共享，CSV的共享成本不能跨五行相加。warm query时间为编码+全库精确评分+三个基础排名，排除加载、建库、序列化和另计先验应用；不把它当作首块独立部署时延。无实际独立部署计时就不做首块速度优势结论。先验拟合每模型一次，应用按两种来源和划分单独保存。完整人工语义错例、长正例和首轮/追问诊断需由真实输出再汇总，不用合成测试充当机制证据。

任何550组合缺失、独立复算失败或模型资源阻塞都必须列明，不称完成。当前入口不会向外部榜单或GitHub成绩系统上传；以后如需上榜另行授权。
