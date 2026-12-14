# 十五方案 GPU 模块与复跑入口

这些代码实现预训练模型迁移与本组提示改编，不表示论文训练流程完整复现。数值、运行耗时和是否超过基线由服务器实际产物确定。

## 进程边界

`src/methods/neural.py` 在服务器 `.venv-sweep` 运行。`src/retrieval/rewrite_search.py` 在 `.venv` 运行官方 BM25。两者只交换服务器上的 JSON、NumPy、CSR 和 TREC 文件，不要求 Python 3.10 导入 Pyserini。所有命令显式绑定本轮授权的物理卡 2 或 3。

`--split valid` 读取官方 train，并调用 `src/common/base.py` 的 `selected_queries` 按完整对话取内部验证。`--split dev` 必须通过 `require_frozen` 检查 `manifests/frozen.json` 的配置哈希。GPU 模块不读取 qrels。

## 可讲解的核心函数

| 机制 | 核心函数 | 输入 → 输出 | 公式与实现边界 |
| --- | --- | --- | --- |
| 长历史预算 | `query_ids` | 当前问题、此前历史 → token ID、截断统计 | 优先当前问题，剩余预算保留最近历史；当前问题自身过长仍需截断并记录。 |
| M08 QuReTeC | `quretec` | 历史词及当前问题 → 所选历史词与改写 | 5 类作者分类头；整个 token type 为 0；仅首 WordPiece 的 argmax=2 为 REL。稳定去重后追加到原问题。300 token 的裁剪为 RETECO 适配。 |
| M09–M11 生成 | `generation_input`、`generate`、`parsed_generation` | 白名单问题/历史、固定 prompt → 原始输出及解析结果 | 同一个 Qwen2.5-7B、贪心解码、统一预算。M09 最小独立问题；M10 最多三条去重表达；M11 关键词/完整问句两视图。没有监督对齐或强化学习，不能称 DVCQR 完整复现。 |
| M12 SPLADE | `encode_batch` | 文档或查询 → 词表稀疏向量 | `max_token(log(1+relu(MLM_logits))*attention_mask)`；不做 top-k 剪枝，不归一化；全库 CSR 点积。 |
| M13 DIVER | `encode_batch`、`search_encoded` | 指令化查询、无指令文档 → 全库前 100 | 最后有效 token、L2 归一化、点积。查询指令固定于模型卡；文档向量 FP16 落盘，每域一次恢复 FP32 驻留 GPU，以禁用 TF32 的 FP32 点积检索，再在 CPU 确定排序。每域首个 base query 与旧 CPU 分块 FP32 全库分数核验，保存最大误差与前百次序/集合是否相同。存储量化及不同归约次序的数值误差需披露。仅运行 retriever 组件。 |
| M10/M11/M14 融合 | `src/retrieval/rewrite_search.py` 的 `lexical`、`fuse` | 多路前 100 → 去重融合前 100 | `Σ1/(60+rank)`，rank 从 1 开始，缺失贡献 0。同分按 doc ID 确定排序。另存候选合集，不将合集召回误作最终 Recall@100。 |
| M15 Qwen3 重排 | `rerank` | M14 固定前 100、query/doc → 同集合重新排序 | 模型卡精确 prefix/body/suffix；最后位置 no/yes logits 的二类 softmax。单独限制 query 预算，为 document 留空间。记录每域首 query 全部 100 候选的单例/批量分数与完整排序一致性；不自由生成回答。线上重排采用 FP32、关闭 matmul/cuDNN TF32，并由 attention mask 显式构造 padding 无关的 position IDs。每个 query 将完整 prefix/body/suffix token ID 完全相同的候选输入去重推理，再回填相同分数；不同文档截断后相同输入应同分，不让跨 batch 浮点尾差制造假区分。数值参考仍独立执行全部 100 次单例 forward，不复用生产去重缓存。记录唯一输入数、重复数、等价组和 token SHA。 |

## 运行依赖

以下为入口模板，必须在服务器仓库、固定 Git 提交及已验收的模型文件下执行。先小批验收显存，再运行完整域。`--max-shards 1` 只用于诊断，不发布完整索引标记，不能当成全量实验。

```bash
CUDA_VISIBLE_DEVICES=2 .venv-sweep/bin/python src/methods/neural.py --stage encode-diver --batch-size 2 --max-shards 1 --domains biology
CUDA_VISIBLE_DEVICES=3 .venv-sweep/bin/python src/methods/neural.py --stage encode-splade --batch-size 2 --max-shards 1 --domains biology

# 全部 11 域完整文档编码；已完成分片按 SHA256 校验后复用。
CUDA_VISIBLE_DEVICES=2 .venv-sweep/bin/python src/methods/neural.py --stage encode-diver --batch-size 8
CUDA_VISIBLE_DEVICES=3 .venv-sweep/bin/python src/methods/neural.py --stage encode-splade --batch-size 8

# 已有 b1 后，验证集各方法的依赖顺序。
CUDA_VISIBLE_DEVICES=2 .venv-sweep/bin/python src/methods/neural.py --stage dense --split valid
CUDA_VISIBLE_DEVICES=3 .venv-sweep/bin/python src/methods/neural.py --stage sparse --split valid
CUDA_VISIBLE_DEVICES=3 .venv-sweep/bin/python src/methods/neural.py --stage quretec --split valid
CUDA_VISIBLE_DEVICES=2 .venv-sweep/bin/python src/methods/neural.py --stage generate --split valid --batch-size 1
.venv/bin/python src/retrieval/rewrite_search.py --stage lexical --split valid
CUDA_VISIBLE_DEVICES=2 .venv-sweep/bin/python src/methods/neural.py --stage dense --split valid --views
.venv/bin/python src/retrieval/rewrite_search.py --stage fuse --split valid
CUDA_VISIBLE_DEVICES=3 .venv-sweep/bin/python src/methods/neural.py --stage rerank --split valid --batch-size 2
```

GPU 每卡同一时刻只运行一个主要模型任务。上面命令表示依赖关系，不表示允许将所有命令同时塞进同一卡。全量内部验证、冻结及监督模型全 train 重拟合后，使用相同设置将 `valid` 改为 `dev`。若批量重排一致性检查失败，先定位数值/填充原因；改用单例必须在验证阶段确定并记录。

M11 正常路由为 `11_lexical_keywords + 11_dense_semantic`；交换消融为 `11_lexical_semantic + 11_dense_keywords`；统一问句消融为 `11_lexical_minimal + 11_dense_minimal`。两个消融均复用已生成的同一份缓存。

## 完整性、复用和计时

- 每个全库编码分片保存输入/模型/编码指纹、源码与配置 SHA、Git SHA、GPU 卡号、文档数、长度分布、峰值显存及编码时间。全库所有分片完成后才写 `complete.json`。
- 模型冷启动加载与固定无标注文本预热单独记录；DIVER 文档矩阵的 FP32 转换、GPU 传输和首 query 的 CPU 数值核验也单独记录，不计入每轮在线耗时。在线统计不把已有缓存命中冒充生成时间；融合耗时、各路检索耗时、生成耗时分开保存。
- 生成原始输出、实际 prompt、解析结果、失败回退、截断、有效改写条数、解码达到上限均保存在 `rewrites/<method>.json`。大面积解析失败直接使阶段失败，不发布完整生成标记。
- 最终 TREC 使用严格递减的名次编码分数，原模型实数分另存 `.scores.json`；这保证独立 TREC 评分器重建的次序与输出次序一致。
- M15 对每个 query 检查重排前后文档集合完全相等，因此其最终 Recall@100 必须等于 M14；差异表示实现或评测错误。

## M15 断点恢复与双卡分域

`rerank --skip-complete` 会在加载模型前验收已有完整域：TREC、原始分数、计时、checkpoint 和签名齐全，当前核心实现、模型、长度预算、输入及 M14 候选指纹一致，全部话题与候选集合一致，完整 100 候选数值验收通过，才跳过该域并保留原始计时。部分完成的域继续使用原 checkpoint；指纹不一致直接失败，不覆盖旧实验。若所有请求域都已验收完成，不初始化模型。

双卡并行必须由父调度器分配**互不重叠的域**，并在两组都成功后执行全域完整性验收。不要让两个进程同时写同一域。内部验证可由 GPU 2 跑前八域、GPU 3 跑最后三域；dev 可按有效话题数均衡分配前五域与后六域。两组使用相同冻结设置，GPU 编号及实际耗时各自记录。


<!-- ROUND2_FINAL -->
## 第二轮 GPU 实现

代码地图见 [src/README.md](../src/README.md#第二轮-n01n05)。N01 完整正文分块并证明首块等价；N02/N03 保留原 q/H；N04 使用 QLoRA SFT/DPO，reference 固定为 SFT；N05 用 DeBERTa 窗口均值评分。GPU 仅物理 2/3，训练环境独立，真实 checkpoint、三种子和计时见第二轮本地报告。
