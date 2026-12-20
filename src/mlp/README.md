# `src/mlp/`：历史感知 MLP 重排模块与实验结果

本目录是面向 RETECO Track 2a（多轮对话检索）的独立 MLP 重排实现，完全解耦旧流水线的 Word2Vec、GPU 卡号锁与 18 方法冻结门，直接复用官方 BM25 与 `src/evaluation/audit.py` 独立评测。

## 1. 官方 `dev`（11 域、858 轮、同 `seed42` 协议）总对照表

| 方法 | nDCG@10 | Recall@100 | MRR@100 |
| --- | ---: | ---: | ---: |
| B0：当前追问 BM25 | 0.18269 | 0.55607 | 0.18527 |
| B2：ConvSearch-R1 + BM25 | 0.36252 | 0.75946 | 0.37506 |
| B1：全历史 BM25 | 0.43875 | 0.82171 | 0.46364 |
| 原 M01：GaussianNB 重排 | 0.40634 | 0.82171 | 0.43481 |
| 原 M02：LR 重排 | 0.43386 | 0.82171 | 0.44929 |
| 原 M03：MLP 重排（改前） | 0.44171 | 0.82171 | 0.46053 |
| 原 M12：SPLADE | 0.44234 | 0.87409 | 0.46790 |
| 原 M15：Qwen3-Reranker 重排 | 0.44264 | 0.93154 | 0.44011 |
| 原 M14：BM25 + DIVER 混合 | 0.48220 | 0.93154 | 0.50254 |
| 原 M13：DIVER (4B) | 0.49076 | 0.92619 | 0.50955 |
| 原 N01：DIVER (4B) + 全文分块 MaxP | 0.53714 | **0.94283** | 0.55381 |
| 新 v1：拼接残差 MLP (`03_mlp_concat_res`) | 0.48497 | 0.82171 | 0.52325 |
| 新 v1：分路残差 MLP (`03_mlp_dual_res`) | 0.49722 | 0.82171 | 0.53372 |
| 新 v1：门控分路 MLP (`03_mlp_gated_res`) | 0.49548 | 0.82171 | 0.53340 |
| 新 v2：拼接纯词法 MLP (`03_mlp_v2_concat_lex`) | 0.50740 | 0.82171 | 0.54086 |
| 新 v2：分路纯词法 MLP (`03_mlp_v2_lex`) | 0.50589 | 0.82171 | 0.53649 |
| 新 v2：门控纯词法 MLP (`03_mlp_v2_gated_lex`) | 0.50904 | 0.82171 | 0.54189 |
| 新 v2：硬门控纯词法 MLP (`03_mlp_v2_hardgate_lex`) | 0.50796 | 0.82171 | 0.54264 |
| 新 v2：拼接完整版 MLP (`03_mlp_v2_concat_full`) | 0.53006 | 0.82171 | 0.55729 |
| 新 v2：门控完整版 MLP (`03_mlp_v2_gated_full`) | 0.53562 | 0.82171 | 0.56047 |
| 新 v2：分路完整版 MLP (`03_mlp_v2_full`) | 0.53828 | 0.82171 | 0.56243 |
| 新 v2：硬门控完整版 MLP (`03_mlp_v2_hardgate_full`) | 0.54112 | 0.82171 | 0.56433 |
| 新 v2：5 折 Cosine+EMA 集成 (`03_mlp_v2_cv5_cos_ema_last`) | 0.54400 | 0.82171 | 0.57023 |
| **新 v3（纯本地开源）：跨轮记忆 + 门控修复 + 域平权 + LambdaRank (`03_mlp_v3_local`)** | **0.55394** | 0.82171 | **0.58160** |
| 新 v3（+百炼 Embedding）：`qwen3.7-text-embedding-flash` 14 维 (`03_mlp_v3_q37f`) | 0.56892 | 0.82171 | 0.60371 |
| 新 v3（+百炼 Rerank Top-40）：门控分路 MLP (`03_mlp_v3_q37_gated`) | 0.62154 | 0.82171 | 0.65079 |
| 新 v3（+百炼 Rerank Top-40）：宽残差 MLP (`03_mlp_v3_q37_flat`) | 0.62263 | 0.82171 | 0.64961 |
| 新 v3（+百炼 Rerank Top-40）：5 折 LightGBM LambdaRank (`03_mlp_v3_q37_lgbm`) | 0.62196 | 0.82171 | 0.64971 |
| **新 v3（+百炼全量 · 异构融合）：0.35 MLP + 0.65 LGBM (`03_mlp_v3_q37_fuse`)** | **0.62622** | 0.82171 | **0.65636** |
| 新 v4（全库混合召回 · 无 Rerank）：MLP+LGBM 融合 (`04_hybrid_fuse_emb`) | 0.59316 | **0.90351** | 0.62213 |
| 新 v4（全库混合召回 + 增量 Rerank Top-40）：3 模型融合 (`04_hybrid_fuse_v4`) | 0.65981 | **0.90351** | 0.67679 |
| 新 v5（+ `v4_rich` 校准与 LOO-PRF）：5 折 LightGBM (`04_hybrid_lgbm_v5`) | 0.66372 | **0.90351** | 0.68623 |
| **新 v5（+ `v4_rich`）：SetRank 列表自注意力单模型 (`04_hybrid_setrank_v5`)** | **0.67160** | **0.90351** | **0.68786** |
| **新 v5（终极异构融合）：双 SetRank + 双 LGBM (`04_hybrid_fuse_v5_ens`)** | **0.67777** | **0.90351** | **0.69652** |

> 评测协议：RETECO SemEval-2027 Track 2a（revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`），11 域等权宏平均，线性 gain nDCG@10；全部运行均通过 `audit.py` 与 `pytrec_eval` 独立复核。注：`dev` 为探索性公开开发集，未在隐藏盲测集上验证；`03_mlp_v3_q37*` 与 `04_hybrid_*` 使用了阿里云百炼商用 API（`qwen3.7-text-embedding-flash` / `qwen3.7-text-rerank`）抽取离线特征，与纯本地开源版 `03_mlp_v3_local` 严格区分口径；`04_hybrid_*` 采用全库多路混合召回 Top-100 候选池（与 B1 Top-100 区分前缀）。

### 三种子稳定性（`seed = 42 / 43 / 44`，官方 `dev` nDCG@10）

| 方法 | seed42 | seed43 | seed44 | 均值 ± 标准差 |
| --- | ---: | ---: | ---: | ---: |
| 原 M03：MLP 重排（改前） | 0.44171 | 0.41835 | 0.43566 | 0.43191 ± 0.00990 |
| v1 拼接残差 MLP (`03_mlp_concat_res`) | 0.48497 | 0.48179 | 0.47873 | 0.48183 ± 0.00255 |
| v1 分路残差 MLP (`03_mlp_dual_res`) | 0.49722 | 0.50341 | 0.49132 | 0.49732 ± 0.00493 |
| v1 门控分路 MLP (`03_mlp_gated_res`) | 0.49548 | 0.49309 | 0.49908 | 0.49588 ± 0.00246 |
| v2 拼接纯词法 MLP (`03_mlp_v2_concat_lex`) | 0.50740 | 0.50726 | 0.50347 | 0.50605 ± 0.00182 |
| v2 分路纯词法 MLP (`03_mlp_v2_lex`) | 0.50589 | 0.50387 | 0.51337 | 0.50771 ± 0.00409 |
| v2 门控纯词法 MLP (`03_mlp_v2_gated_lex`) | 0.50904 | 0.50292 | 0.51509 | 0.50902 ± 0.00497 |
| v2 硬门控纯词法 MLP (`03_mlp_v2_hardgate_lex`) | 0.50796 | 0.50669 | 0.51009 | 0.50825 ± 0.00140 |
| v2 拼接完整版 MLP (`03_mlp_v2_concat_full`) | 0.53006 | 0.52583 | 0.53256 | 0.52948 ± 0.00278 |
| v2 分路完整版 MLP (`03_mlp_v2_full`) | 0.53828 | 0.53469 | 0.53629 | 0.53642 ± 0.00147 |
| v2 门控完整版 MLP (`03_mlp_v2_gated_full`) | 0.53562 | 0.53870 | 0.53704 | 0.53712 ± 0.00126 |
| **v2 硬门控完整版 MLP (`03_mlp_v2_hardgate_full`)** | **0.54112** | **0.54122** | **0.54083** | **0.54106 ± 0.00017** |

## 2. 核心改进总结

- **v1（训练范式与基础结构升级）**：
  1. **Listwise Softmax 排序损失**（`losses.py`）：单查询 Top-100 候选联合优化，替代原 Pointwise BCE；
  2. **BM25 残差锚定**（`model.py`）：`final_score = anchor_scale * anchor + delta`，最后一层全零初始化，第 0 轮严格保序等于 B1；
  3. **Query-wise 归一化**（`dataset.py`）：单查询内部 100 篇候选做 Z-score 与 `score - max_score` 榜首分差，保护轮次级上下文特征不被中心化；
  4. **分路特征与历史门控**：将“当前问题–文档”与“对话历史–文档”特征解耦建模（`ResidualMLP` / `GatedDualMLP`）。
- **v2（输入特征与显式硬门控升级，共 44 维 + 2 维门控上下文）**：
  - **纯词法版（39 维，零预训练模型 · 纯 CPU）**：在 v1 28 维基础上新增 **#4 滑窗词法 MaxP**（150 词窗口、75 词步长，含同段落 `joint_maxp_cover`）与 **#5 Bigram / 跨路词距近邻**；
  - **完整版（44 维）**：再叠加 **#7 轻量 33M 语义相似度**（`BAAI/bge-small-en-v1.5` 分块 MaxP 余弦相似度，仅编码 BM25 Top-100 唯一候选文档）；
  - **#6 无历史显式硬门控**（`--hard-gate --gate-context`）：引入 `has_history` 掩码与 `b0_b1_top10_overlap` 上下文信号，第 1 轮（T1）强制 `gate == 0` 物理关闭历史支路与交互项，使 T1 单轮 nDCG@10 从 `0.3852` 跃升至 `0.4002`（`+0.0150`），并将完整版三种子均值推至 **`0.54106 ± 0.00017`**。
- **v4 / v5（全库混合召回 + 增量 Rerank + `v4_rich` + `SetRankMLP`）**：
  - **全库 Batch 向量索引与 5 路 RRF60 混合召回**（`batch_fullcorpus_emb.py` + `build_hybrid_pool.py`）：以 DashScope 离线 Batch 半价补齐全部 507,141 篇文档向量，融合 BM25（`b1`/`b0`/`b1_last1`）与全库向量（`full`/`curr`），将 `dev` Recall@100 从 `0.82171` 提升至 **`0.90351`**（`+8.18%`）；
  - **零泄露一阶段漏斗 + 增量 Rerank 复用**（`extract_bailian_rerank.py`）：复用旧库约 65% 已打分 `(topic, doc_id)`，仅对新进入 Top-40 的文档补跑双视角 Rerank；
  - **24 维 `v4_rich` 精排特征**（`build_v4_rich.py`）：Top-40 内独立归一化与 Softmax、1200 词文档截断比例校准、严格留一法 Rerank 语义中心（LOO-PRF）与严格因果跨轮 Top-1 证据文档相似度；
  - **列表级自注意力重排器 `SetRankMLP`**（`model.py`）：在 100 篇候选间做 Pre-Norm Multi-Head Self-Attention 直接横向比较，单模型 `dev` nDCG@10 达到 **`0.67160`**，与双 LightGBM 异构融合后达到 **`0.67777`**（MRR@100 **`0.69652`**，相对 B1 **`+0.23902`**）。

## 3. 目录文件说明

| 文件 | 作用 |
| --- | --- |
| `prepare.py` | 重建官方 BM25（或 starter BM25）候选池、基线 `.trec`（`b0` / `b1` / `b1_last1`）与 44 维 `.npz` 特征缓存 |
| `semantic.py` | 轻量语义双塔编码器（#7，支持长文档分块 MaxP 与 CUDA/CPU 自适应） |
| `dataset.py` | Query-wise / Global 归一化、特征分组掩码（`v1_dual` / `dual_lex` / `dual` / `concat` / `concat_sem` 等）与数据加载 |
| `losses.py` | Listwise Softmax Cross-Entropy、Pairwise RankNet、Pointwise BCE |
| `model.py` | `ResidualMLP`、`GatedDualMLP`（零初始化残差锚定）与 `SetRankMLP`（列表级候选间自注意力重排器） |
| `run.py` | 统一 CLI：`train`（`valid` 选 epoch）、`ablation`（一键消融）、`refit`（全 `train` 多种子重拟合）、`cv`（对话级 K 折 CV + Sidecar 特征与集成推理） |
| `build_v3_local.py` | 构建严格因果的多轮 Sidecar 特征：`v3_local`（18 维纯本地跨轮记忆 + Q/A 拆解 + 焦点词 + 秩百分位）与 `v3_q37_session`（10 维百炼跨轮记忆） |
| `batch_fullcorpus_emb.py` | DashScope 离线 Batch API 全库 507k 文档向量化与合并流水线（幂等状态机 + 并发下载 + 空间一致性校验） |
| `build_hybrid_pool.py` | 5 路 RRF60（BM25 + 全库 Qwen3.7 向量）混合 Top-100 候选池与 44 维基础 / 14 维向量 / 12 维全局检索特征构建器 |
| `build_v4_rich.py` | 构建 24 维 `v4_rich` Sidecar（Top-40 内独立归一化、文档截断校准、留一法 Rerank 语义 PRF、因果跨轮证据相似度） |
| `extract_bailian_emb.py` | 阿里云百炼 `qwen3.7-text-embedding-flash` 特征工厂（域内去重、`float16` 原始向量 + 14 维 Sidecar 特征、断点续传） |
| `extract_bailian_rerank.py` | 阿里云百炼 `qwen3.7-text-rerank` Top-40 双视角特征工厂（支持 `scores_blend` 漏斗、按 `(topic, doc_id)` 增量复用旧分、每 5 轮断点续传） |
| `lgbm_fuse.py` | 对话级 5 折 LightGBM LambdaRank 训练及严格基于 `train` OOF 寻权的异构融合工具 |
| `analyze.py` | 读取 `audit.py` 逐 query 指标文件，统计按对话深度（`T1..T5+`）分层得分 |

## 4. 复跑命令（在仓库根目录执行）

```bash
# 1) 运行本地合成单元测试（无需语料或 GPU）
.venv-mlp/bin/python -m unittest tests/test_mlp.py -v

# 2) 构建 11 域 44 维 v2 特征缓存（train + dev）
.venv-mlp/bin/python src/mlp/prepare.py \
  --root runs/mlp-v2 \
  --splits train dev \
  --backend official \
  --semantic-model BAAI/bge-small-en-v1.5

# 3) 在 train 内部 valid 集上跑全量特征消融
.venv-mlp/bin/python src/mlp/run.py ablation --root runs/mlp-v2 --epochs 30 --device cpu

# 4) 用 valid 冻结的 epoch 在全量 train 上重拟合（3 种子）并导出 dev
.venv-mlp/bin/python src/mlp/run.py refit \
  --root runs/mlp-v2 --name 03_mlp_v2_hardgate_full --arch gated --feature-set dual \
  --hard-gate --gate-context --epochs 27 --seeds 42 43 44 --device cpu

# 5) 复用仓库独立审计脚本评测 dev
.venv-mlp/bin/python src/evaluation/audit.py \
  --stage evaluate --root runs/mlp-v2 --split dev \
  --methods b0 b1 03_mlp_v2_concat_full 03_mlp_v2_full 03_mlp_v2_hardgate_full \
  --label mlp_v2_dev
```
