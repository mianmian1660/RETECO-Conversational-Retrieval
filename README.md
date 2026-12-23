# RETECO 2a · Dev 排行榜

11 域等权 · 858 轮 · Top 100 · GitHub Actions 中央复算。

| 排名 | 成员 | 实验 | 方法 | nDCG@10 | Recall@100 | MRR@100 | 硬件 |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | mianmian1660 | bge-lighton-hard-negative-multiview-reranking | BGE 分块召回 + LightOn 难负例微调 + 多视角证据融合重排 | 0.716658 | 0.977378 | 0.732723 | 2x NVIDIA RTX 4090 24GB |
| 2 | hunterhahaha | hybrid-v5-setrank-fuse | Hybrid v5 SetRank + LightGBM 融合重排 (全库Qwen3.7混合召回+增量Rerank Top40) | 0.677768 | 0.903513 | 0.696518 | RTX 4060 Laptop 8GB + DashScope API |
| 3 | hunterhahaha | mlp-v3-q37-fuse | MLP v3 + LightGBM 融合重排 (Qwen3.7 Emb+Rerank Top40 + 跨轮记忆) | 0.626218 | 0.821712 | 0.656359 | CPU + Bailian API (Qwen3.7 Emb+Rerank) |
| 4 | mianmian1660 | lighton-pw4b-prior-rank-fusion | LightOn-PW-4B pointwise rerank + prior and original-rank fusion | 0.625140 | 0.942831 | 0.649516 | 2x RTX 4090 24GB |
| 5 | mianmian1660 | qwen3-5-9b-bestchunk-prior-rank-fusion | Qwen3.5-9B best-chunk rerank + prior and original-rank fusion | 0.620240 | 0.942831 | 0.637463 | 2x RTX 4090 24GB |
| 6 | jasonkim808 | r25-bge-0928-maxp-prior | BGE-Reasoner-Embed-0928 + 全文最高块分+长度领域先验 | 0.617220 | 0.961654 | 0.636834 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 7 | mianmian1660 | qwen3-5-4b-bestchunk-prior-rank-fusion | Qwen3.5-4B best-chunk rerank + prior and original-rank fusion | 0.616205 | 0.942831 | 0.635254 | 2x RTX 4090 24GB |
| 8 | mianmian1660 | gemma4-12b-bestchunk-prior-rank-fusion | Gemma-4-12B best-chunk rerank with prior and original-rank fusion | 0.615889 | 0.942831 | 0.637217 | 2x RTX 4090 24GB |
| 9 | jasonkim808 | r25-bge-0928-calibrated-prior | BGE-Reasoner-Embed-0928 + 全文最高块分+块数校准+长度领域先验 | 0.614887 | 0.960716 | 0.638592 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 10 | mianmian1660 | lighton-pw2b-author-prior-rank-fusion | LightOn-PW-2B author-template rerank + prior and original-rank fusion | 0.608345 | 0.942831 | 0.625801 | 2x RTX 4090 24GB |
| 11 | jasonkim808 | r25-diver-4-1020-maxp-prior | DIVER 4B-1020 + 全文最高块分+长度领域先验 | 0.596515 | 0.950395 | 0.614874 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 12 | jasonkim808 | r25-diver-4-1020-calibrated-prior | DIVER 4B-1020 + 全文最高块分+块数校准+长度领域先验 | 0.595481 | 0.950242 | 0.617207 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 13 | jasonkim808 | r25-bge-0928-maxp | BGE-Reasoner-Embed-0928 + 全文最高块分 | 0.583126 | 0.961654 | 0.594463 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 14 | jasonkim808 | r25-bge-0928-calibrated | BGE-Reasoner-Embed-0928 + 全文最高块分+块数校准 | 0.582051 | 0.960716 | 0.597719 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 15 | jasonkim808 | r25-diver-4-original-calibrated-prior | DIVER 4B original + 全文最高块分+块数校准+长度领域先验 | 0.578154 | 0.946308 | 0.598877 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 16 | jasonkim808 | r25-diver-4-original-maxp-prior | DIVER 4B original + 全文最高块分+长度领域先验 | 0.578138 | 0.942716 | 0.597126 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 17 | mianmian1660 | diver-chunkmaxp-prior-rank-fusion | DIVER full-text chunk MaxP + prior and original-rank fusion (no LLM) | 0.577188 | 0.942831 | 0.596650 | 2x RTX 4090 24GB |
| 18 | jasonkim808 | r25-bge-0928-first | BGE-Reasoner-Embed-0928 + 首块 | 0.560740 | 0.956070 | 0.568035 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 19 | jasonkim808 | r25-diver-4-1020-calibrated | DIVER 4B-1020 + 全文最高块分+块数校准 | 0.554248 | 0.950242 | 0.572768 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 20 | jasonkim808 | r25-diver-4-1020-maxp | DIVER 4B-1020 + 全文最高块分 | 0.550975 | 0.950395 | 0.569651 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 21 | jasonkim808 | maxp-chunkcount-005-v1 | DIVER MaxP + chunk-count calibration (alpha 0.005) | 0.543644 | 0.946308 | 0.559501 | A100-PCIE-40GB encoding + CPU replay |
| 21 | jasonkim808 | r25-diver-4-original-calibrated | DIVER 4B original + 全文最高块分+块数校准 | 0.543644 | 0.946308 | 0.559501 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 23 | hunterhahaha | mlp-v2-hardgate | 分路硬门控残差 MLP 重排 (词法MaxP+近邻+BGE-small) | 0.541122 | 0.821712 | 0.564330 | RTX 4060 Laptop + CPU |
| 24 | hunterhahaha | mlp-v2-dual | 分路残差 MLP 重排 (词法MaxP+近邻+BGE-small) | 0.538282 | 0.821712 | 0.562430 | RTX 4060 Laptop + CPU |
| 25 | mianmian1660 | n-n05-seed42-append-chunks | DeBERTa 改写选择 + 全文分块检索 | 0.537816 | 0.942508 | 0.547642 | RTX 4090 server |
| 26 | jasonkim808 | maxp-a100-v1 | DIVER full-document chunks MaxP | 0.537263 | 0.942716 | 0.553197 | A100-PCIE-40GB encoding + CPU replay |
| 26 | jasonkim808 | r25-diver-4-original-maxp | DIVER 4B original + 全文最高块分 | 0.537263 | 0.942716 | 0.553197 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 28 | mianmian1660 | n01-central-v1 | DIVER 全文分块检索（MaxP） | 0.537137 | 0.942831 | 0.553814 | 2x RTX 4090 |
| 29 | hunterhahaha | mlp-v2-concat | 拼接残差 MLP 重排 (词法MaxP+近邻+BGE-small) | 0.530061 | 0.821712 | 0.557289 | RTX 4060 Laptop + CPU |
| 30 | jasonkim808 | r25-diver-17-calibrated-prior | DIVER 1.7B + 全文最高块分+块数校准+长度领域先验 | 0.526812 | 0.919394 | 0.536236 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 31 | jasonkim808 | r25-diver-17-maxp-prior | DIVER 1.7B + 全文最高块分+长度领域先验 | 0.523158 | 0.920256 | 0.531371 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 32 | jasonkim808 | r25-diver-06-maxp-prior | DIVER 0.6B + 全文最高块分+长度领域先验 | 0.518054 | 0.913537 | 0.518072 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 33 | jasonkim808 | r25-diver-06-calibrated-prior | DIVER 0.6B + 全文最高块分+块数校准+长度领域先验 | 0.515118 | 0.914852 | 0.518068 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 34 | jasonkim808 | r25-diver-4-1020-first | DIVER 4B-1020 + 首块 | 0.509131 | 0.931384 | 0.529279 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 35 | mianmian1660 | n-pool-first | 固定选用首个候选改写 | 0.505001 | 0.929017 | 0.515665 | RTX 4090 server |
| 36 | mianmian1660 | n-n05-seed43-append | DeBERTa 选择候选改写（种子 43） | 0.500729 | 0.932241 | 0.509532 | RTX 4090 server |
| 37 | mianmian1660 | n-pool-rrf | 融合所有候选排名（RRF） | 0.500064 | 0.935886 | 0.513920 | RTX 4090 server |
| 38 | mianmian1660 | n-pool2-append | 固定追加第 2 个候选改写 · 探索 | 0.499050 | 0.929908 | 0.511730 | RTX 4090 server |
| 39 | mianmian1660 | n-n03-head-append | 用文档开头反馈改写（追加到原对话） | 0.496310 | 0.930525 | 0.512492 | RTX 4090 server |
| 40 | jasonkim808 | r25-diver-17-calibrated | DIVER 1.7B + 全文最高块分+块数校准 | 0.495490 | 0.919394 | 0.505148 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 41 | mianmian1660 | n-pool5-append | 固定追加第 5 个候选改写 · 探索 | 0.495395 | 0.926459 | 0.512981 | RTX 4090 server |
| 42 | mianmian1660 | n-pool6-append | 固定追加第 6 个候选改写 · 探索 | 0.494832 | 0.927603 | 0.513453 | RTX 4090 server |
| 43 | mianmian1660 | n-n02-no-anchors | 对话澄清（追加但不附原文锚点） | 0.494560 | 0.930624 | 0.510691 | RTX 4090 server |
| 44 | mianmian1660 | n03-central-v1 | 按初检证据改写并追加问题 | 0.493662 | 0.927476 | 0.506350 | 2x RTX 4090 |
| 45 | mianmian1660 | n-n03-head-no-anchors | 用文档开头反馈改写（追加但不附原文锚点） · 探索 | 0.493120 | 0.931292 | 0.510392 | RTX 4090 server |
| 46 | mianmian1660 | n02-central-v1 | 保留对话历史并追加澄清问题 | 0.492618 | 0.928718 | 0.506252 | 2x RTX 4090 |
| 47 | jasonkim808 | r25-diver-17-maxp | DIVER 1.7B + 全文最高块分 | 0.492245 | 0.920256 | 0.501771 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 48 | mianmian1660 | n-n04-zero-append | 零样本决定是否追加改写 | 0.491880 | 0.928937 | 0.503378 | RTX 4090 server |
| 49 | mianmian1660 | n-n03-no-feedback-append | 无反馈改写（追加到原对话） | 0.491789 | 0.929863 | 0.504826 | RTX 4090 server |
| 50 | mianmian1660 | n-n05-seed42-append | DeBERTa 选择候选改写（种子 42） | 0.491484 | 0.927801 | 0.503826 | RTX 4090 server |
| 51 | mianmian1660 | n-pool3-append | 固定追加第 3 个候选改写 · 探索 | 0.491312 | 0.926928 | 0.497587 | RTX 4090 server |
| 52 | mianmian1660 | baseline-central-v1 | DIVER 全历史向量检索 | 0.490761 | 0.926187 | 0.509553 | 2x RTX 4090 |
| 53 | mianmian1660 | n-n05-seed44-append | DeBERTa 选择候选改写（种子 44） | 0.490699 | 0.924433 | 0.508402 | RTX 4090 server |
| 54 | mianmian1660 | n-n03-no-feedback-no-anchors | 无反馈改写（追加但不附原文锚点） · 探索 | 0.490592 | 0.931778 | 0.507992 | RTX 4090 server |
| 55 | mianmian1660 | n-pool7-append | 固定追加第 7 个候选改写 · 探索 | 0.490474 | 0.926826 | 0.510344 | RTX 4090 server |
| 56 | mianmian1660 | n-n03-no-anchors | 检索反馈改写（追加但不附原文锚点） | 0.490155 | 0.929746 | 0.504432 | RTX 4090 server |
| 57 | jasonkim808 | r25-diver-4-original-first | DIVER 4B original + 首块 | 0.489704 | 0.925097 | 0.508683 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 58 | mianmian1660 | n-retpo-append | RetPO 改写追加到原对话 | 0.488037 | 0.926878 | 0.507090 | RTX 4090 server |
| 59 | mianmian1660 | n-pool4-append | 固定追加第 4 个候选改写 · 探索 | 0.487803 | 0.921707 | 0.498955 | RTX 4090 server |
| 60 | jasonkim808 | r25-diver-06-calibrated | DIVER 0.6B + 全文最高块分+块数校准 | 0.483668 | 0.914852 | 0.484730 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 61 | jasonkim808 | r25-diver-06-maxp | DIVER 0.6B + 全文最高块分 | 0.482462 | 0.913537 | 0.480704 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 62 | mianmian1660 | m-14-hybrid | BM25 与 DIVER 混合召回 | 0.482196 | 0.931541 | 0.502545 | RTX 4090 server |
| 63 | jasonkim808 | r25-diver-17-first | DIVER 1.7B + 首块 | 0.458551 | 0.891722 | 0.475044 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 64 | jasonkim808 | r25-diver-06-first | DIVER 0.6B + 首块 | 0.443426 | 0.883415 | 0.444414 | NVIDIA A100-PCIE-40GB BF16 single GPU |
| 65 | mianmian1660 | m-15-qwenrerank | Qwen 重排混合召回结果 | 0.442639 | 0.931541 | 0.440107 | RTX 4090 server |
| 66 | mianmian1660 | m-12-splade | SPLADE 稀疏向量检索 | 0.442338 | 0.874087 | 0.467899 | RTX 4090 server |
| 67 | mianmian1660 | m-03-mlp | 多层感知机重排（种子 42） | 0.441709 | 0.821712 | 0.460530 | RTX 4090 server |
| 68 | mianmian1660 | n-n02-bm25-append | 对话澄清 + BM25（追加到原对话） | 0.441295 | 0.826773 | 0.465644 | RTX 4090 server |
| 69 | mianmian1660 | m-b1 | BM25 检索完整对话 | 0.438753 | 0.821712 | 0.463640 | RTX 4090 server |
| 70 | mianmian1660 | s-history | BM25 检索完整对话（早期协议） | 0.437874 | 0.821712 | 0.461958 | RTX 4090 server |
| 71 | mianmian1660 | m-03-mlp-s44 | 多层感知机重排（种子 44） | 0.435655 | 0.821712 | 0.452848 | RTX 4090 server |
| 72 | mianmian1660 | n-n02-bm25-no-anchors | 对话澄清 + BM25（追加但不附原文锚点） | 0.434982 | 0.826115 | 0.458414 | RTX 4090 server |
| 73 | mianmian1660 | m-02-lr | 逻辑回归重排 | 0.433863 | 0.821712 | 0.449288 | RTX 4090 server |
| 74 | mianmian1660 | m-06-bigru-no-current-matched | 双向 GRU 选词时不看当前问题（匹配对照） | 0.433328 | 0.822611 | 0.449354 | RTX 4090 server |
| 75 | mianmian1660 | s-logistic | 逻辑回归选择一半追问改写 | 0.428848 | 0.811737 | 0.453796 | RTX 4090 server |
| 76 | mianmian1660 | m-06-bigru-s44 | 双向 GRU 选择历史词（种子 44） | 0.427854 | 0.821866 | 0.455017 | RTX 4090 server |
| 77 | mianmian1660 | n-n03-head-only | 用文档开头反馈改写（仅用改写） · 探索 | 0.426266 | 0.869633 | 0.438527 | RTX 4090 server |
| 78 | mianmian1660 | m-06-bigru | 双向 GRU 选择历史词（种子 42） | 0.426001 | 0.818147 | 0.445660 | RTX 4090 server |
| 79 | mianmian1660 | m-06-bigru-no-current | 双向 GRU 选词时不看当前问题 | 0.425714 | 0.823085 | 0.444088 | RTX 4090 server |
| 80 | mianmian1660 | n-n03-only | 检索反馈改写（仅用改写） | 0.425283 | 0.869178 | 0.435340 | RTX 4090 server |
| 81 | mianmian1660 | m-07-rm3 | RM3 伪相关反馈扩展 | 0.424913 | 0.807885 | 0.445779 | RTX 4090 server |
| 82 | mianmian1660 | m-06-bigru-s43 | 双向 GRU 选择历史词（种子 43） | 0.422368 | 0.820275 | 0.439206 | RTX 4090 server |
| 83 | mianmian1660 | s-confidence | 优先改写检索置信度低的追问 | 0.421737 | 0.795506 | 0.449756 | RTX 4090 server |
| 84 | mianmian1660 | m-03-mlp-s43 | 多层感知机重排（种子 43） | 0.418353 | 0.821712 | 0.428427 | RTX 4090 server |
| 85 | mianmian1660 | m-06-bigru-rule | 历史高频词扩展 + BM25 | 0.416530 | 0.820214 | 0.436724 | RTX 4090 server |
| 86 | mianmian1660 | s-ablation | 去掉对话特征的逻辑回归改写选择 | 0.415943 | 0.798840 | 0.441300 | RTX 4090 server |
| 87 | mianmian1660 | m-01-nb | 高斯朴素贝叶斯重排 | 0.406336 | 0.821712 | 0.434806 | RTX 4090 server |
| 88 | mianmian1660 | s-random-9 | 随机选择一半追问改写（种子 9） | 0.404810 | 0.796006 | 0.429568 | RTX 4090 server |
| 89 | mianmian1660 | m-11-dualview | 关键词词法检索 + 问句向量检索 | 0.403359 | 0.898684 | 0.416073 | RTX 4090 server |
| 90 | mianmian1660 | s-random-7 | 随机选择一半追问改写（种子 7） | 0.402754 | 0.792047 | 0.422254 | RTX 4090 server |
| 91 | mianmian1660 | s-random-1 | 随机选择一半追问改写（种子 1） | 0.401539 | 0.781797 | 0.424947 | RTX 4090 server |
| 92 | mianmian1660 | s-random-5 | 随机选择一半追问改写（种子 5） | 0.401159 | 0.782738 | 0.418091 | RTX 4090 server |
| 93 | mianmian1660 | s-random-2 | 随机选择一半追问改写（种子 2） | 0.400916 | 0.793516 | 0.420048 | RTX 4090 server |
| 94 | mianmian1660 | m-07-rm3-no-feedback | 关闭反馈的 RM3 对照 | 0.399883 | 0.810439 | 0.420457 | RTX 4090 server |
| 95 | mianmian1660 | s-random-0 | 随机选择一半追问改写（种子 0） | 0.398932 | 0.790212 | 0.417432 | RTX 4090 server |
| 96 | mianmian1660 | s-random-4 | 随机选择一半追问改写（种子 4） | 0.398309 | 0.783009 | 0.417146 | RTX 4090 server |
| 97 | mianmian1660 | n-n03-no-feedback-only | 无反馈改写（仅用改写） · 探索 | 0.398264 | 0.844750 | 0.404131 | RTX 4090 server |
| 98 | mianmian1660 | s-random-8 | 随机选择一半追问改写（种子 8） | 0.395887 | 0.785085 | 0.409015 | RTX 4090 server |
| 99 | mianmian1660 | s-random-6 | 随机选择一半追问改写（种子 6） | 0.395713 | 0.793578 | 0.412608 | RTX 4090 server |
| 100 | mianmian1660 | s-random-3 | 随机选择一半追问改写（种子 3） | 0.395301 | 0.797683 | 0.408218 | RTX 4090 server |
| 101 | mianmian1660 | n-n02-only | 对话澄清（仅用改写） | 0.395012 | 0.856423 | 0.403666 | RTX 4090 server |
| 102 | mianmian1660 | m-11-dense-minimal | 最小改写 + DIVER 向量检索 · 探索 | 0.387514 | 0.871649 | 0.397264 | RTX 4090 server |
| 103 | mianmian1660 | m-11-dense-keywords | 关键词 + DIVER 向量检索 · 探索 | 0.385546 | 0.868340 | 0.393204 | RTX 4090 server |
| 104 | mianmian1660 | m-11-dualview-swapped | 问句词法检索 + 关键词向量检索 | 0.383872 | 0.882500 | 0.401786 | RTX 4090 server |
| 105 | mianmian1660 | m-11-dense-semantic | 完整问句 + DIVER 向量检索 · 探索 | 0.380700 | 0.856204 | 0.395413 | RTX 4090 server |
| 106 | mianmian1660 | m-11-dualview-minimal | 最小改写后融合词法与向量检索 | 0.378198 | 0.876965 | 0.391445 | RTX 4090 server |
| 107 | mianmian1660 | m-b2 | ConvSearch-R1 改写 + BM25 | 0.362520 | 0.759457 | 0.375057 | RTX 4090 server |
| 108 | mianmian1660 | s-rewrite | 全部追问改写后检索（早期协议） | 0.362163 | 0.759457 | 0.374199 | RTX 4090 server |
| 109 | mianmian1660 | n-retpo-only | 仅用 RetPO 改写检索 · 探索 | 0.359597 | 0.816974 | 0.366935 | RTX 4090 server |
| 110 | mianmian1660 | m-10-multiquery | 多查询排名融合（RRF） | 0.340869 | 0.836975 | 0.357090 | RTX 4090 server |
| 111 | mianmian1660 | m-11-lexical-keywords | 关键词 + BM25 词法检索 · 探索 | 0.337459 | 0.794550 | 0.351035 | RTX 4090 server |
| 112 | mianmian1660 | n-n02-bm25-only | 对话澄清 + BM25（仅用改写） | 0.305775 | 0.725284 | 0.314216 | RTX 4090 server |
| 113 | mianmian1660 | m-09-minimal | Qwen 最小改写 + BM25 | 0.295009 | 0.721854 | 0.300858 | RTX 4090 server |
| 114 | mianmian1660 | m-11-lexical-semantic | 完整问句 + BM25 词法检索 · 探索 | 0.288386 | 0.713354 | 0.303059 | RTX 4090 server |
| 115 | mianmian1660 | m-08-quretec | QuReTeC 选择历史词 | 0.226685 | 0.621198 | 0.228054 | RTX 4090 server |
| 116 | mianmian1660 | m-b0 | BM25 仅检索当前问题 | 0.182692 | 0.556073 | 0.185270 | RTX 4090 server |
| 117 | mianmian1660 | s-current | BM25 仅检索当前问题（早期协议） | 0.182668 | 0.556073 | 0.185367 | RTX 4090 server |
| 118 | mianmian1660 | m-05-dan | 深度平均网络重排（种子 42） | 0.172268 | 0.821712 | 0.189183 | RTX 4090 server |
| 119 | mianmian1660 | m-05-dan-s44 | 深度平均网络重排（种子 44） | 0.167861 | 0.821712 | 0.186664 | RTX 4090 server |
| 120 | mianmian1660 | m-05-dan-s43 | 深度平均网络重排（种子 43） | 0.157908 | 0.821712 | 0.179936 | RTX 4090 server |
| 121 | mianmian1660 | m-05-dan-no-interaction | 深度平均网络去交互 | 0.109051 | 0.821712 | 0.125762 | RTX 4090 server |
| 122 | mianmian1660 | m-05-dan-no-interaction-matched | 深度平均网络去交互（匹配对照） | 0.092509 | 0.821712 | 0.120865 | RTX 4090 server |
| 123 | mianmian1660 | m-04-w2v | Word2Vec 词向量召回 | 0.082657 | 0.302073 | 0.090753 | RTX 4090 server |
