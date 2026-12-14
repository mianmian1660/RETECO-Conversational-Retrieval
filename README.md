# RETECO 2a · Dev 排行榜

11 域等权 · 858 轮 · Top 100 · GitHub Actions 中央复算。

| 排名 | 成员 | 实验 | 方法 | nDCG@10 | Recall@100 | MRR@100 | 硬件 |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | mianmian1660 | n-n05-seed42-append-chunks | N05 + N01 全文 MaxP | 0.537816 | 0.942508 | 0.547642 | RTX 4090 server |
| 2 | mianmian1660 | n01-central-v1 | DIVER + MaxP | 0.537137 | 0.942831 | 0.553814 | 2x RTX 4090 |
| 3 | mianmian1660 | n-pool-first | 候选池 固定首项 | 0.505001 | 0.929017 | 0.515665 | RTX 4090 server |
| 4 | mianmian1660 | n-n05-seed43-append | N05 seed43 追加 | 0.500729 | 0.932241 | 0.509532 | RTX 4090 server |
| 5 | mianmian1660 | n-pool-rrf | 候选池 RRF | 0.500064 | 0.935886 | 0.513920 | RTX 4090 server |
| 6 | mianmian1660 | n-pool2-append | 探索 候选位 2 追加 | 0.499050 | 0.929908 | 0.511730 | RTX 4090 server |
| 7 | mianmian1660 | n-n03-head-append | N03 首段 追加 | 0.496310 | 0.930525 | 0.512492 | RTX 4090 server |
| 8 | mianmian1660 | n-pool5-append | 探索 候选位 5 追加 | 0.495395 | 0.926459 | 0.512981 | RTX 4090 server |
| 9 | mianmian1660 | n-pool6-append | 探索 候选位 6 追加 | 0.494832 | 0.927603 | 0.513453 | RTX 4090 server |
| 10 | mianmian1660 | n-n02-no-anchors | N02 移除锚点 | 0.494560 | 0.930624 | 0.510691 | RTX 4090 server |
| 11 | mianmian1660 | n03-central-v1 | N03 本地反馈 | 0.493662 | 0.927476 | 0.506350 | 2x RTX 4090 |
| 12 | mianmian1660 | n-n03-head-no-anchors | 探索 N03 首段 移除锚点 | 0.493120 | 0.931292 | 0.510392 | RTX 4090 server |
| 13 | mianmian1660 | n02-central-v1 | N02 保留历史 | 0.492618 | 0.928718 | 0.506252 | 2x RTX 4090 |
| 14 | mianmian1660 | n-n04-zero-append | N04 零样本 追加 | 0.491880 | 0.928937 | 0.503378 | RTX 4090 server |
| 15 | mianmian1660 | n-n03-no-feedback-append | N03 无反馈 追加 | 0.491789 | 0.929863 | 0.504826 | RTX 4090 server |
| 16 | mianmian1660 | n-n05-seed42-append | N05 seed42 追加 | 0.491484 | 0.927801 | 0.503826 | RTX 4090 server |
| 17 | mianmian1660 | n-pool3-append | 探索 候选位 3 追加 | 0.491312 | 0.926928 | 0.497587 | RTX 4090 server |
| 18 | mianmian1660 | baseline-central-v1 | DIVER | 0.490761 | 0.926187 | 0.509553 | 2x RTX 4090 |
| 19 | mianmian1660 | n-n05-seed44-append | N05 seed44 追加 | 0.490699 | 0.924433 | 0.508402 | RTX 4090 server |
| 20 | mianmian1660 | n-n03-no-feedback-no-anchors | 探索 N03 无反馈 移除锚点 | 0.490592 | 0.931778 | 0.507992 | RTX 4090 server |
| 21 | mianmian1660 | n-pool7-append | 探索 候选位 7 追加 | 0.490474 | 0.926826 | 0.510344 | RTX 4090 server |
| 22 | mianmian1660 | n-n03-no-anchors | N03 移除锚点 | 0.490155 | 0.929746 | 0.504432 | RTX 4090 server |
| 23 | mianmian1660 | n-retpo-append | RetPO 追加 | 0.488037 | 0.926878 | 0.507090 | RTX 4090 server |
| 24 | mianmian1660 | n-pool4-append | 探索 候选位 4 追加 | 0.487803 | 0.921707 | 0.498955 | RTX 4090 server |
| 25 | mianmian1660 | m-14-hybrid | M14 BM25 + DIVER | 0.482196 | 0.931541 | 0.502545 | RTX 4090 server |
| 26 | mianmian1660 | m-15-qwenrerank | M15 Qwen 混合重排 | 0.442639 | 0.931541 | 0.440107 | RTX 4090 server |
| 27 | mianmian1660 | m-12-splade | M12 SPLADE | 0.442338 | 0.874087 | 0.467899 | RTX 4090 server |
| 28 | mianmian1660 | m-03-mlp | M03 MLP 重排 | 0.441709 | 0.821712 | 0.460530 | RTX 4090 server |
| 29 | mianmian1660 | n-n02-bm25-append | N02 BM25 追加 | 0.441295 | 0.826773 | 0.465644 | RTX 4090 server |
| 30 | mianmian1660 | m-b1 | B1 全历史 BM25 | 0.438753 | 0.821712 | 0.463640 | RTX 4090 server |
| 31 | mianmian1660 | s-history | 原协议 全历史 BM25 | 0.437874 | 0.821712 | 0.461958 | RTX 4090 server |
| 32 | mianmian1660 | m-03-mlp-s44 | M03 MLP s44 | 0.435655 | 0.821712 | 0.452848 | RTX 4090 server |
| 33 | mianmian1660 | n-n02-bm25-no-anchors | N02 BM25 移除锚点 | 0.434982 | 0.826115 | 0.458414 | RTX 4090 server |
| 34 | mianmian1660 | m-02-lr | M02 LR 重排 | 0.433863 | 0.821712 | 0.449288 | RTX 4090 server |
| 35 | mianmian1660 | m-06-bigru-no-current-matched | M06 BiGRU 无当前轮 匹配对照 | 0.433328 | 0.822611 | 0.449354 | RTX 4090 server |
| 36 | mianmian1660 | s-logistic | 选择性改写 LR | 0.428848 | 0.811737 | 0.453796 | RTX 4090 server |
| 37 | mianmian1660 | m-06-bigru-s44 | M06 BiGRU s44 | 0.427854 | 0.821866 | 0.455017 | RTX 4090 server |
| 38 | mianmian1660 | n-n03-head-only | 探索 N03 首段 仅改写 | 0.426266 | 0.869633 | 0.438527 | RTX 4090 server |
| 39 | mianmian1660 | m-06-bigru | M06 BiGRU 历史选词 | 0.426001 | 0.818147 | 0.445660 | RTX 4090 server |
| 40 | mianmian1660 | m-06-bigru-no-current | M06 BiGRU 无当前轮 | 0.425714 | 0.823085 | 0.444088 | RTX 4090 server |
| 41 | mianmian1660 | n-n03-only | N03 仅改写 | 0.425283 | 0.869178 | 0.435340 | RTX 4090 server |
| 42 | mianmian1660 | m-07-rm3 | M07 RM3 | 0.424913 | 0.807885 | 0.445779 | RTX 4090 server |
| 43 | mianmian1660 | m-06-bigru-s43 | M06 BiGRU s43 | 0.422368 | 0.820275 | 0.439206 | RTX 4090 server |
| 44 | mianmian1660 | s-confidence | 选择性改写 低置信度 | 0.421737 | 0.795506 | 0.449756 | RTX 4090 server |
| 45 | mianmian1660 | m-03-mlp-s43 | M03 MLP s43 | 0.418353 | 0.821712 | 0.428427 | RTX 4090 server |
| 46 | mianmian1660 | m-06-bigru-rule | M06 BiGRU rule | 0.416530 | 0.820214 | 0.436724 | RTX 4090 server |
| 47 | mianmian1660 | s-ablation | 选择性改写 LR 消融 | 0.415943 | 0.798840 | 0.441300 | RTX 4090 server |
| 48 | mianmian1660 | m-01-nb | M01 GaussianNB 重排 | 0.406336 | 0.821712 | 0.434806 | RTX 4090 server |
| 49 | mianmian1660 | s-random-9 | 选择性改写 随机种子 9 | 0.404810 | 0.796006 | 0.429568 | RTX 4090 server |
| 50 | mianmian1660 | m-11-dualview | M11 双视角融合 | 0.403359 | 0.898684 | 0.416073 | RTX 4090 server |
| 51 | mianmian1660 | s-random-7 | 选择性改写 随机种子 7 | 0.402754 | 0.792047 | 0.422254 | RTX 4090 server |
| 52 | mianmian1660 | s-random-1 | 选择性改写 随机种子 1 | 0.401539 | 0.781797 | 0.424947 | RTX 4090 server |
| 53 | mianmian1660 | s-random-5 | 选择性改写 随机种子 5 | 0.401159 | 0.782738 | 0.418091 | RTX 4090 server |
| 54 | mianmian1660 | s-random-2 | 选择性改写 随机种子 2 | 0.400916 | 0.793516 | 0.420048 | RTX 4090 server |
| 55 | mianmian1660 | m-07-rm3-no-feedback | M07 RM3 无反馈 | 0.399883 | 0.810439 | 0.420457 | RTX 4090 server |
| 56 | mianmian1660 | s-random-0 | 选择性改写 随机种子 0 | 0.398932 | 0.790212 | 0.417432 | RTX 4090 server |
| 57 | mianmian1660 | s-random-4 | 选择性改写 随机种子 4 | 0.398309 | 0.783009 | 0.417146 | RTX 4090 server |
| 58 | mianmian1660 | n-n03-no-feedback-only | 探索 N03 无反馈 仅改写 | 0.398264 | 0.844750 | 0.404131 | RTX 4090 server |
| 59 | mianmian1660 | s-random-8 | 选择性改写 随机种子 8 | 0.395887 | 0.785085 | 0.409015 | RTX 4090 server |
| 60 | mianmian1660 | s-random-6 | 选择性改写 随机种子 6 | 0.395713 | 0.793578 | 0.412608 | RTX 4090 server |
| 61 | mianmian1660 | s-random-3 | 选择性改写 随机种子 3 | 0.395301 | 0.797683 | 0.408218 | RTX 4090 server |
| 62 | mianmian1660 | n-n02-only | N02 仅改写 | 0.395012 | 0.856423 | 0.403666 | RTX 4090 server |
| 63 | mianmian1660 | m-11-dense-minimal | 探索 M11 稠密 最小改写 | 0.387514 | 0.871649 | 0.397264 | RTX 4090 server |
| 64 | mianmian1660 | m-11-dense-keywords | 探索 M11 稠密 关键词 | 0.385546 | 0.868340 | 0.393204 | RTX 4090 server |
| 65 | mianmian1660 | m-11-dualview-swapped | M11 双视角 互换 | 0.383872 | 0.882500 | 0.401786 | RTX 4090 server |
| 66 | mianmian1660 | m-11-dense-semantic | 探索 M11 稠密 语义 | 0.380700 | 0.856204 | 0.395413 | RTX 4090 server |
| 67 | mianmian1660 | m-11-dualview-minimal | M11 双视角 最小改写 | 0.378198 | 0.876965 | 0.391445 | RTX 4090 server |
| 68 | mianmian1660 | m-b2 | B2 ConvSearch-R1 + BM25 | 0.362520 | 0.759457 | 0.375057 | RTX 4090 server |
| 69 | mianmian1660 | s-rewrite | 原协议 全量改写 | 0.362163 | 0.759457 | 0.374199 | RTX 4090 server |
| 70 | mianmian1660 | n-retpo-only | 探索 RetPO 仅改写 | 0.359597 | 0.816974 | 0.366935 | RTX 4090 server |
| 71 | mianmian1660 | m-10-multiquery | M10 多查询 + RRF | 0.340869 | 0.836975 | 0.357090 | RTX 4090 server |
| 72 | mianmian1660 | m-11-lexical-keywords | 探索 M11 词法 关键词 | 0.337459 | 0.794550 | 0.351035 | RTX 4090 server |
| 73 | mianmian1660 | n-n02-bm25-only | N02 BM25 仅改写 | 0.305775 | 0.725284 | 0.314216 | RTX 4090 server |
| 74 | mianmian1660 | m-09-minimal | M09 最小改写 | 0.295009 | 0.721854 | 0.300858 | RTX 4090 server |
| 75 | mianmian1660 | m-11-lexical-semantic | 探索 M11 词法 语义 | 0.288386 | 0.713354 | 0.303059 | RTX 4090 server |
| 76 | mianmian1660 | m-08-quretec | M08 QuReTeC | 0.226685 | 0.621198 | 0.228054 | RTX 4090 server |
| 77 | mianmian1660 | m-b0 | B0 当前追问 BM25 | 0.182692 | 0.556073 | 0.185270 | RTX 4090 server |
| 78 | mianmian1660 | s-current | 原协议 当前追问 BM25 | 0.182668 | 0.556073 | 0.185367 | RTX 4090 server |
| 79 | mianmian1660 | m-05-dan | M05 DAN 重排 | 0.172268 | 0.821712 | 0.189183 | RTX 4090 server |
| 80 | mianmian1660 | m-05-dan-s44 | M05 DAN s44 | 0.167861 | 0.821712 | 0.186664 | RTX 4090 server |
| 81 | mianmian1660 | m-05-dan-s43 | M05 DAN s43 | 0.157908 | 0.821712 | 0.179936 | RTX 4090 server |
| 82 | mianmian1660 | m-05-dan-no-interaction | M05 DAN 无交互 | 0.109051 | 0.821712 | 0.125762 | RTX 4090 server |
| 83 | mianmian1660 | m-05-dan-no-interaction-matched | M05 DAN 无交互 匹配对照 | 0.092509 | 0.821712 | 0.120865 | RTX 4090 server |
| 84 | mianmian1660 | m-04-w2v | M04 Word2Vec | 0.082657 | 0.302073 | 0.090753 | RTX 4090 server |
