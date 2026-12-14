# 固定上游代码

- `starter_kit/`：https://github.com/DataScienceUIBK/RETECO ，commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539` 的 starter_kit 原文件。
- `convsearch/infer.py`：https://github.com/BeastyZ/ConvSearch-R1 ，commit `e7854c89a79c904f331b306d36edde6e9ed12484` 的 `src/infer/infer.py` 原文件。Apache 2.0 许可附于同目录。

项目从作者推理入口读取 INSTRUCTION 常量，保留作者原文件，实际生成使用服务器现有 Transformers 环境，避免作者入口重新覆盖物理卡号。检索使用官方 OfficialBM25 原实现。数据、模型和运行输出不放入此目录。
