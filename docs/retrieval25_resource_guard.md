# 已分配GPU的运行前资源检查

真实短测41421在加载4B-1020权重时遇到OOM：报错卡上已有约35GB显存占用。本轮三个全量作业的Slurm资源记录分别为dg103上的IDX0/1/2，它们继续运行。没有结束或改动占用进程，也没有改CUDA_VISIBLE_DEVICES去使用未获分配的卡。

补充入口仅做运行前资源检查与作业提交，不改变检索、编码、先验、评分或超参数。方法源码继续固定在`b117cb55c79e85cafaa74d07f526a485d8e16c79`，学校已有`source-v3`及运行目录保持不动。资源检查代码使用独立操作版本和文件哈希；**不要把新增Python复制进正在运行的source-v3**，否则原入口会因源码指纹变化拒绝继续。

分配新卡后，先通过NVML确认只暴露一张获分配的卡，且该卡没有计算进程；有占用便在加载模型前以75退出，保留resource_checks/job-作业号.json。检查只读取GPU占用计数，不读取其他人的进程命令、文件或作业详情。无占用后才初始化自己的CUDA上下文，核对已冻结的GPU名称、容量、驱动和可用显存。0.6B、1.7B、4B、BGE的最低空闲预算分别为4、8、12、24GiB。预算只是保守的运行前阈值，实际峰值仍由本轮输出记录。检查是某一时刻的资源状态，不声称替代集群独占机制。

Python放在src/pipeline，shell放scripts。安装到本课程独立`resource-guard-v1`，保持原方法目录不变。两个提交号都写入提交回执：code-commit为原方法实际提交，guard-commit为资源检查代码的实际提交。每次先预演，再加--confirm-submit；失败先查准确作业号与日志，不重复占卡。所有资源仍由Slurm分配，不管理、结束或调整其他作业。

```bash
cd /data-ai/sl20250133/coursework-NLP-20261216/source-v3
COURSE=/data-ai/sl20250133/coursework-NLP-20261216
PY="$COURSE/.venv/bin/python"
METHOD_SHA=b117cb55c79e85cafaa74d07f526a485d8e16c79
GUARD_SHA=实际资源检查代码提交
"$PY" "$COURSE/resource-guard-v1/src/pipeline/retrieval25_guard_submit.py" \
  --course "$COURSE" --method-root "$COURSE/source-v3" \
  --run "$COURSE/runs/full25-b117cb55c7" --code-commit "$METHOD_SHA" \
  --guard-commit "$GUARD_SHA" --node dg104 --phase model-smoke --model diver_4_1020
# 核对预演后再加--confirm-submit。实际卡规格不符或有占用会拒绝加载模型。
```

短测实际通过后同模型提交model-valid。所有五模型valid通过后，all阶段省略--model，用BGE的24GiB作资源预算，原方法仍按冻结协议运行全部五模型Dev。可加--afterok准确的本课程前置作业号。任何模型未通过全体验证时，原入口继续阻止Dev。

五项标准库检查验证预算、占用拒绝、可见卡歧义拒绝、只查询分配UUID和无第三方库导入；它们不代表真实空闲卡检查已经通过。实际结果以每次resource_checks回执及独立真实smoke/passed.json为准。
