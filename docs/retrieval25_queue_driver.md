# 等待本项目释放显卡后的自动接续

当前三个全量作业在dg103的三张卡上运行。另一张卡已有计算占用；41455已真实验证资源检查以75退出且未加载模型。dg104宕机，其他在线节点已分配满。不能结束其他进程或改CUDA_VISIBLE_DEVICES绕开分配。

此脚本只在login1持久运行标准库监控和提交，不在login1推理。它只查询本课程提交回执对应的准确作业号。已有三个模型结束释放资源后，接着提交剩余模型真实短测；只有Slurm正常结束、实际20文档/4长文、代码/模型指纹、向量维度、batch/single、池化、全CPU/GPU数值回执通过，才提交对应全量。低分不删模型，失败不冒充空结果，不编辑冻结源码或超参数。

全部五模型valid完成且产物哈希核对后，才提交原方法的all阶段：复用验证、完整冻结、五模型Dev、550份独立复算、汇总和FINAL_REPORT.md。原方法提交与资源检查提交分别记录，接续器本身另记不可变提交。它不调用外部榜单、GitHub写入、邮件或其他消息服务。

资源等待不使用本平台未生效的SBATCH_DEPENDENCY环境变量。接续器根据自己的实际计算任务结束事件安排新任务；资源检查拒绝的卡不被当成已释放的空闲卡。无已知释放事件时最多3次、间隔至少15分钟的分配检查，检查有占用就不加载模型。18小时截止后保留全部作业和产物，标记未完成；不自动重写代码或反复重提科学执行失败的作业。

单实例锁在课程operations/QUEUE_DRIVER.lock。恢复前核对准确PID；出现pending_submission时代表提交状态不确定，必须先核实际队列与回执，不能换ID重放。运行期间不要再从另一个窗口手动提交同一模型阶段。停止接续器不结束任何Slurm作业。

六项标准库测试验证实际短测证据缺失、来源/模型/数值不匹配、验证结果被改动、25/550/总行数不完整，以及其他运行的回执被拒绝；另用模拟Slurm与编码结果走完资源释放→两份短测→两份全量→统一Dev/报告的接续顺序。模拟不代表真实调度与模型效果通过，真实进度以operations/queue-state.json、接续器日志和Slurm回执为准。

```bash
COURSE=/data-ai/sl20250133/coursework-NLP-20261216
PY="$COURSE/.venv/bin/python"
DRIVER_SHA=实际接续器提交
"$PY" "$COURSE/queue-driver-v1/src/pipeline/retrieval25_queue_driver.py" \
  --plan "$COURSE/operations/queue-plan.json" --driver-commit "$DRIVER_SHA"
# 预演通过后，加--watch；保存stdout/stderr、准确PID。原source-v3保持不动。
```
