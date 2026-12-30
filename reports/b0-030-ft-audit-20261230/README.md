# 官方 0.30 的 4.1 算量核验与补丁复测

Qwen3.5-35B-A3B BF16，Ascend 910B2 双卡 TP2，串行 MTP2。2026-12-30 复核了已封存的 MMLU-Pro 200 题定长测试，每请求输出 256
token。本次没有新增设备计时。

| 4.1                         | 官方原版 0.30.0          | KV 前缀补丁版                          |
| --------------------------- | ------------------------ | -------------------------------------- |
| 第二步 KV 长度              | 沿整个首步查询长度加一   | 按本次写入位置加一，同步主机与设备长度 |
| 每个 rank 偏长行数 / 总行数 | 4,147 / 19,342（21.44%） | 0 / 19,324                             |
| 三轮原生时间 T 合计         | 308.875 秒               | 315.084 秒                             |
| 必要算量 F 与参考效率下界   | 核验未通过，两项留空     | 通过独立复测，效率下界 32.02%          |

补丁版使用自己的三轮时间和算量。两组记录分开保留，不能用补丁版算量和原版计时拼出效率。4.2 至 4.4 仍引用原版各自的测量。正式验收基线仍为原版 0.18。

## 原版为何保留计时，却不能给出效率

[原版三轮计时](../official-b0-030-full-report-20261122-v1/original-report.json)已完成。首次独立算量采集读取了 0.30 已移除的
`proposer.pcp_size`，项目[修复采集器](https://github.com/DeepLinkNext/DLEngine/pull/78)后，200
个请求全部完成。之后的拒绝发生在检查注意力长度时。

[第一条反例](../official-b0-030-full-report-20261122-v1/automatic-ft-rejection.json)的调用编号为 5，行号为 0。首步位置有
1381、1382、1383，选中 1381，第二步按源码写位置 1382。位置从 0 开始，含写入位置的前缀长度为 1383。注意力元数据却把首步完整长度 1384 加一得到 1385，覆盖了额外的
1383 和 1384 两个位置。其中 1384 在本次调用中找不到写入来源。

[上游实现说明](https://github.com/vllm-project/vllm-ascend/pull/14883)解释了主机长度保留上界的原因。[提议器](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/spec_decode/llm_base_proposer.py#L1227-L1243)对独立设备缓冲扣除被拒的草稿位置。[串行注意力路径](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/utils.py#L678-L712)优先选择主机镜像。探针记录的
[seq_lens 和 seq_lens_list](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L407-L417)可来自同一个镜像，没有独立观测
seq_lens_gpu 或内核访存。

## 对算量的影响

两个 rank 的原版草稿记录摘要相同，按单个 rank 统计。核验比较第二步上报长度与所选位置加二，每行对应一次调用中的一个请求。偏长比例不能解释为答案错误率或额外算量比例。

[依赖审计](../../website-publication/data/b0-030-draft-envelope-audit-v1.json)显示，在 4,147 个偏长记录中，2,605
个进入保留草稿的逻辑计算依赖，另 1,542 个没有进入。缺少实际读取掩码或尾部缓存槽归属证据，因此无法证明多出的位置均可忽略，也不能把它们全算作必要工作。这个结论限于上述 vLLM-Ascend
路径，不能据此断言内核发生越界读取或最终答案错误。

## 复核来源

- [原版复算包与说明](../official-b0-030-full-report-20261122-v1/README.md)保留原版失败和最小反例。[依赖检查方法](https://github.com/DeepLinkNext/DLEngine/pull/85)另查可能影响保留草稿的行。
- 官网新增文件逐字节取自[封存附件](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/releases/tag/official-b0-0.23-0.30-fullraw-20261122-v1)中的
  `draft-envelope-audit-0.30.0-v1.json`，SHA-256 见同一发布的 `draft-envelope-replay-manifest-v1.json`。
- [独立补丁复测](../b0-mtp-kv-prefix-repair-v1/README.md)及[补丁、原始源码校验与 F/T 复算](https://github.com/DeepLinkNext/DLEngine/releases/tag/b0-0.23-0.30-mtp-kv-prefix-repair-v1)只适用于修补后的版本。
