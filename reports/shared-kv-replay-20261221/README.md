# 单卡共享 KV 回放的历史对照

[Ascend #85](https://github.com/vLLM-HUST/vllm-ascend-hust/pull/85) 的三份公开结果文件逐字节保存于此。
[原实验和命令](https://github.com/hellolazy1024/vllm-ascend-hust/tree/9a8c62cbf96a8d2dfd895aff7c3b2b722e4b1e47/examples/shared_kv_replay_910b2)
由 hellolazy1024 提交。目录日期为归档日期。

原生探针记录为 Ascend 910B2，单卡，128 token 页。原实验使用 Qwen3-0.6B BF16，固定 vLLM 与 Ascend 插件 0.23 运行时。 两个运行时提交见
[算子与动态回放](operator-validation.json) 的 `runtime` 字段。 六次改变物理页或后缀长度后的回放最大绝对误差为 0.0009765625。

## 读数范围

[QASPER](qasper-singleton.json) 与 [LongBench](longbench.json) 都以仅共享前缀的 wide 为对照，比较增加 singleton
回放后的变化。 每个请求固定生成 32 个 token。下表按每臂总 token 数除以对应总秒数计算吞吐，单列计入前缀预载的结果。 两列均未计入服务启动，P95 为批次口径。

| 负载            | 每臂请求 | 生成吞吐变化 | 含预载吞吐变化 | 批次 P95 变化 | 质量变化                                  |
| --------------- | -------: | -----------: | -------------: | ------------: | ----------------------------------------- |
| QASPER          |     1451 |       +4.52% |         +3.15% |        -3.17% | Answer F1 相同，有一条输出 token 序列变化 |
| NarrativeQA     |      200 |       -0.01% |         +0.04% |        -0.29% | QA F1 相同                                |
| MultiFieldQA-en |      150 |      +31.89% |        +21.87% |        -0.69% | QA F1 降 0.28 个百分点                    |
| GovReport       |      200 |      +21.52% |        +12.79% |        -0.49% | ROUGE-L 升 0.08 个百分点                  |

LongBench 在同一进程交替运行 AB 与 BA。NarrativeQA 和 GovReport 分别截断了 85 和 3 篇输入文档。 MultiFieldQA-en 只有 88 篇触发
singleton 回放，表内分母覆盖全部 150 篇。

## 校验

在本目录执行以下命令，核对原文件和汇总计算。

```sh
sha256sum -c SHA256SUMS
python3 recompute.py
```

原 PR 仅提交这三份结果 JSON，未附逐请求完整输出和设备日志。不能独立重算分位数或重新判分。 本归档不代表当前主线兼容性、质量非劣或默认启用资格，不进入正式榜单。
