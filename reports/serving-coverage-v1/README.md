# 逐项核对数据集服务测试

[官网逐项清单](https://vllm-hust.sage.org.ai/reproduce.html#coverage) ·
[公开证据](../../website-publication/data/serving-coverage-v1.json) ·
[测试矩阵](https://vllm-hust.sage.org.ai/dataset-validation.html#supplementary-results)

## 范围与去重

旧公开表包含 348 个 not_tested 格，对应 43 个数据集、58 个模型与数据集组合。每组分别记录请求吞吐、输出 token 吞吐、总 token 吞吐、平均 TTFT、平均 TPOT
和请求成功率。35B 规划表占 258 格，14B Home 历史表占 90 格。历史状态可以用 validation_archive.csv 核对，核对后的状态见
validation.csv。serving.csv 按原表、数据集、指标逐格列出依据。

| 处理                                                                                        | 35B 组数 | 14B 组数 | 指标格 | 依据                                                                                      |
| ------------------------------------------------------------------------------------------- | -------: | -------: | -----: | ----------------------------------------------------------------------------------------- |
| [引用已有实测](https://vllm-hust.sage.org.ai/reproduce.html?resolution=reused#coverage)     |       21 |        0 |    126 | [修正工作簿交叉核验](../qwen35-b0-xlsx-cross-validation-20261008/README.md)               |
| [本轮公开补测](https://vllm-hust.sage.org.ai/reproduce.html?resolution=measured#coverage)   |       13 |        9 |    132 | 独立单轮服务测试                                                                          |
| [企业内部复测](https://vllm-hust.sage.org.ai/reproduce.html?resolution=restricted#coverage) |        1 |        0 |      6 | 仅公开来源、配置、摘要和核验状态                                                          |
| [专项协议](https://vllm-hust.sage.org.ai/reproduce.html?resolution=specialist#coverage)     |        5 |        5 |     60 | [专项任务范围 #244](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/issues/244) |
| [未取得原件](https://vllm-hust.sage.org.ai/reproduce.html?resolution=missing#coverage)      |        3 |        1 |     24 | 缺少摘要一致的授权输入                                                                    |

原有 35B 数据来自
[具体配置场景](../../website-publication/data/dataset_validation_qwen35_tp2_ep_ctx32k_apcoff_inf_out256.json)。逐一比对工作簿中
105 个数值和工程清单中的 21 个成功率。4,164 个计划请求中完成 4,161 个。JSONSchemaBench 失败 1 个，LongBench-V2 失败 2 个。保留文件观测等级 R
与运行关联等级 D。同一实测在多张表出现只算一次。

另有 14B GSM8K 的 vSpec 工程配对。单独核对了 Target 与 EAGLE 两组六项和未准入候选的原值，保留在公开证据的 historical_gsm8k 与离线包
serving_history.csv。原截图中只有 ARC-Easy 的六项获得匹配的 B1。没有把新增对照和历史候选混配。

## 新增实测

共公开 22 组独立测量，计划 4,400，完成 4,400，失败 0。每个数据集只跑一个批次。未用于估计重复试验方差、MOD 增益或任务正确率。

- 35B ·
  bbh、bfcl-v4、burstgpt-trace、gpqa、infinitebench、livecodebench-test-generation、schemastore、sharegpt-v3、sonnet、structeval、ultrachat-200k、wildchat、wildchat-4.8m。
- 14B ·
  bfcl-v4、burstgpt-trace、gpqa、gsm8k、infinitebench、schemastore、ultrachat-200k、wildchat、wildchat-4.8m。

35B 使用 vLLM 和 vLLM Ascend 0.23.0，双卡 Ascend 910B2，BF16，TP2、EP 开。配置遵照
[#242](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/issues/242)，补充行在对应命名配置中展示。该批次独立记录模型文件哈希与运行环境，未推定与历史工作簿使用同一构建或卡对。容器
CPU 集合与 NUMA 自动绑核冲突，运行时跳过自动绑核。服务正常关闭后，Python 报告清理信号量和共享内存对象的警告。退出码为 0，设备进程复查为空。

14B 使用单卡 Ascend 910B2，FP16，TP1，vLLM 和 vLLM Ascend 0.18.0 的文本 SDK，CANN 8.5.1，含项目原有的 Qwen3.5
文本兼容补丁，摘要随配置保留。与早期 Home 截图环境分列。首次启动在共享目录清理 Triton 临时文件时因 ENOTEMPTY 退出，无正式请求。重试使用同一张卡、相同服务参数，校验 SDK
归档及文件后切换至容器内存目录。启动失败记录见 startup_attempts。重试在全部批次完成后正常退出，退出码为 0。Python 关闭时报告清理共享内存对象的警告，复查设备空闲。

两组均关闭 APC，启用分块预填充，最大长度 32768，最多 16 条序列，每批最多 8192 个 token，FULL_DECODE_ONLY，捕获规模 1、2、4、8、16。客户端同为 vLLM
0.23.0，使用 OpenAI Chat 流式请求。每组固定 200 条输入，seed 0 打乱，temperature 0，无到达率限制，固定输出
256。服务端只应用一次聊天模板。启动时通过健康检查和模型列表确认服务就绪。各批次没有另发聊天预热请求。全量客户端参数与服务参数以数组形式记录在
profiles，部署路径、绑定地址、端口、输入与输出目录用占位符替代。

客户端一次提交 200 条请求，服务端最多同时运行 16 条。TTFT 包含队列等待，不代表单用户无排队时的首 token 延迟。首次请求也可能包含编译开销。

以客户端总时间为分母。三项吞吐的分子分别为成功请求数、输出 token 总数、输入与输出 token 总和。成功率分母为计划数。每个公开批次的 requests 仅保留输入 token 数与首
token 时间（秒），TTFT 取均值并换算为毫秒。由于每条均生成 256 个 token，平均 TPOT 等于平均端到端毫秒数减平均 TTFT 后除以
255。端到端时间包括流式响应最后的用量信息。服务端计数器增量与客户端输入、输出总数逐组一致。

## 自备原件与适用边界

[输入构建脚本](replay/inputs/README.md)、[常规数据和长上下文](replay/b0/README.zh-CN.md)、[对话与长度回放](replay/other/README.md)
说明了如何从有权使用的文件生成同一批请求。离线核算只需 Python 标准库，重建输入和在设备上复跑分别需要对应依赖、原件及运行环境。

InfiniteBench 仅测 math_find，取前 200 条，使用对应模型分词器保留首尾各 15,872 个 token。没有完整长上下文成绩。BurstGPT
按原文件字段名取样，回放长度并合成文本，未复现原到达时间。WildChat-4.8M 按原频次保留重复请求。工具、代码和结构化文本只测单轮服务。HotpotQA
ReAct、SyFi、τ²-bench、ToolBench 与 VisionArena 需要专用执行环境和判据，通用六项不适用。14B 文本模型不能接收 VisionArena 原图。

PAIO Semantic-Similar 仅在受控环境完成固定子集验证，保留可公开的凭据。两模型缺 PAIO LongText，35B 另缺 Prefix-Shared 和
Reuse-Conv。LongText 旧回执前三条约 7.7 万至 8.2 万 token，超过本次 32K 窗口。取得授权原件后仍须单列长上下文配置或约定分窗方法。逐组声明所需源摘要。旧版 27B
的三条请求格式核验和不同配置的双后端路由试验无法填入上述缺项。保留
[企业数据边界](../../docs/workload-data/ENTERPRISE_REQUESTS.zh-CN.md)，不发布企业原文、逐请求内容、模型回答、内部路径或运行凭据。
