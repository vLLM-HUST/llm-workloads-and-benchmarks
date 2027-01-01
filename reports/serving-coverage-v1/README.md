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
| [企业内部复测](https://vllm-hust.sage.org.ai/reproduce.html?resolution=restricted#coverage) |        4 |        1 |     30 | 仅公开来源、配置、摘要和核验状态                                                          |
| [专项协议](https://vllm-hust.sage.org.ai/reproduce.html?resolution=specialist#coverage)     |        5 |        5 |     60 | [专项任务范围 #244](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/issues/244) |
| [未取得原件](https://vllm-hust.sage.org.ai/reproduce.html?resolution=missing#coverage)      |        0 |        0 |      0 | 所有通用服务项均有实测依据                                                                |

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

## PAIO 原件追溯与受限补测

2027 年 1 月 1 日补回此前缺失的 24 格。原公共表中 348 个空格的去向为 258 个公开值、30 个受限实测和 60 个需专项协议的指标。288
个适用的通用服务指标均已有实测依据，未增加 B1 配对。

- 对照[企业来源回执](../../docs/workload-data/ENTERPRISE_REQUESTS.zh-CN.md)和旧评测盘存档，逐文件核对原件大小与 SHA-256。
- 对照[四卡路由实验](../prefix-router-qwen35-tp2-20261024/REPORT.zh-CN.md)追溯 Prefix-Shared 和 Reuse-Conv。两份
  5,000 条请求的解包文件与归档原件逐字节一致。[固定子集](../prefix-router-qwen35-tp2-20261024/selected-manifest.json)中两组各
  20 条消息的摘要也逐条吻合。现用 35B 单个双卡服务，关闭前缀缓存。未把旧双后端路由试验计作单服务吞吐。
- [LongText](../../docs/workload-data/validation/paio-longtext-4000-npu-20261022.json) 共 4,000 条，旧版
  27B 三条请求为 128K 配置的格式核验。本次分别用 35B 和 14B 在 32K 窗口补测。每条正文按对应模型的分词器从首尾各取至多 15,360 个
  token，若切开字符则向内收缩，拼接后重新编码并确认不超过 30,720 个正文
  token。聊天模板另计，保留输出空间。限于该窗口下的服务性能，不评价全长、答案正确率、缓存收益或生产请求代表性。

以上四组独立补测均按原顺序取前 200 条单轮用户输入，沿用对应模型的硬件规格、服务和客户端配置。检查输入摘要、实际 token 总量、固定输出长度、请求状态、服务日志和结束后的设备状态。会话以新的
session_id 单列，旧有 Semantic-Similar 和其他历史记录不变。归档位置仅能证明来源，早期公开回执未绑定具体宿主机。

受限实测仅公开来源、配置、摘要及核验状态。离线包检查回执与服务会话的对应关系。数值栏保留空白，不能用公开材料独立复算这 30 个值。原始请求、回答、内部路径及私有日志不分发。
