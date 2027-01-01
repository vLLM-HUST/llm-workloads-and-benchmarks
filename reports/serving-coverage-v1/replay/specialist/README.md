# 五项专项的复算与设备重放

在离线包根目录运行 `python -I -B -X utf8 verify.py` 可生成 results/specialist.csv。只需 Python
标准库。下文的设备步骤是可选的。普通服务矩阵仍按原契约展示，专项数据不能混入固定输出 256 token 的基线。

## 从记录到结果

在 data/serving-coverage-v1.json 中按 specialist、model、dataset 定位。每个组合对应 6 个指标，计数只能算一次。requests
给出相对时钟与用量，task_rows 保留逐题得分或轨迹核验结果。请求失败保留在分母。脚本重算汇总，不能从摘要还原原文、重新推理或独立重判。模型只接收历史前缀，不接收未来观测或本步标准答案。

| 数据集         | task_rows 从左到右                                                                               | 结果边界                                                                                                   |
| -------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| HotpotQA ReAct | 序号、请求数、读取数、检索命中数、是否按协议结束、答案 EM、词级 F1                               | 100 题均计入。旧轨迹只提供候选动作和可查记录，旧 Finish 和思考内容不参与评分。                             |
| ToolBench      | 题号、工具步数、名称匹配、名称与参数全匹配、有回答的结束动作、全部调用匹配且有回答、全部请求成功 | 按原历史前缀逐步预测。11 个非终止调用与 3 个终止动作分计。中途偏离后仍用原前缀。                           |
| τ²             | 原始任务 ID、终止原因、官方奖励、消息条数                                                        | 6 个 telecom_full 任务。ALL 评分包含环境状态和按题适用的动作要求。消息条数包括工具响应。                   |
| SyFi           | 会话编号、轮序、前缀长度、新增长度、输出长度、工具等待毫秒、长度核验通过                         | 三个完整会话，20 轮。等待时间来自工具耗时记录。                                                            |
| VisionArena    | 行号、请求有效、生成与存档回答归一化字符数、字符交集、全文相同、正序与逆序偏好                   | 两个长度各占一列。字符 F1 衡量重合度。偏好来自同一模型看图交换顺序的诊断，存在自评偏差。没有独立质量金标。 |

- 取时从客户端发送起算，到流结束为止。首个有效文本、工具名称或参数片段计为首输出，SyFi 使用首个生成 token ID。工具协议解析和缓冲影响时钟。输出至少两个 token 的成功请求参与平均
  TPOT。服务吞吐用成功请求和 token 数除以首发至末次响应的墙钟跨度，含轮间等待。
- τ² 分角色标记。只用代理调用计算六项，保留其中的模拟用户等待。simulator_calls 为另一角色的请求数。server_tokens 是各组服务端输入和生成计数的增量，τ²
  此处包括双方，单独核对后才筛选代理请求。视觉投票与预热均在主测之外。
- 聊天正常停止或工具调用才算成功，遇到长度上限计为失败。SyFi 按固定输出预算忽略 EOS，逐轮比对返回 ID 数及服务用量。服务成功不等于任务正确。每组只保留一次完整执行，不能据此判断版本优劣或
  B1 收益。

14B 前两次执行 τ² 时，流式工具调用的参数为空串，客户端在 JSON
解析阶段中断。第一次是无参工具，第二次是代理误用只向模拟用户开放的测速工具。两次均整批排除，包括第二批已评分的三题。最终执行时将零字节参数串转成空对象
`{}`。不补写任何参数值，不修改角色、工具名或非空参数。模拟器照常检查工具和权限，保留原始流回执。两模型均用官方 ALL 逻辑复核奖励。35B 未出现此类空串。

## 准备输入

在授权环境中每个模型使用单独空目录，复制本目录的脚本及依赖清单，设置 `umask 077`。任何原件和生成结果都应留在受控目录。下列文件须自行按原许可取得，校验摘要后再运行。客户端用 Python
3.12，安装 NumPy 1.26.4、PyArrow 和 Pillow。不要用 `python -O` 关闭核验。

1. 将项目存档的 SGLang benchmark/react/hotpotqa_100.jsonl 和
   [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab)
   的 distractor 验证分片放入工作目录。前者 SHA-256 为
   `41d0a75d73dd207a3fa3adb1440441d5a41442ed94eb19b2e38c3a00cc4519e9`，后者为
   `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`。运行
   `python -B hotpot.py match validation-00000-of-00001.parquet`，要求匹配 100 道题。按题干合并空白后精确匹配。每轮 Read
   一个原始 Search 或 Lookup 观测，Lookup 需要先读前序。每题最多六轮，每次最多 96 个 token，同时处理八题。至少读取一次且按格式 Finish
   才计完成。未完成题按零分保留。
1. 在原版 [OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench) 数据包中取
   test_instruction/G1_instruction.json 及 answer/G1_answer 中 588、608、1073 的
   `*_ChatGPT_DFS_woFilter_w2.json`，保留文件名。运行 `python -B tool.py prepare`。每个模型预测 14 次，每次最多 1,024 个
   token。保留 588 的放弃结局与 608 的三条原有截短观测，按存档函数声明和严格 JSON 参数判定。不同的可行工具路径也可能判为不一致。没有调用真实 API 或 FAC 裁判。
1. 使用 [TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) 的
   syfi_coding_trace.jsonl.gz，另存为 syfi.jsonl.gz 并运行 `python -B traceprep.py`。按源会话首次出现顺序分组，用 NumPy 种子
   0 置换后按字符串序取会话 0、1、10。按原始前缀和新输入长度构造 token 序列，保留可复用的前轮实际输出，缺口用固定种子补入 token ID。最长请求连同输出 46,646 个
   token。会话串行，保留轮内等待，共 13,217 毫秒。未使用作者的 Rust 运行器、文本池或缓存探针。源数据没有待执行代码和单测，不能报告代码正确率。
1. 仅 35B 使用已获许可的
   [VisionArena-Chat 指定修订](https://huggingface.co/datasets/lmarena-ai/VisionArena-Chat/tree/1394b4f59ab6f1f2e5aff6bc15b448e15960e170)
   首分片。运行 `python -B vision.py prepare train-00000-of-00043.parquet`。顺序取第 0、1、2 行，完整原图绑定首个用户回合，保留
   3、1、5 条历史消息，删去末条回答，再生成最多 1,024 个 token。判断顺序稳定性时将存档回答与新回答按正反两种顺序呈现，两次均指向同一回答才记偏好。不得转发图像与会话。
1. τ² 取
   [固定提交 ZIP](https://codeload.github.com/sierra-research/tau2-bench/zip/f8de30c298689cbe0117d76a378e7315a17e5bd8)
   保存为 tau2.zip，先核对 SHA-256 为
   `5559091bc3cd95b8b0d7d2f9b4a9845ab626fd518e49ca45938cf12ff590d01d`。若下载服务重新打包，请重新核对官方 Git
   文件树，勿跳过身份检查。与旧归档的整包字节不同，本轮逐文件核对提交树，telecom/tasks_full.json 的 SHA-256 仍为
   `37e562e1ae3242577407e1303b1548bc64e7ea68e37d36173e6747990ceaf8a4`。解压至
   tau/，保留顶层目录。在隔离环境运行以下命令，双角色均使用当前模型，200 步、最多 10 次错误、单轮试验，保存结果后重新比对全部 RewardInfo。任务集合见
   tau_ids.json。

```sh
python3.12 -m venv tauenv
tauenv/bin/python -m pip install -r tau-deps.txt
tauenv/bin/python -m pip install --no-deps ./tau/tau2-bench-f8de30c298689cbe0117d76a378e7315a17e5bd8
tauenv/bin/python -m pip check
```

## 设备运行

使用原生 Ascend 910B2 服务，35B 为 Qwen3.5-35B-A3B、BF16、TP2 及 EP、vLLM Ascend 0.23.0，关闭思考。14B 为
Qwen2.5-14B-Instruct、FP16、TP1、0.18.0 文本 SDK。视觉处理器与模型同目录。每款模型使用各自权重和分词器。使用新会话，独占分配的卡与本机端口。在相应 vLLM
环境配置 MODEL_PATH 后运行以下命令。按本地调度规则选择设备。

```bash
export SPECIALIST_MODEL=35b
if [[ "$SPECIALIST_MODEL" == 35b ]]; then
  args=(--served-model-name qwen3.5-35b --port 18971 --dtype bfloat16 --tensor-parallel-size 2 --enable-expert-parallel --tool-call-parser qwen3_coder)
else
  args=(--served-model-name qwen2.5-14b --port 18972 --dtype float16 --tensor-parallel-size 1 --tool-call-parser hermes --hf-overrides '{"rope_parameters":{"rope_theta":1000000.0,"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768}}')
fi
vllm serve "$MODEL_PATH" "${args[@]}" --host 127.0.0.1 --max-model-len 49152 \
  --kv-cache-dtype auto --block-size 128 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --pipeline-parallel-size 1 --data-parallel-size 1 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --enable-auto-tool-choice --enable-chunked-prefill \
  --no-enforce-eager --seed 0 --scheduling-policy fcfs --distributed-executor-backend mp \
  --disable-custom-all-reduce --no-trust-remote-code --load-format auto --no-enable-log-requests \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY"}' --cudagraph-capture-sizes 1 2 4 8 16
```

在另一终端设置相同的 SPECIALIST_MODEL，14B 改为
`14b`。客户端使用空闲的独立服务，预热后按以下顺序运行。脚本使用回环地址，任务模拟只使用本地工具环境。执行前检查模型已就绪、指标端点可用并核对配置。若失败，保留本轮证据，在新目录重新开始。

```bash
python -Bu probe.py
if [[ "$SPECIALIST_MODEL" == 35b ]]; then
  python -Bu measure.py react tool vision syfi tau
  python -B visual_pair.py
  python -B distill60.py results react tool vision syfi tau
else
  python -Bu measure.py react tool syfi tau
  python -B distill60.py results react tool syfi tau
fi
```

运行输出包含受控中间结果，不能直接分发。发布包只提供核验记录和经整理的可移植脚本。时钟、运行路径、工具调用 ID 与模型输出可能随环境变化，重放产生的新哈希无需与历史流哈希相等。
