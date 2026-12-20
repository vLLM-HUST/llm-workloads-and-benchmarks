# BioVLLM 单机 HTTP 服务评测

## 4.1 进入条件与证据

本地服务使用 Scientist 的 FastAPI 应用和真实 BioRuntime。仅在同一 Linux
主机的回环网络测量，时钟为系统单调纳秒。入口只允许本次进程的随机会话标识。每个输出目录必须新建。正式复算从原件重新审核每个请求。

| 候选    | 入口核查                                                                | 本次承诺                                         |
| ------- | ----------------------------------------------------------------------- | ------------------------------------------------ |
| ProGen2 | `runtime/server.py` 的 `/generate`，原生 `NativeAdmission` 支持增量提交 | 单卡、确定性、单提示词、固定长度、完整非流式返回 |
| ESM2    | 编码模式可用 `/encode`，输出为张量                                      | 需要张量验证与传输体积协议，待验                 |
| scGPT   | 已有原生单细胞驱动与 worker                                             | 现有通用 HTTP 入口未覆盖原始计数契约，待验       |

ProGen2 沿用注册的短、长用例和生成参数。一个 HTTP 请求对应一次单输入提交。固定参考来自已通过独立复算的离线目录，包含原始 token、作者参考模型逐位置 argmax 与选中 token
对数概率，要求生成 token 完全一致且最大绝对误差不超过注册阈值。只支持这个输出契约。导入前应校验可信的上游封存摘要。

```bash
bio-benchmark service fixture --reference "$START" --model "$MODEL" \
  --case progen_greedy_short --case progen_greedy_long --output "$OUT/fixture.json"
bio-benchmark service probe --model "$MODEL" --fixture "$OUT/fixture.json" --output "$OUT/probe"
bio-benchmark service verify --run "$OUT/probe" --sha256 "$SEAL"
```

`START` 指向已验证的档案内某个正常启动目录。设备采集沿用已有的固定依赖和干净源码，设置 `BENCHMARK_SCIENTIST_ROOT` 并从同一环境运行。输出摘要需另存到可信位置。独立的
`verify` 只需安装 Benchmark 的 Bio 依赖。

系统记录服务就绪、入口收到请求、入队、提交引擎、原生结果交回、服务响应和客户端读完的时刻。引擎区间包含内部调度与执行，不是设备内核时间。客户端以请求写完为已发，延迟从调用开始计至完整响应；并行区间不相加。预期拒绝、客户端超时、客户端主动断开和恢复请求分别核对。主动断开不代表引擎取消，服务端仍完成的工作单列。该入口不报告流式首
token 延迟。采样器在测量窗口外读取工作进程内存，设备遥测独立保留。

## 4.2 固定并发与固定到达率

```bash
bio-benchmark service capacity --model "$MODEL" --fixture "$OUT/fixture.json" \
  --cpus auto --limit 8 --concurrency 1 2 4 8 --calls 6 \
  --rates 1 2 3 4 6 10 --seconds 12 --repeats 2 --confirm 4 40 \
  --slo-ms 1500 --output "$OUT/capacity"
bio-benchmark service render --run "$OUT/capacity" --output "$OUT/views"
```

示例将 1500 ms
作为本轮实验目标，业务目标由使用方设定。负载为短、长输入交替。两条预热请求独立记录。固定并发时每路收到返回后才发下一条；固定到达按预定间隔独立发送，重复时反转顺序，最后另测指定确认点。入口上限是评测
HTTP 层的保护策略，上限外返回 429。不要将该拒绝阈值描述为模型物理容量。限流器、请求观测和完整响应序列化开销保留。

按计划到达的请求计入迟发和未发。固定到达的迟发阈值为 50
ms。按实际写完的请求计算窗口内互斥终态和截止时在途数，另存排空后的终态。成功延迟统计包含排空期，固定到达从计划时刻算起。仅成功且数值合格、在窗口内完成且符合延迟目标的请求计入达标吞吐。分位数使用最近秩，p99
要求本窗口至少 100 条成功记录且持续至少 30 秒。每档均需排空后全成功、无迟发与漏发、p95
达标。按从低到高连续达标的最高档报告，任一轮或确认窗口未通过则该档不能通过。另报超时、拒绝、错误、取消比例及在途峰值。该结果适用于有限测试窗口，持续承载还需长时间验证。

## 4.3 持续负载、恢复与校准

```bash
bio-benchmark service stability --model "$MODEL" --fixture "$OUT/fixture.json" \
  --pairs 2 --seed 20261218 --seconds 300 --rate 4 --limit 8 --slo-ms 1500 \
  --output "$OUT/stability"
bio-benchmark service render --run "$OUT/stability" --output "$OUT/stability-view"
bio-benchmark study stability --cpus auto --experiment "$OUT/esm-aa"
```

服务诊断每对独立冷启动包含一次默认主机范围、一次拓扑限定范围。按随机种子安排相同数量的正反序对。预热后分别执行两轮长短交替，比较每次启动同一用例的中位数。每次启动都发送一个预期拒绝，再在同一工作进程复测有效请求。仅在最后一次本地
CPU 条件下加入不中断的持续窗口，独立记录后续排空。该窗口不加入两种 CPU
策略的配对比值。按计划时间等分成五段报告漂移。首末段比值仅作诊断。启动间内存有不同的基线，各自报告工作进程的分配和预留峰值及窗口末值。不能用预留增长单独认定泄漏。

`threads.jsonl` 采样当前工作进程每条线程的 TID、出生时钟、最近 CPU、掩码索引及用户加内核 CPU 时间。每次采样按 PID 与进程出生时钟核对，不跟踪其他进程。最近 CPU
仅是离散采样，节点来自 Linux sysfs，无法推断完整的线程驻留时间或内存归属。活跃线程按相邻读取的累计 CPU 时间是否增长标记。插件的绑定告警与主机掩码分开记录。诊断不自动推荐性能改动。

另用原有离线 `study stability` 对同版本的 ESM2 短、长、混合用例重新校准，4 对完整启动，沿用原先 95%
区间、顺序检查及规划可测降幅判据。标记需复核的用例不得据此自动裁决小幅变化。

## 4.4 按风险选择回归任务

在干净的 Benchmark 源码目录执行。PR 层仅需 Python、测试和 Bio 依赖。后三层沿用固定的设备环境和可信的 Scientist
根目录。所有路径相对计划书所在目录解析。原件、计划与输出分开存放。输出路径在两个仓库外。

```bash
bio-benchmark service regression --tier pr --output "$RUN/pr"
bio-benchmark service regression --tier device --plan device.json --output "$RUN/device"
bio-benchmark service regression --tier periodic --plan periodic.json --rotation 0 --output "$RUN/periodic"
bio-benchmark service regression --tier candidate --plan candidate.json --output "$RUN/candidate"
```

计划格式示例。归档摘要须来自可信发布清单。切勿以待验目录重新生成的哈希代替已登记摘要。

```json
{
  "schema": "bio.regression.v1",
  "tier": "periodic",
  "jobs": [
    {
      "name": "rotation",
      "kind": "core",
      "groups": ["cells", "sequence_prototypes", "hyenadna_pooling"],
      "reason": "轮换真实核心集，保留同一组中的初始化、故障和恢复"
    }
  ]
}
```

每项填写唯一的 `name` 和说明覆盖原因的 `reason`。默认必测。例外需明确 `required: false`，仍保留状态。任务类型如下。

| kind    | 适用场景及字段                                                                                                                                                                                                                                                   |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| cpu     | 运行独立的 Bio 测试集合并核对 JUnit。跳过、失败或空集合均不通过。PR 只允许此类任务                                                                                                                                                                               |
| core    | 使用 `groups` 中第 `rotation % len(groups)` 个分组执行正式离线协议和遥测。单元素数组固定为必测组                                                                                                                                                                 |
| measure | 重新测量 `mode` 为 probe、capacity 或 stability 的服务。指定 `model`、`fixture`、`fixture_sha256` 和可选 `limit`。容量填 `cpus` 以及 `settings` 中的 concurrency、rates、seconds、repeats、calls、slo_ms、confirm。持续负载填 pairs、seed、seconds、rate、slo_ms |
| service | 从 `input` 目录用 `seal.json` 的外部 `sha256` 逐请求复算指定 `mode`。可固定 `oracle`、`max_age_h`。容量可加 `baseline`，其中同样写 input 和 sha256。仅在同配置、同 Scientist、时序正确时报告逐窗差异，不作配对收益推断                                           |
| archive | 用 `input` 和 `sha256` 指定 analytics 的 delivery.tar.zst。检查证据清单、数值与报告字节                                                                                                                                                                          |

设备层至少有一个必测的 core 或
measure。对适配器改动加入同驱动对照。改动共享路径时追加不同执行机制的分组。周期任务用轮次选组，同时安排历史档案复放和服务边界复核。候选层显式列出承诺范围。计划不接受自定义命令。

GitHub Actions 在 PR、手动及每周触发时仅执行 GitHub 托管的 CPU 快检。设备、周期和候选任务由可信设备主机上的本地调度器调用同一
CLI，主机独立管理受审源码、运行环境和证据。工作流不连接设备主机。

以下命令可由主机的每周定时任务调用。预先激活设备环境、进入指定版本的干净源码目录，并将 `BIO_REGRESSION_HOME` 指向仓库外的计划与结果目录。共享同一设备的本地任务采用同一把锁。按
UTC 周次轮转，每次创建独立输出目录。失败续跑时沿用原轮次和输出目录。

```bash
set -eu
root="${BIO_REGRESSION_HOME:?}"
mkdir -p "$root/runs"
rotation=$(( $(date -u +%s) / 604800 ))
run="$root/runs/periodic-$rotation-$(date -u +%Y%m%dT%H%M%SZ)"
flock -n "$root/device.lock" bio-benchmark service regression --tier periodic \
  --plan "$root/periodic.json" --rotation "$rotation" --output "$run"
```

服务门槛指定 `min_rate` 和 `slo_ms`。持续负载还要指定 `seconds`。容量必须从最低档连续通过到目标档。缺少对应档位、时长不足、基准不匹配或过期记为
insufficient，门槛未过记为 regression，内容错误或质量失败记为 failed。档案复算通过只说明证据可重建，保留原性能结论。

每次落盘 `plan.json`、每项的 `attempt-NNNN`、`receipt-NNNN.json` 及最新状态
`latest.json`。设备释放不明时阻塞后续设备作业。失败返回非零。修复缺项后用相同命令和
`--resume`。已有成功项须匹配冻结计划、版本、依赖、回执与原件摘要。改变配置、代码或轮次应另起目录。失败尝试不覆盖，尚未写完的尝试不会当成成功使用。

## 4.5 候选版本报告

按一次实际交付的目标版本和承诺范围准备 release.json。生成时需要同提交、干净的 Scientist 和 Bio 复算环境，构建和复算均需系统的
zstd。结果目录必须是新路径。解包校验使用系统临时目录，建议设置足够空间的 `TMPDIR`。单次消耗包括展开后的回归目录和最大的一份解压档案。

```bash
bio-benchmark service release --plan release.json --output "$OUT/release"
bio-benchmark service rebuild --package "$OUT/release/release.tar.zst" \
  --sha256 "$TRUSTED_SHA256" --output "$OUT/rebuilt"
```

计划使用 `schema: bio.release.v1`。为避免误用过往成绩，填入 `label`、完整的 `scientist`
提交、`device`（卡号字符串和设备型号组成的数组）、`required_cases`（目标用例 ID 数组）和
`required_modes`（服务模式数组）。每个来源集合使用名称映射到输入对象，名称限字母、数字、下划线、点和连字符。对象填写 `path` 和预先核实的
`sha256`，路径相对计划目录。四种集合如下。

| 来源        | 需要的内容                                                                                           | 摘要覆盖              |
| ----------- | ---------------------------------------------------------------------------------------------------- | --------------------- |
| runs        | 四层的回归目录，允许同一层多次轮转。故障演练可增加 `expect_status`，列出预期失败任务状态，单列为负控 | latest.json           |
| services    | 候选层必测服务原件，填写 `mode`。同一封存只填一次，包含用于对照的基准轮                              | seal.json             |
| analytics   | 经过 archive 任务数值重放的离线交付包，`scope` 为 calibration 或 history                             | 整个 delivery.tar.zst |
| comparisons | 可选的既有正式配对实验包，含 reports/formal、tests/formal-independent.json 和原始档案                | 整个 ZIP              |

报告与原件放在 release.tar.zst 中。外部摘要见 release.sha256，分发时独立保管。包内 inputs/catalog.json 保存去掉绝对路径的计划。各输入可在
inputs 下按集合和名称定位。复算只读取原件，忽略历史命令和原机器路径，不执行包内程序。

默认 `rebuild` 在无设备、无 Scientist 的环境检查所有文件，重放 HTTP、回归回执、离线原始计时、已有质量检查及档案一致性，重建 matrix.json、report.md 和
dashboard.html 并逐字节核对。增加 `--replay` 后，使用本地可信的同版本 Scientist 从三个核心分组的原始张量重新执行数值检查和成本分析。外部 A/B
只导入其独立复核过的原结论。

命令默认的 `passed` 表示报告构建或复算成功。发布门禁还须检查 `decision.status` 或增加 `--require-eligible`。blocked
表示回归、数值或覆盖不满足门槛。review 表示存在待复核因素。eligible 表示满足本次登记的门槛。后二者都不代表下游质量经过认证。带门禁执行时只有 eligible
可返回零。报告和复算命令均不会发版。
