# BioVLLM 持续回归值班手册

先从一份排期开始。每个计划使用一个固定的 Benchmark 提交和一套 [R4 部署](BIO_MEASURE.zh-CN.md)。同一计划的时点按 UTC
串行执行。队列保存原件和审批，报告可以在独立目录重新生成。运行结果用于工程排查，发布仍须通过[候选验收](BIO_CANDIDATE.zh-CN.md)。

## 哪一层该做什么

| 入口                           | 输入与执行方式                                                  | 成功的含义                                                                                   |
| ------------------------------ | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `service regression --tier pr` | GitHub 托管 CPU 或本地干净 Git 检出。安装 `.[test,bio]` 和 zstd | 无需 29 档私有原件、Scientist 和设备。跑契约、小样本、选测、负例，检查 schema 并编译审计脚本 |
| `device`                       | 根据变更选测记录冻结设备分组                                    | 只对选中的分组负责                                                                           |
| `periodic`                     | 轮转代表组、全流程及历史包，支持独立 CPU 排期                   | 自动 CPU 和自动设备分开计数                                                                  |
| `candidate`                    | 每个时点至少包含 `full:A` 与 `full:B`，可追加其他已注册分组     | 本次承诺的范围完成。单次重叠不能推断优化显著性                                               |

普通 PR 和每周 CPU
工作流都没有设备凭据。设备侧由受信账户在已审核的干净检出中运行。审批文件由该账户管理，需通过文件系统权限隔离外部写入者。这里的本地审批记录可由同一操作者自行复核，不提供人员身份认证或多方签名。不要用来自未受信
PR 的检出、解释器或可写脚本启动队列。单卡使用同一 Linux 用户和固定 HOME，跨账户、跨容器共享同一物理卡时由外层资源管理器互斥。

## 登记三次轮转

设置 `X` 为 R4 工作目录，`M` 为包含 Git 元数据的 Benchmark 源码目录，`QUEUE`
为持久化绝对路径，均在检出目录之外存放运行产物。下列例子在十分钟后开始，每小时一次。请先确认设备分配与存储预算。

```bash
export PYTHONPATH="$M/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$QUEUE"
cd "$M"
ctl() { "$X/device/bin/python" -m vllm_hust_benchmark.bio continuous "$@"; }
python3 - <<'PY' > "$QUEUE/rotation.json"
import json, time
print(json.dumps(dict(
    owner="Benchmark on-call", tier="periodic", slots=3, interval_s=3600,
    start_ns=time.time_ns()+600*10**9, grace_s=600, timeout_s=1800,
    rotation=[["representative:A"], ["full:A"], ["history"]],
    reserve_bytes=536870912, fresh_s=86400, retain_days=30
)))
PY
ctl register --queue "$QUEUE" --workspace "$X" --spec "$QUEUE/rotation.json"
```

将返回的 64 位摘要赋给 `PIN`。从审核通过的变更单取得完整的 Benchmark 提交号 `REV`，设置
`OPERATOR`。核对待审文件内设备、解释器、两版引擎、分组、工作区和排期。只有获准的计划可以触发。提前启动 watch，进程退出后不会自动续订。

```bash
cat "$QUEUE/raw/$PIN/plan.json"
ctl approve --queue "$QUEUE" --pin "$PIN" --commit "$REV" --operator "$OPERATOR" --reason "reviewed engineering rotation"
ctl watch --queue "$QUEUE" --pin "$PIN"
```

- `representative:A` 和 `representative:B` 分别采集三个已注册代表用例。全流程 `full:A` 和 `full:B` 使用 R4 的混合长度用例。A、B
  绑定已登记版本。换版本、契约、物理设备、部署或执行代码须重新登记和审核。
- 旧矩阵每组作为一个独立作业，例如 `["matrix:B:scgpt_tasks","full:B"]`。组名须由受测版注册表解析。沿用原始 run 与
  verify，上一组完成且确认清理后方可再次用卡。可比率按一个原生验收组记一个必测项，内部子测试单列在矩阵原件中。
- 仅需历史回放时使用 `tier=periodic`、`slots=1`、`rotation=[["history"]]`，使用 `$X/tensor/bin/python`
  执行整个流程。需要已核对的历史包、张量环境和 A 版检出。混合排期使用设备解释器做整份部署检查，再由张量解释器独立回放历史包。历史结果不折算为新卡成绩。
- 一个队列可保留多份排期。每份排期需由外部进程管理器运行一次 watch。重启后已处理的时点只记重复事件，继续等待后续时点。超过宽限期的未执行时点记为漏跑，不静默补发。保留原始退出码和标准输出。0
  表示本次操作完成，1 表示未通过、漏跑或重复，2 表示拒绝或操作错误。

## 报警、恢复和交接

先查看报告中的计划摘要、时点编号、组名、责任人、原件位置和 PID。计划根为 `raw/PIN`，时点从 0 编号。查看 `slot-00000/run-0000/group-TOKEN` 的
intent、process、heartbeat 和 result。心跳约每 2 秒写一次，超过 20 秒或失去租约会中止本组。超时按子进程启动起算，终止范围限于该作业的进程组。

```bash
ctl cancel --queue "$QUEUE" --pin "$PIN" --slot 0 --token "$TOKEN" --operator "$OPERATOR" --reason "stop this attempt"
ctl clear --queue "$QUEUE" --pin "$PIN" --token "$TOKEN" --operator "$OPERATOR" --reason "process group gone and device inspected"
ctl dispatch --queue "$QUEUE" --pin "$PIN" --slot 0 --resume
```

上面三条为不同情形的处置命令，按需使用。

| 现象                             | 值班动作                                                                                                                                                |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 重复触发                         | 查 `events` 和原时点。运行中或已通过的时点不重复计成绩                                                                                                  |
| 组失败但清理已确认               | 独立组继续。确认原因后显式续跑。新尝试追加，只复用同一时点且摘要、部署、审批核对一致的已通过组                                                          |
| 租约丢失、进程未退出或卡状态不明 | 暂停用卡。核查 pending 指向的进程组和设备。仅在原部署能证明进程组结束、卡空闲后使用 clear。保留清理回执。缺少进程凭证时保持隔离，不能直接删锁或估算卡时 |
| 未获批或有漂移                   | 未批准先审核，漂移先封存旧记录再重新登记。原件损坏先恢复可信备份，禁止手改历史摘要                                                                      |
| 空间不足                         | 查 `space.json` 的可用、预估及保留量。先清理可再生报告或将完整队列归档并验摘要。预检按分组估算，不提供硬配额                                            |
| 过期                             | 过期结果保留历史状态，退出可比统计。另建新排期，不覆盖历史成功项                                                                                        |

## 复算成本与诊断基线

```bash
ctl report --queue "$QUEUE" --output "$VIEW"
python3 -I -S scripts/audit_bio_continuous.py "$QUEUE" "$VIEW/ledger.json" --sha256 "$REVIEWED_LEDGER_DIGEST"
```

在没有写入的时点运行，VIEW 取新目录。独立脚本要求有完整终态，逐项核对审批、进程、时钟、判据、重试引用、占卡和存储。报告按生成时点计算新鲜度。可加 `--at-ns`
在同一份冻结队列上重现截止时间，不支持用后来追加的队列还原先前快照。归档时一起保存 raw、approvals、baselines、摘要和执行代码。保留期限按最后回执或原计划日期计算，工具不自动删除。

- 首次、最终成功率均以应跑时点为分母。逾期补跑不能抹去漏跑。可比率按已到期且新鲜通过的必测项除以冻结必测项，零分母留空。失败演练建议另建计划，查 `per_plan`，不能把混合总计当成线上可用率。
- 排队累计每个新执行组从入队到预检结束，未启动的组计到拒绝。墙钟累计触发至终态，包含排队，不含重试之间的等待。卡时累计确认独占区间，存在未知区间时总值为空。原件、控制记录、报告分区，存储按逻辑文件字节数计算。
- 变更诊断基线先核对提案内容和文件 SHA-256。执行
  `ctl baseline --queue "$QUEUE" --proposal "$PROPOSAL" --sha256 "$DIGEST" --operator "$OPERATOR" --reason "$REASON"`。首代提案为
  `{"action":"initialize","previous":null,"plan":"PIN","index":0,"old":null,"new":"full:A","threshold":0.1}`，替换
  PIN 为实际摘要。
- 后续将 `previous` 设为上一回执返回的 head。`replace` 要求同一已通过时点内两版均在上一代生效后完成，旧、新名分别写入 old、new，契约和输入一致。`rollback`
  恢复上一代，plan、index、old、new 都写 null，沿用目标阈值。每次追加一代。过期目标需要重新采集。
- 每代按时间显示新鲜可比的 P50，双向变化与延迟升高分开标注。首次越界区间只缩小排查范围。图中无后续观测时不推断稳定性。
