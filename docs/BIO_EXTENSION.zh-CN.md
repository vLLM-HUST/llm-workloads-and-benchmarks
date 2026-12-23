# 版本覆盖、文本读出与双路服务复核

从已有档案复核时直接进入[重建](#%E9%87%8D%E5%BB%BA)。用新数据接入既有文本任务时从模板开始。更换模型、接口、参考或读出需要新适配器及独立验收。该版本的候选报告限定为一份承诺、两次文本登记和两条
HTTP 路径。它只评价证据，不执行发布。

## 接入一次配置

使用[测量环境](BIO_MEASURE.zh-CN.md)中的两版工作区和已安装的设备解释器。令 `X` 为工作区根目录，`I` 为具备只读原始资产和原作者代码的 Scientist 检出，`M`
为干净的 Benchmark 检出。保持网络离线，事先核准原始权重、源码、许可证和输入。

```bash
export PYTHONPATH="$M/src:$I" HF_HUB_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
bench_ext() { "$X/device/bin/python" -m vllm_hust_benchmark.bio extension "$@"; }
bench_ext template > task.json
bench_ext prepare --scientist "$I" --task task.json --workspace "$X"
```

在 prepare 前只修改 name、data、cases 和 http。两组输入均以第一句为查询，后续 2 至 7 句是互异文档，其中刚好一句与查询相同。HTTP
各用一条短和长文本。配置只接受中性合成工程样本，精度、参考和界限固定。对照、首次调用、预热和五次稳态分别保存。每个成功调用都核对张量、温度、范数和余弦，离线另核对点积和首位排序。这只能验证读出契约。下游质量需要另一份独立留出集。

准备步骤核验作者源码、原始文件及 633 个转换张量，把只读视图和 CPU FP32 参考放在
`$X/text/<name>`。不覆盖既有目录。用[值班手册](BIO_CONTINUOUS.zh-CN.md)注册 periodic 计划。在 rotation 内填入一组
`["text:B:document_match","text:A:document_match"]`，改名后同步更新两项。每项按修订和名称绑定资产、配置和参考摘要。独立注册第二份配置为
`["text:B:document_recheck"]`。核对两个批准摘要后启动 watch。失败先确认子进程和设备已清理，再用 dispatch --resume，保留前次记录。用
`bench_ext offline --run "$JOB/evidence"` 核查单个成功作业。

## 两路服务

使用与候选一致的隔离环境和空闲设备。先执行一次 freeze，核对路径、版本、模型和协议，再把返回的摘要作为 PIN。第二路使用独立的新目录及摘要，依次运行。GEN_FIXTURE
指向已验收的固定生成校验文件。采集期间持有设备锁，进程异常退出后先人工核对设备和残留进程。输出含输入和响应原件，限用于已许可的回归样例。

```bash
bench_ext freeze --route /embed --assets "$X/text/document_match" --model "$X/text/document_match/view" --output embed-plan.json
bench_ext freeze --route /generate --assets "$GEN_FIXTURE" --model "$GEN_MODEL" --output generate-plan.json
bench_ext capture --plan "$PLAN" --pin "$PIN" --operator "$OPERATOR" --reason "$REASON" --output "$NEW_RUN"
bench_ext replay --run "$NEW_RUN" --pin "$PIN" --sha256 "$SEAL"
```

- 每路独立 19 窗口。先预热 4 次，1 到 6 请求/秒升降两轮，每档 12 秒。1 到 4 为必测目标，5 和 6 为边界诊断。两轮连续通过的最高档只描述这次扫描。
- 短长输入各自 2 请求/秒运行 20 秒，再交替混合 4 请求/秒运行 40 秒。按组观察等待、拒绝、尾延迟与饥饿。等待从入队至接纳或取得模型锁，达到 1500 ms 记一次饥饿。入口并发上限
  8，突发 20 并发，排空后在原进程复测 2 请求/秒 15 秒。
- 最后 4 请求/秒持续 300 秒。每分钟 P95 极差除以中位数超过 25% 即需复核，只安排一次。P99 至少需要 100 次成功和 30
  秒。分位数采用最近秩。非流式客户端读取完整响应为完成事件，按计划到达起算。迟发超过 50 ms 或漏发使该档测量失效。成功但无效的请求仍计入客户端延迟。达标吞吐只计窗内、质量合格且不超过 1500
  ms 的完成项。排空和窗口内结算分列。不同任务的向量和生成 token 分开报告。
- 服务分时运行，未验证同驻、真实用户流量、跨版本显著性或服务资源非劣。运行传感器记录环境状态，不能据此补齐显存峰值。

## 重建

归档根目录由 contracts、queue、services 组成。contracts/version.json
绑定首轮候选回执、两版覆盖快照、任务与参考摘要、场景、时间界限和候选版本。保留离线注册的 offline.json、onboarding.json 和两路的
NAME-plan.json、NAME-pin.json。queue 保留注册、批准及全部尝试，services 下按 embed、generate 存放各自的封存输出。旧版 service
capacity 用旧版 service verify 回放，单独归档。

```bash
bio-benchmark extension coverage --root "$ROOT/contracts" --sha256 "$VERSION_PIN"
bio-benchmark extension inventory --root "$ROOT" --sha256 "$VERSION_PIN"
bio-benchmark extension report --root "$ROOT" --sha256 "$INPUTS_PIN" --output view
python3 -I -S scripts/audit_bio_extension.py "$ROOT" view/version.json --sha256 "$INPUTS_PIN"
bio-benchmark extension report --root "$ROOT" --sha256 "$INPUTS_PIN" --output current --require-eligible
```

inventory 仅在封存时执行一次。保管可信的 VERSION_PIN、inputs.json 摘要 INPUTS_PIN
与交付包外部校验值。复核时只读原件，使用未占用的输出目录。冻结时刻用于历史重建。严格模式固定取当前时间并核验 24 小时时效，禁止回拨。命令成功返回 0，严格模式有阻塞或待核返回
1，输入无效或执行失败返回 2。流程只接受严格模式返回 0。独立审计脚本针对本次冻结的双路径和首次验收约束。

先读 index.html 中的分项结论，再按 commitments.csv 的 evidence 及 version.json 的 path 回到原件。coverage.csv
保存历史任务状态和未测原因。新增检索读出不改变 74 项历史分母。离线只报告各自稳态中位数。通过配置接入其他样本不会自动扩大本版承诺，修改承诺需在采集前重审范围和参考。
