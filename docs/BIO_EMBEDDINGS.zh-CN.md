# 公开文本嵌入评测

客户端只依赖普通 CPU 和 Python 3.10 以上。联网采集另装 HTTPX。复核、冻结和空载自检仅用基础包。没有服务也可以从仓库根目录验证整个协议。

```sh
python -m venv /tmp/emb-client
. /tmp/emb-client/bin/activate
python -m pip install . 'httpx>=0.28.1,<0.30'
OUT=$(mktemp -d)
python -IBS tests/bio_embeddings_faults.py "$OUT/controlled" "$VIRTUAL_ENV/bin/python" > "$OUT/receipt.json"
cat "$OUT/controlled/summary.md"
```

该命令只访问临时回环 HTTP 替身，拒绝、超时和故意缺证都是预期结果。CI 另用独立脚本核对原件和报告。

## 接入获准的真实服务

以下最小例子使用普通英文。取消、重试、采样、迟发与停止条件都在冻结前确定。先确认地址、凭据和负载已获授权，且允许保留向量。按实际端点修改公开模型名、维数和预算。没有独立参考时保留
`null`，该响应的质量保持未知。

```json
{
  "schema": "bio.embedding-input.v1",
  "kind": "service",
  "model": "public-name",
  "dimensions": 384,
  "reference_sha256": null,
  "min_cosine": 0.99,
  "limits": {
    "window_ms": 2000,
    "drain_ms": 500,
    "timeout_ms": 1500,
    "warmup": 1,
    "max_attempts": 1,
    "backoff_ms": 100,
    "concurrency": 1,
    "max_lag_ms": 100,
    "sample_ms": 20,
    "stop_errors": 1
  },
  "cases": [
    {"group": 1, "input": "A train crosses a bridge.", "arrival_ms": 0, "due_ms": 1500}
  ]
}
```

保存为 `input.json`，从安全渠道设置 API 根地址 `ENDPOINT`（含 `/v1`）和凭据变量 `CLIENT_KEY`。禁止将密钥放入
URL、参数或计划。每次运行选择全新的输出目录。提前另存冻结摘要和每次输出的 `seal_sha256`。

```sh
FROZEN=$(bio-benchmark embeddings freeze input.json)
bio-benchmark embeddings idle input.json --sha256 "$FROZEN" --observe --output "$OUT/idle"
bio-benchmark embeddings run input.json --sha256 "$FROZEN" --base-url "$ENDPOINT" \
  --key-env CLIENT_KEY --output "$OUT/off" > "$OUT/off.json"
SEAL=$(python -c 'import json, sys; print(json.load(sys.stdin)["seal_sha256"])' < "$OUT/off.json")
bio-benchmark embeddings verify "$OUT/off" --sha256 "$SEAL"
python -IBS tests/bio_embeddings_review.py "$OUT/off" "$SEAL" --input input.json
```

将同一份冻结计划分别加上、去掉 `--observe` 运行空载和服务两组对照。该开关只启用事件循环采样。空载只统计唤醒偏差，不生成虚拟发送。命令退出 0 表示处理完成，退出 2
表示输入、封存或运行条件不满足。成功处理仍可能未交齐。

## 冻结和计量约定

- 按输入数组顺序给结果编号，组号为正整数。组和时限只供本地使用。每项一次单文本 POST 到 `/embeddings`，请求只包含 `model`、`input` 和
  `encoding_format=float`。远端强制 HTTPS。明文仅接受数字回环地址。禁用环境代理、重定向、连接复用及传输层重试。
- 参考向量在独立来源生成，登记来源清单的 SHA-256，并在每项填入 `reference` 数组。登记人负责证明独立性。实测后才选择判据会破坏冻结。严格检查成功响应的模型、单项、索引
  0、类型、维度、非零范数与有限值。只允许标准列表、嵌入和可选的用量字段。未知扩展不自动放行。以余弦相似度大于等于阈值为合格。错位向量、缺参考、未授权字段分别判定。
- 每轮最多 1024 项，总维数上限 1048576。预热按首项串行执行，协议失败即停止发压。窗口按毫秒左闭右开，期限不得晚于窗口终点。开放到达，不等前一请求。并发满时记未发。最多发送
  `warmup + 项数 × max_attempts` 次。仅允许 429、503 依照计划退避后追加一次，沿用原截止点。累计失败达到 `stop_errors`
  后禁止新增发送，保留所有计划项。传输失败、异常响应和取消计入停止条件，离线质量判定另计。
- 超时从单次调度开始，`cancel_ms` 为可选的窗口相对取消时刻。超时、取消和排空截止取最早者。三者都不改变交付期限。客户端断开不能证明宿主完成回收。窗口后收齐单列，不能补入准时结果。
- 以同一客户端单调时钟记录纳秒。预热自有原点，正式窗口从零开始。发送取 HTTP/1.1
  首部开始写出事件，首响应取响应头可用时刻，收齐取完整响应体读完时刻。发送只证明客户端开始写入。无发送证据不造尝试。时间分布按每项首次发出和首次完整合规响应，发送至收齐取该响应对应的尝试。最近秩分位数同时列样本数和全部计划数。
- `diagnostics.json` 记录实际预热、窗口、排空、清理，唤醒和采样偏差、漏发原因及重试总数。任一首次发送偏差超限或有漏发就降为
  `diagnostic_only`。结合空载与观测开关检查干扰。小样本分位数仅供诊断。
- `workload.json` 保留冻结摘要所覆盖的数据，`capture.json`
  按清单位置和尝试顺序留存脱敏原件。仅保留必要摘要、状态、时刻和合规向量。摘要和向量仍可能暴露输入信息，只能用于授权普通文本。不要归档私有输入。封存只能证明相对可信摘要的完整性。`kind`
  由调用方声明，真实验收还需单列版本、授权、部署和实载证据。
- `scores.json` 保留逐次相似度。`plan.json` 与 `events.json`
  直接接入[唯一交付核算入口](BIO_DELIVERY.zh-CN.md)，`report.json` 和 `summary.md`
  给出逐项结论。独立复核脚本不用产品代码，以十进制高精度重算相似度，容许数值差异
  1e-12，逐项状态、计数、分位数必须完全相等。缺少内部事件时仍可离线复算。没有资源、对照和发行证据时不推断成本、收益或发行资格。
