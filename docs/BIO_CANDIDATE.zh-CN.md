# 候选版本判定与复查

先用 `bio-benchmark candidate` 核对来源和时效，再用 `bio-benchmark decide` 生成报告。判定命令本身也会重做来源校验。两者均在 CPU
上运行，均不会自动合并或发布。旧版包继续使用 `bio-benchmark service rebuild`。

## 一次历史复查

先从独立保存的验收记录取得评估文件摘要和封存的 R2 包。R2 变量指向含 R2-receipt.json 的解包目录。输出须是输入之外尚未创建的路径。

```bash
bio-benchmark candidate "$R2" --request request.json --historical
bio-benchmark decide "$R2" --policy rules.json --sha256 "$RULES_SHA256" \
    --historical --strict --output review
```

- `candidate` 的 0 表示来源一致，1 表示绑定失败。对不属于本请求的观测隐藏性能数据。
- `decide` 生成 index.html、decision.json、rules.json 和可定位请求的正式启动原件。严格模式下两个建议均为 eligible 才返回 0，review 或
  blocked 返回 1。非严格模式的 0 仅表示报告生成成功。参数、格式、输出目录等错误返回 2，不生成新报告。
- 历史回放固定在 R2 复核时刻。新请求去掉 `--historical`，从最后正式对结束时刻到当前时钟重算时效。未来时间、已过期或错绑会阻塞。没有事先登记时效的历史实验只能复核。
- 首屏给出合入、发布和主项效应。先点改善最小项或候选最慢请求，再点启动原件。events 下标从 0 起算。缺件、身份错误和命令另有直达入口。真实报告的重建命令假设当前目录是报告目录，且已设置
  R2。
- 完整复查需独立运行 `scripts/audit_bio_trial.py` 对原始时钟、输出及参考重算。日常判定信任外部固定的复核回执。切勿从待核目录重新签发自己的信任摘要。

## 采集前登记

在 trial 实验 spec 中增加 gate。以下仅演示字段，示例阈值不适用于未登记的历史实验。quality
的键使用完整分组和用例名。计划生成时校验键、承诺、时效和服务版本，再由计划和采集协议摘要锁定。

```json
{
  "gate": {
    "max_age_seconds": 86400,
    "policy": {
      "intent": "performance",
      "quality": {"group/case": ["validity", "downstream"]},
      "budgets": [{"metric": "peak_allocated_bytes", "max_bytes": 536870912, "max_growth": 0.05}],
      "release": {"promise": "noninferiority", "services": []}
    }
  }
}
```

完成采集与独立复核后准备 request.json。base 与 candidate 为 40 位提交号，protocol 为冻结协议的规范化 SHA-256，receipt_sha256
为外部保存的回执文件摘要。max_age_seconds 须与预登记一致。评估文件 rules.json 有且只有三个键。

- schema 固定为 bio.decision.v2。
- request 为上述请求对象。
- policy 与登记对象完全相同。由评估方固定整个 rules.json 的文件 SHA-256。

旧计划未登记 gate 时，只能使用 performance、空 quality、空 budgets 与 null release
的观察策略。禁止事后改变实验目的或添加发布承诺。合入至少待核，缺发布承诺直接阻塞发布。

## 判定口径

- 时延改善为 1−B/A，吞吐改善为 B/A−1。每个启动对先求对数比，在 AB 和 BA 内分层重采样 10,000 次。零产出或未知分母保留绝对值，不计算相对收益。A 和 B
  的展示中位数不能用来还原配对效应。
- 区间下界达到负退化门槛即非劣，上界严格低于负门槛则确认越线。下界严格超过收益门槛才证明收益，上界未超过门槛则确认未达。其他情形待核。未舍入值参与比较。
- performance 合入与 gain 发布分别要求主项收益。functional 与 noninferiority 只要求保护条件成立。两者都要过相应质量和资源门槛。全部原因保留，优先级为
  blocked、review、eligible。info 仅披露缺口。
- 参考失败、无效输出、必需 validity 或下游 downstream 缺证、必需 score
  未定义都会阻塞。数值参考一致不能证明任务有效。未知且未硬性要求的有效性进入复核。只有质量和校准允许时才确认主项收益。
- 支持 worker 的 peak_allocated_bytes、peak_reserved_bytes、边界 rss_bytes 和独立外测
  device_peak_bytes。max_bytes 是 B 的绝对上限，max_growth 比较同一范围内两版最大值的相对差。可指定 case，外测设备峰值仅按整臂测量且需
  sample_interval_ms。缺必需读数和 OOM 阻塞。设备峰值不从进程累加。旧实验的稳态增长配置不能充当绝对上限。
- 服务目标含 service、grid、repeats、required。service 按
  route、model、scenario、mode、revision、load、slo_ms、seconds 完整匹配。mode 取 capacity。记录由独立复核方纳入回执文件清单的
  services.json 数组，逐条含 service、rate、从零起的
  repeat、valid_load、qualified、client_p95_ms。连续承诺需列全档位。只测固定目标时仅列目标档。缺档、负载失真与目标未达分列。服务判断仅作用于发布。
- `--synthetic` 限于带摘要的 bio.gate.fixture.v2 测试向量。允许显式区间测试，只产生 synthetic 结果。D1 使用封存包副本做故障注入，D2 至 D20
  的结果不得计入真机覆盖。运行 `python scripts/audit_bio_gate.py --help` 查看离线复查参数。
