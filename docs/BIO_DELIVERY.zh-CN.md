# BioVLLM 离线交付核算 v1

`bio-benchmark delivery` 从调用方核对一份冻结清单。输入仅含脱敏的结构化测量、独立判定和可选资源记录。支持 Python 3.10 及以上，运行只用标准库，无需
Scientist 源码、设备、网络或运行中的服务。

## 用两个普通文本结果试跑

在仓库根目录执行。也可先安装基础 wheel，把下面的 `python -m vllm_hust_benchmark.bio` 换成 `bio-benchmark`。

```sh
export PYTHONPATH=src
demo=tests/fixtures/bio_delivery
work=$(mktemp -d)
python -m vllm_hust_benchmark.bio delivery freeze "$demo/plan.json"
python -m vllm_hust_benchmark.bio delivery evaluate "$demo/plan.json" "$demo/events.json" \
  --output "$work/run" > "$work/receipt.json"
cat "$work/run/summary.md"
seal=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["seal_sha256"])' "$work/receipt.json")
python -m vllm_hust_benchmark.bio delivery verify "$work/run" --sha256 "$seal"
```

[清单](../tests/fixtures/bio_delivery/plan.json)要求同一组的两项结果都在 10
以内交付。[观测](../tests/fixtures/bio_delivery/events.json)给出一次请求的两个结果，分别在 8 和 10 收齐。应看到合格 2、准时 2、交齐
1/1，完成时刻 10。未提供设备区间，总量未知。复核回执为 `"replay": "identical"`。本例完全合成。

## 替换成自己的观测

1. 在收集结果前写好 UTF-8 清单，用 `freeze` 校验并将打印的 SHA-256 单独留存。此命令只读。把摘要写入观测的
   `plan_sha256`。事后改动原清单的任何字节都会使旧观测失配。
1. 按每次尝试记录返回字段名和时间。独立评分器按清单中登记的判据，逐尝试提供质量行。不能把 HTTP 成功、服务自报或输出摘要直接当作合格。没有独立结论就省略质量行。
1. 用 `evaluate` 写到新目录。先看 `counts` 和 `groups`，再到 `results[].attempts` 查看失败、重复、违规和证据缺口。按标识的 ASCII
   字典序分别从 1 编号，`g/r/a/q/d` 依次代表组、结果、尝试、请求、设备。只在本次归档内按编号回查。
1. 把运行目录和由可信途径保存的回执交给复核者。用同版工具执行 `verify`，核对原件、报告的字节数和摘要，重新计算并逐字节比较两份报告。要另存分析，用归档内的两份输入再执行一次
   `evaluate`，指定不同的新目录。

普通文本示例中的独立判据是逐字相等。在同一目录用下列代码复查样例质量，实际使用时由独立来源提供预先登记的参考和观测。只把判定写入质量表，原文留在获准的环境。

```python
import json
from pathlib import Path

fixture = Path("tests/fixtures/bio_delivery")
events = json.loads((fixture / "events.json").read_bytes())
reference = {"alpha": "blue", "beta": "green"}
observed = {"a1": "blue", "b1": "green"}
quality = [
    dict(
        attempt=a["attempt"],
        criterion="exact-v1",
        verdict="pass" if observed[a["attempt"]] == reference[a["result"]] else "fail",
    )
    for a in events["attempts"]
]
assert quality == events["quality"]
```

## 记录和判定约定

| 记录                          | 字段与约束                                                                                                                                                                                                                       |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 清单 `bio.delivery-plan.v1`   | `schema`、`unit` 和 `manifest`。每项有 `group`、全局唯一 `result`、`arrival`、`due` 和非空 `fields`。字段既必需又限定授权。可选 `criterion` 指向已冻结的独立规则，缺少时不能签发合格。                                           |
| 观测 `bio.delivery-events.v1` | `schema`、`plan_sha256`、`attempts`，可选 `quality` 与 `allocations`。一次文件覆盖一份清单。禁止额外键、重复 JSON 键、重复 ID 和未登记结果。                                                                                     |
| 尝试                          | 每行一个结果，含唯一 `attempt`、`result`、实际 `fields` 和 `outcome`。可用 `request` 关联一个请求内的多个结果，同请求同结果只能出现一次，已知实发时刻须一致。重试用新的请求与尝试 ID，原结果、原时限不变。                       |
| 时钟                          | 单一逻辑时钟，单位 `tick`、`ns` 或 `ms`。时刻为非负 63 位整数，按计划到达、可选实发 `sent`、可选首响应 `first`、终止 `end` 排序，允许相等。不得传入未对齐的跨主机时刻。                                                          |
| 终态                          | `delivered` 收齐，`failed/timeout/rejected/cancelled` 表示相应的已知终态，均需要 `end`。未发 `not_sent` 没有时间、请求或字段值。缺终态（缺键、null 或 `unfinished`）保留缺口，不允许编造结束时间。完全没有观测则记 `no_record`。 |
| 独立质量                      | 仅已收齐的尝试可提供一条 `attempt/criterion/verdict`，判据须匹配，值为 `pass/fail/unknown`。缺判定和已知不合格分别记为 `quality_unknown`、`quality_failed`。                                                                     |
| 资源                          | 每段 `device/begin/release` 满足开始早于释放。按设备取左闭右开区间并集，再跨设备求和，包含等待、失败和清理。无区间时未知，缺释放时只累计闭合段，完整总量为 null。                                                                |

- 同一物理请求的已知发送时刻必须不早于任一成员到达，也不能晚于任一已知首响应或终态。全体缺实发时仍要求约束存在交集。该检查不回填任何时间，缺失实发的成员不参加实发相关分位数。
- 先按清单逐项查观测。任何一次返回未授权字段都使该结果失格。缺必需字段只影响当次。通过字段和质量检查的交付取最早结束时刻，同刻按尝试 ID 升序取首条。最终合格与准时合格分别计数，恰在截止点有效。
- 整组完成时刻取各项首次合格时刻的最大值。逐项满足自身期限才算准时。已知不达标优先于组内未知。迟到前若存在可能按时但缺证的交付，保留未知。仅计已证实交齐组，分母始终包含全部登记组，空清单比率为
  null。未发占一行观测，不计实际尝试。
- 三个时延分布以结果为单位。计划至实发取首次可见实发，实发至收齐取首份收齐响应自身的实发，计划至收齐含之前的失败和等待。时延包括迟到及未通过质量的响应，缺时间不补零。各自列样本数、完整计划数及最近秩
  P95/P99，另列无完整响应数。

## 证据和退出码

`plan.json` 与 `events.json` 保持原字节。只允许已脱敏的标识和字段名（以字母或数字开头的 1–64 个 ASCII
字母、数字、点、下划线或连字符）。不要输入令牌、鉴权头、真实身份、个人路径或原始正文。报告使用内部编号。原件仍应按原授权保管。

`report.json` 为 `bio.delivery-report.v1`，`summary.md` 为摘要，`seal.json` 为四份文件的完整性清单。退出 0
表示处理完成，业务结论见报告。输入、时间、输出位置或归档不合法时以 2
退出。完整性检查依赖独立留存的摘要，无法鉴定数据来源、证明质量判据可信或证明区间记录齐全。本阶段不作跨部署对比、性能收益或发行决定。

## 开发者复核

基础 wheel 安装后运行 `python -IBS tests/bio_delivery_review.py "$work/review"`。脚本用独立进程输入纯观测，期望值只用于核对，另用
SQLite 与离散时间枚举计算小型合成样例。逐例保存正序与倒序归档、命令回执和 `comparison.json`。开发环境可用
`python -m pytest -q tests/test_bio_delivery.py` 运行反例，需仓库测试依赖。

### 共享请求与未完成成员

同一物理请求的所有成员跨组共享发送约束。已知实发须一致且落在最晚到达和最早可见首响应或结束之间。缺实发时，最晚到达是发送下界。未终止成员自身的首响应还可进一步提高其交付下界。下界严格晚于本项期限时，这次尝试已不可能准时；相等仍有可能。保留
`missing_terminal`，其他尝试分别判定。上述推理不补写每行时间，不增加时延样本，不改变预登记分母。
