# 跨版本选测预览和配对统计

`bio-benchmark trial plan` 和 `verify` 在离线模式下读取两个 Scientist
提交。需要采集时，使用[独立启动与续跑](BIO_TRIAL_CAPTURE.zh-CN.md)中的 `trial collect`。原来的 `estimate`
仅复算摘要，复核已有的五项实验请走[旧协议](BIO_PAIRED.zh-CN.md)。

## 生成计划

以下最小清单适用于 Scientist #139。共享入口的变更要求全选，测试文件也要声明。示例的 8 对和 5% 界限仅供演算。将 `SCIENTIST`
指向含这两个提交的本地仓库，在新目录执行以下命令生成 `change.json`。

```bash
base=$(git -C "$SCIENTIST" rev-parse --verify '34f10f560fb3^{commit}') || exit 1
head=$(git -C "$SCIENTIST" rev-parse --verify 'fdefe91ff458^{commit}') || exit 1
cat > change.json <<JSON
{
  "schema": "bio.trial.v2",
  "purpose": "impact_only",
  "base": "$base",
  "head": "$head",
  "intent": "核对共享准入入口影响范围",
  "pairs": 8,
  "seed": 4071,
  "metric": "p50_ms",
  "gain": 0.05,
  "regression": 0.05,
  "changes": {
    "runtime/admission.py": {
      "kind": "runtime",
      "reason": "共享运行时入口",
      "affects": ["*"]
    },
    "tests/unit/test_native_admission.py": {
      "kind": "test",
      "reason": "配套测试",
      "affects": []
    }
  }
}
JSON
```

使用全新输出目录生成预览。

```bash
bio-benchmark trial plan --scientist "$SCIENTIST" --spec change.json --output preview
cat preview/preview.md
cat preview/plan.sha256
```

计划同时记录完整差异、每个用例的选择理由、未选项、注册表与套件摘要、预算、随机顺序、阈值和成本。传入 `--history quality.json` 可用
[R1 历史报告](BIO_QUALITY.zh-CN.md)估计稳态窗口之和。匹配分组、父套件摘要、模型配置、任务和用例，取各项历史总窗口除以启动次数的最大值。缺一项即返回空值并列出缺项。估计不含启动、预热、A/A
和预跑，实际占卡时长需要另测。

## 声明角色和前置条件

- `impact_only` 仅核对影响，所有受影响项列为保护项。做统计需要 `preview`，指定一个受影响的 `primary`、不受影响的 `controls` 列表和 `guards`
  列表。主项以外的所有受影响项必须列入保护，控制项可以兼任保护。
- `affects` 接受 `组/用例`、`组/*` 或 `*`。影响边由清单提供，需要复核共享路径。文件改名时使用新路径作键，另记 `old`
  旧路径。测试和文档保留空列表。未知文件、评测器、基准输入和安装清单变更需单独评审。
- 通过 `requires` 声明从用例到前置用例列表的映射，顺序遵循原测试矩阵。名称含 `_after_` 的用例自动保留同一套件、同一配置的前序用例。带 `pairing`
  的套件整体保留。仅作为前置的项目不计目标覆盖，不产生独立结论。
- `pairs` 为 2 到 10000 范围内的偶数。按种子在每两对中平衡 AB 和 BA。`gain` 与 `regression` 是 0 到 1 之间的比例，不含
  1。预览记录这些值，不据此放行。

## 独立校验

将第一次得到的摘要单独保管。摘要按 JSON 对象排序、紧凑编码计算，直接对缩进后的文件运行 sha256sum 会得到不同结果。令 `PIN`
为先前保存的值。若生成时带有历史报告，校验时必须提供相同文件。

```bash
bio-benchmark trial verify --scientist "$SCIENTIST" --spec change.json \
  --output preview --sha256 "$PIN"
```

可同时提供 `--arm-a` 和 `--arm-b` 两个独立目录，每个目录下按 `scientist/`、`core/`、`plugin/` 放置源码、vLLM
和插件。逐文件核对变更内容和预期缺失路径。核对不覆盖编译产物、整个环境、实际导入和运行时分支。所有返回均保持 `device_authorized=false`。

## 复算已归一化的启动摘要

```bash
bio-benchmark trial estimate --plan preview/plan.json --sha256 "$PIN" \
  --observations starts.json --output estimates
```

仅适用于声明实验角色的计划。输入为 `bio.trial.starts.v2`，顶层还要提供 `plan_sha256` 和按原顺序排列的 `pairs`。完整可运行的构造示例见
[observations](../tests/test_bio_trial.py)。

1. 每一对包含从 0 开始的 `pair`、`order` 和 `arms`，后者以 A、B 为键。
1. 每侧提交 `revision`、唯一的 `start_id`、`status` 和 `items`。失败、缺对和重用启动均拒绝估计，应保留原始失败材料。
1. 每项按原顺序提供 `id`、`case_sha256`、`input_sha256`、`timing_scope`、含正整数 `jobs` 的
   `work`、`reference`、`validity` 和同名主指标。所有前置项也要校验。摘要无法证明原件真实性或独立启动，仍需采集端证据。
1. `estimates.json` 保留每对值。以配对为单位，对 B/A 取几何平均。延迟 `p50_ms` 改善率为 1 − B/A，吞吐 `raw_jobs_s` 或
   `effective_jobs_s` 为 B/A − 1。按 AB 和 BA 分层重采样 10000 次，给出逐项双侧 95% 百分位区间。每层不足两对时不报区间。质量未知的有效吞吐须填
   null，明确无效或未定义时填 0，存在空值或零产出时不计算倍率。

通过 `estimate` 生成的统计标注 `exploratory_only`、`calibration=not_verified` 与
`recommend=false`。请勿把预热请求当成独立样本，或用旧实验的 A/A 支撑新候选。
