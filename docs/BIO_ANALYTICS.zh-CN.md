# 单卡离线性能分析协议

核心集保留五项原始协议。扩展集 analytics 增加 scGPT 混合输入及 HyenaDNA
混合长输入、长后短恢复，两项历史前置调用单列。校准、规模扫描与核心集分开封存。使用同一台空闲设备，单次只运行一个引擎。正式运行前保存计划与源文件指纹，每次新建目录。出现错误时保留部分记录并退出，未完成的启动不可挑选纳入统计。

## 稳定性

单版本配对，4 对独立进程，AB、BA 交替。A 和 B 是同一组源码和权重的标签。每次启动按短、长、混合四条的顺序调用 ESM2。每例首调 1 次、预热 2 次、完整采集和轻量采集各 10
次。每一对内采集顺序一致，相邻对换序，后两对反向平衡。完整采集每次调用前后同步读取工作进程内存，轻量采集只在区块两端采样。两种都保留全部输出，调用计时从已准备输入开始到输出返回
CPU。另记输入适配时间和含采集、记录开销的区块耗时。先后顺序可能影响两种采集的比值。

主分析使用完整采集，每次启动取中位数，按启动对计算 A/B，保留一对内第一位/第二位、按逻辑顺序分组和逐对值。按整对带放回抽样 20000 次，种子 1729，计算几何平均的 95%
百分位区间。同时给出配对对数比标准差。给定该噪声、双侧 5% 显著性水平和 80% 功效，报告正态近似下 8 对和 16 对所需的最小延迟降幅
1-exp(-(1.960+0.842)×s/√n)。它仅用于规划，样本很小，不能保证检测能力。若区间未完全落在 [0.95,1.05]、顺序分组在 1 的两侧且两组相差超过 5 个百分点，或估计的
8 对可检测降幅超过 5%，标注需增加预算或排查漂移。原始实验判据不变。

分别报告首次调用、前两次预热及稳态首尾窗口。读取设备温度、AI Core 当前频率、利用率、主机负载。保留时间戳和错误码。统计对比仅表示关联，不能由主机时钟推断内核或传输耗时。

## 规模和边界

对 ESM2 编码和 ProGen2 固定 8 步调用分别做 3 次独立启动，每档首调 1 次、预热 2 次、稳态 5 次。短、中、长、最接近上下文上限的合法输入固定为 32、128、512
和当前最大输入。基于同一注册输入的切片，比较等长 2、4 条与混合 4
条的批量调用和逐条对照。重复输入的构造负载不代表用户分布。每个启动轮换档位顺序，测量按独立启动汇总。给出逐启动中位数、窗口吞吐、有效输入量、按最长输入补齐的理论空位、输出量、工作进程峰值内存及
RSS。理论空位不能当作实际执行的填充计算。

每次启动探测首个超长请求和超出所选批量契约的首次拒绝，记录拒绝层次并在同一进程复测有效请求。只声明当前协议的容量边界。没有触发设备内存不足时，物理内存极限保持未知。每次调用必须通过注册参考，缺失或不匹配阻断汇总。

## 使用方式

沿用单版本部署，设置 `BENCHMARK_SCIENTIST_ROOT`、独立环境和固定资产。请在空闲的单卡 Ascend 主机上串行运行，确保系统能加载
libdcmi.so。以下每个输出目录必须是新路径。设备运行将读取本机模型和原始参考实现。history 和 replay 在 CPU 上复核旧记录，并要求安装相应的离线依赖。

```bash
bio-benchmark study stability --experiment "$OUT/aa"
bio-benchmark list cases --suite analytics
bio-benchmark preflight --suite analytics --check-assets
bio-benchmark run --suite analytics --output "$OUT/analytics"
bio-benchmark study scale --experiment "$OUT/scale"
bio-benchmark study replay --experiment "$OUT/scale" --destination "$OUT/recomputed"
bio-benchmark history --scientist-root "$BENCHMARK_SCIENTIST_ROOT" \
  --archives "$ARCHIVES" --destination "$OUT/history" --pilots "$PILOTS"
```

如同一版五项核心集已全量复验，可用 `--suite analytics --group cells --group hyenadna_pooling`
单独测量扩展组。需在合并报告中列出各自的真实提交和覆盖范围。不得把两个版本拼成同一轮实验。

`matrix.json` 提供逐项统计，`summary.json` 含分次启动统计、指向原始记录的相对路径和摘要。实验目录下的 `sealed.json`
给出文件摘要，交付时应另外保存其可信摘要。复算时检查冻结配置、来源、请求次序、时钟、工作量、拒绝后恢复、输出和数值参考。缺少任何一对都会阻断发布。历史迁移限定在矩阵登记的正式档案。其他试跑、失败和未完成的记录另存，不用通过档案估算成功率。

## 用平台命令生成报告与交付包

`bio-benchmark analytics` 是离线分析入口。`build` 读取封存记录和原始张量并重新计算。`render` 只读取已有矩阵来刷新视图。`verify`
复核交接内容。`controls` 在临时副本上验证拒绝逻辑。各命令使用新输出目录，失败时不会发布半成品。下列命令在已配置的 Bio 环境中执行，提前设置
`BENCHMARK_SCIENTIST_ROOT` 和 `OUT` 的绝对路径。设备采集仍需要带 Git 版本的干净源码、注册资产与相应 Ascend 环境。复算评测张量需要与测量兼容的
Scientist、注册参考、固定数据和 Python 依赖。

### 最小用法

已有正式 `run` 结果时，一条命令即可生成报告。支持整个套件、单组和经选择器生成的子集。目录可以改名。传入分组执行的输出根目录，保留原始计划和全部尝试。默认不要求同目录下另有校准、扫描或历史库。

```bash
bio-benchmark analytics build --campaign "$OUT/core" --output "$OUT/report"
bio-benchmark analytics render --matrix "$OUT/report/matrix.json" --output "$OUT/views"
```

成功后打开 `dashboard.html`，或查看 `report.md` 和 `matrix.json`。有对应输入时输出 `costs.json`、`study-<标签>.json` 与
`history.json`。用例使用组、发布物、任务和用例名联合定位。原生时钟、总窗口、有效工作量、返回张量体积和工作进程内存分别计算。只对有原始输入起点的记录输出准备时间和完整窗口。恢复倍率只使用同一进程、输入和工作量相符的前后记录。短窗口内没有设备采样时显示缺测。

### 可选的实机采集

```bash
bio-benchmark run --suite analytics --telemetry --output "$OUT/measured"
bio-benchmark study stability --experiment "$OUT/ordinary"
bio-benchmark study stability --cpus auto --experiment "$OUT/local"
bio-benchmark study scale --experiment "$OUT/grid"
```

- `--telemetry` 在新运行时冻结。各组的原生测量和独立校验仍按原协议执行。采样器记录在尝试目录，独立于原生输出，续跑时读取最初生成该原件的尝试。若已启用内置采集，不能用外部日志覆盖它。
- `study` 的 `--cpus auto` 读取单卡设备号，取 `npu-smi info -t topo` 中相应 CPU 集合与当前进程允许集合的交集，也可以指定主机允许的 Linux
  CPU 列表。仅对本次启动的子进程执行 `taskset`，不修改主机配置。复算核对 PID、启动时钟与调用期间主线程的 CPU
  采样。自动拓扑不明确、掩码越界或无有效样本时失败。逐次报告插件绑定告警和工作进程实际采样。即使插件报告绑定失败，外层进程的 CPU 限制也可能仍然生效。日志没有告警不能证明 CPU
  绑定成功。重复测量不同时间段不能证明因果关系。
- 旧版外部采样器生成的数据可通过 `analytics build --telemetry 文件` 和 `--affinity-proof 标签=目录`
  接入。外部设备时间线需覆盖原始测量窗口，亲和性证据要匹配指定实验的封存摘要。

### 可选的历史原件和异常复核

```bash
bio-benchmark history --scientist-root "$BENCHMARK_SCIENTIST_ROOT" \
    --archives "$ARCHIVES" --pilots "$PILOTS" --with-traces --destination "$OUT/portable-history"
bio-benchmark analytics controls --experiment "$OUT/ordinary" --output "$OUT/controls"
```

`--pilots` 可选且可重复。`--with-traces` 在原历史重算通过后保留复算所需的时间线、请求文件、比较记录、专项证据及文件摘要。原始张量仍由历史库保管。旧的五份历史 JSON
需从原件补建一次证据。生成历史视图时保持旧版时间口径，单列复测链接、重复和已替代项。异常控制会先正确复算完整校准，再只破坏副本，输出 `controls.json`。为副本预留与实验目录相当的空间。

### 综合评价、交付和独立复算

```bash
bio-benchmark analytics build --campaign "$OUT/measured" \
    --study main="$OUT/ordinary" --study local="$OUT/local" --study grid="$OUT/grid" \
    --history "$OUT/portable-history" --attach controls.json="$OUT/controls/controls.json" \
    --package --output "$OUT/release"

bio-benchmark analytics verify --package "$OUT/release/delivery.tar.zst" \
    --replay --output "$OUT/reconstructed"
```

`--study`
的标签由使用方指定，读入实验自身记录的模式。单独使用任一来源也可以生成报告。不同实测提交、不同设备、重复实验、试跑、未完成或质量失败的记录均不能进入合并矩阵。不同实验系列按标签分开，累计计数不代表互相独立的流量样本。附件只存档，不影响任何统计或判定。

`--package` 需要
zstd。交付包包含所选全部输入目录、报告、原件、校验程序和分析代码，源码检出运行时另带打包元数据、指南与相关测试。包内可能含本机路径、日志和数据，应按实验授权范围保管。权重、原始历史张量、外部引擎与系统依赖需单独提供。实测代码版本以计划为准，分析器版本可通过矩阵中的文件摘要识别。

- `verify` 默认独立核对文件、请求集合、时钟、工作量和比值。指定 `--replay`
  后使用当前安装的评测程序重新计算本轮原始张量和参考结果，重建全部报告并逐字节比较。旧历史只在导出阶段从原始张量重算，交付后核对随包的历史明细与计数。
- `--output` 可省略，此时解包目录随命令结束清理。若另有可信摘要，传入 `--sha256`。包内摘要不能验证发布者身份。接收方也可在已验证来源并解出的根目录运行
  `python3 -I -S verify_offline.py`，这个检查只依赖 Python 标准库。
- `render` 不覆盖旧矩阵、不启动设备、不重算张量。只能用来展示已信任的矩阵，不能作为验收凭证。
