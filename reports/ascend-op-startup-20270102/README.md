# vLLM-Ascend #12316 · 启动开销与默认厂商索引

[上游 PR](https://github.com/vllm-project/vllm-ascend/pull/12316) ·
[第一轮符号绑定](../ascend-pr-checks-20270102/README.md) ·
[第二轮索引注册](../ascend-op-registration-20270102/README.md) · [脱敏记录](evidence.json) ·
[官网双语摘要](../../website-publication/data/ascend-op-startup-v1.json) · [离线统计脚本](summarize.py) ·
[复算测试](../../tests/test_ascend_op_startup.py) · [校验清单](SHA256SUMS)

同一张 Ascend 910B2，6 种配置、12 个平衡区组，共 72 个正式进程。原始版为 51133d99，新版为 #12316 的 14880cff。去重只在两份隔离重编的 CANN
库之间比较。

新版自动注册与原始版显式注册相比，启动时间的配对中位差为 +7.763 ms，95% 区间为 −32.03 至 +56.32
ms。四组主要比较的五项指标区间都跨零，现有样本未能分辨稳定的性能变化，仍不能排除小幅开销。

| 控制条件         | 实测结果                                                                                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 计时口径         | 启动从拉起新进程计至首个目标算子同步完成。首调不计输入准备。后续均值来自每个进程再调用 50 次并逐次同步。                                                                |
| 新版自动注册     | 使用系统库自动注册时，启动至首调完成的中位数为 6.876 秒，单独首调为 415.86 ms，后续逐次同步的均值中位数为 143.53 µs。                                                   |
| 默认索引重复读取 | 系统库和未改重编库都把默认索引读了两次。独立插桩测得第二次读取、解析和登记的中位耗时为 1.979 ms。CANN 实验补丁将读取次数降到一次。                                      |
| 去重后的耗时     | 去重库与未改库相比，启动时间的配对中位差为 +11.38 ms，首次调用为 −1.85 ms。两项区间都跨零，局部耗时不能直接折算成启动收益。                                             |
| 厂商选择         | 三种运行库各测 9 个场景，两个接口符号和内核均选中预期厂商。交换默认顺序会切换到新的首选厂商，显式路径优先。两份旧 wheel 各复核 4 例，选择与新版一致。缺失索引仍会重试。 |
| 去重边界         | 只跳过同一次扫描内已处理成功且路径和标签完全相同的非内置厂商索引。含 /./ 的路径仍会另读一次。目录软链接在三种库中都被入口检查跳过。                                     |
| 多精度核对       | 三种配置下 13 组输入的 39 份输出哈希全部一致。与两种固定 CPU 舍入参考相比，y 仍有 104 和 758 个元素超差，与上轮相同。                                                   |

CANN 去重是隔离实验，不在 #12316 中。测量只覆盖 AddRmsNormBias，未测模型服务、首个 token 或整体吞吐。原有 B0/B1 正式成绩保持不变。

## Startup cost and the default vendor index

We ran six configurations in 12 balanced blocks on one Ascend 910B2, with 72 timed processes. The
original revision was 51133d99 and the new revision was 14880cff from #12316. We isolated
deduplication using two private CANN builds.

Automatic registration on the new revision took a median 7.763 ms longer per paired launch than
manual registration on the original revision (95% interval −32.03 to +56.32 ms). All 20 intervals
across four main comparisons and five metrics included zero. A small overhead remains possible.

| Condition                        | Observed result                                                                                                                                                                                                                                                                                    |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Timing boundaries                | Launch time ends when the first target call synchronizes. The first-call metric excludes input preparation. The later-call mean covers 50 more calls per process, each synchronized.                                                                                                               |
| Automatic registration           | With automatic registration and the system library, median launch time was 6.876 s. The first call took a median 415.86 ms. The median of subsequent per-process means was 143.53 µs.                                                                                                              |
| Repeated read                    | The system and unmodified rebuilt libraries both read the default index twice. A separate instrumented run measured a median 1.979 ms for the second read, parse and registration. The CANN experiment reduced the count to one.                                                                   |
| Measured effect of deduplication | Compared with the unmodified rebuild, the paired median change was +11.38 ms for launch and −1.85 ms for the first call. Both intervals included zero. The local timing cannot establish launch savings.                                                                                           |
| Vendor selection                 | Both API symbols and the kernel selected the expected provider in nine cases on each of three libraries. Reversing the defaults switched the provider. Explicit paths took precedence. Each of two earlier wheels matched the new selection in four collision cases. Missing indexes were retried. |
| Path matching                    | Only successful non-built-in entries with the same path and tag were skipped on repetition within a scan. A path containing /./ was read separately. All three libraries rejected the directory symlink before scanning.                                                                           |
| Numerical checks                 | All 39 output hashes across 13 inputs matched across the three configurations. As before, 104 and 758 elements of y fell outside tolerance against two fixed CPU rounding references.                                                                                                              |

CANN deduplication was an isolated experiment outside #12316. We measured AddRmsNormBias only. Model
serving, time to first token and overall throughput were not tested. Official B0/B1 scores are
unchanged.

## 问题与对照

`549103a0` 支持从 wheel 绑定 API，但在 `ASCEND_CUSTOM_OPP_PATH` 未设置时执行 AddRmsNormBias 仍报 EZ1009。`14880cff` 在
Python 导入扩展时自动注册包内 vendor，并将默认厂商放在它之前。第二轮的独立日志记录显示，旧版和新版均只扫描一次注册表，但新版在同一轮扫描内读取了两次默认厂商索引。这两个数字的含义不同。

| 安装目录 | 提交                                                                                                                | wheel SHA256                                                       | RECORD 已核验文件 |
| -------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ----------------- |
| base     | [51133d99](https://github.com/vllm-project/vllm-ascend/commit/51133d998eea2dbfb16d14cadbcc75c7df652dd5)             | `d6993355f04bdb322b169eb0c0c8f51dcc54d141d57b118c3cfb2407831eb263` | 2,179             |
| prev     | [549103a0](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/549103a024096228774b3dd03af40356b3a52e6b) | `a682dbe788ba10327562b74f84bba58778ab14fcefd1f9c1ede12a1cef6b7e15` | 2,179             |
| head     | [14880cff](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/14880cfff984142128ca9cd0916129eb939ae3cc) | `ea440a009280937f09d360151f20e97bd38f52bfd2e199026836c0b334de4217` | 2,179             |

设备为 Ascend 910B2，运行 openEuler aarch64、CANN 9.1.0、驱动 26.0.rc1、Python 3.12.13、Torch 2.13.0+cpu 和公开版
torch-npu 2.13.0.post1。三份 wheel 的 SHA256 与前两轮记录一致，分别安装在独立目录。

### 运行路径

所有计时条件都必须能执行同一算子。仅去掉路径时，原始代码找不到接口符号，前一版能绑定接口但执行报 EZ1009，因此这两个失败场景只作正确性对照，未作为计时基线。

令 D 是本次环境的默认厂商 `batch_invariant`，W 是各自 wheel 的 `custom_transformer` 根目录。`manual` 在启动子进程之前显式设置
`ASCEND_CUSTOM_OPP_PATH=D:W`。`auto` 启动前清除此变量，导入新扩展后检查它是否成为 D:W。

| 条件        | 安装包   | 注册 | 实际加载的 libnnopbase.so                          |
| ----------- | -------- | ---- | -------------------------------------------------- |
| base_manual | 51133d99 | 显式 | 系统                                               |
| prev_manual | 549103a0 | 显式 | 系统                                               |
| head_manual | 14880cff | 显式 | 系统                                               |
| head_auto   | 14880cff | 自动 | 系统                                               |
| stock_auto  | 14880cff | 自动 | 从 opbase v9.1.0 未改源码重编                      |
| once_auto   | 14880cff | 自动 | 从同一套源码增量重编，跳过已成功处理的重复动态索引 |

`stock_auto` 和 `once_auto` 用独立目录提供各自的 `libnnopbase.so`，通过进程内实际映射的文件路径和 SHA256 核对。未替换系统库。两者之间的对照才隔离了
CANN 端的去重改动。vLLM-Ascend #12316 的代码保持在 `14880cff`，不包含这份 CANN 实验补丁。

### 去重范围

CANN 侧使用 [opbase](https://gitcode.com/cann/opbase) 的
`v9.1.0`（`0e247b8c759c48ae42fda6c6f2bd5daab323be0f`）和 [cann-cmake](https://gitcode.com/cann/cmake) 的
`master-026`（`7e5691ce110367662017d9d94114845a7d6a8d8a`）。[补丁原文](probes/once.patch.source) 在
`src/nnopbase/individual_op/executor/indv_collecter.cpp` 增加 11 行。改动前后 Git blob 分别为
`7899c71f516af2765dce07605a247549951e769f` 和 `2a552c1c5938ef97e4528e558696b81abadf2130`。

只在一次动态索引扫描中，记下先前已成功读取并处理的非内置厂商项。若完整路径字符串和 `kOpp`
标签完全相同，再次遇到才跳过。原有搜索表、加载顺序和内置处理均保留。此规则不按文件内容或解析后的真实路径合并不同厂商，也不跨扫描缓存结果。

## 计时与正确性

每个条件各预热一次，预热进程保留在区组 0，排除在所有统计之外。正式计时按 12 个区组串行运行，每个区组 6 个独立子进程，每个条件占据每个运行位置各两次。任意两种条件各有 6
次先于对方运行。首轮的文件缓存和系统缓存可能保留，测量对象是启动新进程，未清空机器缓存。计时组关闭调试和索引日志，限定 OMP 及 OpenBLAS 各 1 线程，并使用同一独立 Python
字节码缓存。

| 统计项                                | 计时区间                                                                                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| 启动至首调完成 `ready`                | 父进程启动子进程前，到子进程第一次执行目标算子并同步完成。含解释器启动、Torch 与 torch-npu 导入、扩展导入、选择设备、输入准备及首调。 |
| 导入扩展 `extension`                  | 完成 Torch 导入及线程配置后，使用 importlib 加载安装目录中的原生扩展。                                                                |
| 首次调用 `first`                      | 输入复制和同步完成后，到第一次算子及其同步完成。                                                                                      |
| 导入加首次调用 `extension_plus_first` | 同一进程内上述两段之和，去掉中间设备选择和输入准备等区间。                                                                            |
| 后续均值 `repeat_mean`                | 每个进程再连续调用 50 次，每次均同步，用总时长除以 50。                                                                               |

报告以区组配对。每个比较在同一区组内按左项减右项，再取 12 个差值的中位数。正值表示左项更慢。各条件自身的中位数之差可能与配对结果不同。后续均值按进程配对，不将同一进程的 50
次连续调用视为独立样本。

使用 Python `random.Random(20270102)` 有放回抽取 12 个完整区组，共重复 20,000 次，所有比较与计时项共享同一批抽样索引。对每次抽样取配对差中位数，再按零基秩
`(N−1)p` 线性插值得到 2.5% 和 97.5% 分位。区间为各项单独的探索性区间，未经多重比较校正。区间跨零表示当前样本不能稳定辨别方向，不代表已证明零开销。

每个子进程用 CPU 生成器、种子 45 顺序产生两个 1,000 × 128 的输入矩阵和两个长度 128 的向量，均为 FP32。将输入复制到 NPU，同步后首次调用
`npu_add_rms_norm_bias`。首调与后续每次调用都包含同步。在计时区间结束后比较首调和末次输出 SHA256，针对首调使用 CPU 参考检查 `y`、`rstd` 及
`residual`，相对和绝对容差均为 2⁻¹²。令 `x = x1 + x2`，参考为
`rstd = 1 / sqrt(mean(x²) + 1e-6)`、`y = x × rstd × gamma + beta` 和 `residual = x`。

### 每个条件的时延中位数

下表单位为毫秒。每列均对 12 个进程取中位数，后续均值列先按各个进程的 50 次逐次同步求平均。原始记录、四分位数、极值及每个区组的配对差均保留在 `evidence.json`。

| 条件          | 启动至首调完成 | 导入扩展  | 首次调用   | 导入加首次调用 | 后续均值 |
| ------------- | -------------- | --------- | ---------- | -------------- | -------- |
| `base_manual` | 6867.913211    | 24.994649 | 415.507887 | 440.306464     | 0.139495 |
| `prev_manual` | 6906.349004    | 24.232830 | 420.113227 | 443.546651     | 0.146589 |
| `head_manual` | 6869.595979    | 24.583178 | 420.425210 | 445.452017     | 0.143839 |
| `head_auto`   | 6876.119407    | 24.559116 | 415.858162 | 440.459059     | 0.143532 |
| `stock_auto`  | 6830.053098    | 24.390413 | 418.453656 | 441.787229     | 0.139652 |
| `once_auto`   | 6920.434992    | 24.866020 | 414.805481 | 440.640825     | 0.146268 |

| 运行库 | 实际加载文件的 SHA256                                              |
| ------ | ------------------------------------------------------------------ |
| system | `308dda461704a6e5f70de6e0eac4495e9829b9cec3328563b75a5b382c6e438b` |
| stock  | `211d85fc81c00edf293035913a5614c1cff47f7109675ee23aa675278cd7ff2f` |
| once   | `9a4854cf5997a7cd13d2a88cc46497ef90606b634a8da2c5429fe45244436239` |

### 主要配对比较

每格依次为配对中位差及其 95% 区间，单位均为毫秒。下表按每个区组配对计算。

| 比较（左减右）                | 启动至首调完成                       | 导入扩展                         | 首次调用                           | 导入加首次调用                     | 后续均值                         |
| ----------------------------- | ------------------------------------ | -------------------------------- | ---------------------------------- | ---------------------------------- | -------------------------------- |
| `head_auto` − `base_manual`   | +7.762910 [-32.033271, +56.319479]   | -0.588327 [-1.028833, +0.559199] | +1.851897 [-16.368203, +11.424174] | +1.112741 [-17.397036, +12.137830] | +0.003921 [-0.004510, +0.009866] |
| `head_manual` − `base_manual` | +8.234189 [-22.450096, +72.376537]   | -0.453012 [-0.998513, +0.522957] | +0.965461 [-14.499631, +13.477894] | -0.839056 [-13.779217, +12.948496] | +0.003045 [-0.001528, +0.008015] |
| `head_auto` − `head_manual`   | +14.397584 [-103.915643, +75.108955] | -0.060680 [-1.235505, +1.950651] | +4.027867 [-18.314197, +14.706511] | +5.178670 [-18.233060, +14.156895] | -0.000577 [-0.005414, +0.009690] |
| `once_auto` − `stock_auto`    | +11.383230 [-19.899944, +119.573560] | +0.904791 [-0.277409, +1.841940] | -1.850037 [-9.316693, +16.206920]  | -2.479573 [-9.605192, +17.853919]  | +0.003748 [-0.000748, +0.011354] |

### 补充对照

重编库与系统库在构建来源、工具链或加载环境上可能存在差异。`stock_auto − head_auto` 只能衡量这些差异的合计影响。`head_manual − prev_manual`
则比较相同显式路径下前后两版的变化。

| 比较（左减右）                | 启动至首调完成                       | 导入扩展                         | 首次调用                           | 导入加首次调用                     | 后续均值                         |
| ----------------------------- | ------------------------------------ | -------------------------------- | ---------------------------------- | ---------------------------------- | -------------------------------- |
| `stock_auto` − `head_auto`    | -26.803237 [-108.295536, +50.305467] | -0.498997 [-1.240892, +0.415370] | +2.392063 [-15.810488, +16.564515] | +2.098100 [-16.344191, +15.561953] | -0.002335 [-0.016416, +0.004184] |
| `head_manual` − `prev_manual` | -30.368825 [-96.768105, +73.975720]  | +0.267547 [-1.273472, +1.162657] | -4.872024 [-18.886443, +11.312982] | -5.845184 [-18.416598, +12.109785] | -0.001068 [-0.009707, +0.004404] |

### 其余阶段与波动

系统库自动注册条件下，12 次启动至首调完成的范围为 6.715 至 7.003 秒。Torch 与 torch-npu 导入及设置线程的中位数为 5.011 秒，选设备为 1.308
秒。单独首调的范围为 396.118 至 491.409 毫秒。区组 0 的进程不在这些统计之内。

四个主要比较的五项指标均未观察到方向稳定的变化。另保留了 Torch 初始化、设备选择、输入准备和其余进程启动时间四项诊断，其中下列区间没有跨零。导入 Torch
发生在加载目标扩展之前，输入准备发生在首次目标算子调用之前。下列结果未作多重比较校正，无法单独归因为默认索引读取。

| 比较（左减右）            | 额外观察阶段                      | 配对中位差（ms） | 95% 区间（ms）          |
| ------------------------- | --------------------------------- | ---------------- | ----------------------- |
| head_auto − base_manual   | 导入 Torch 和 torch-npu，设置线程 | +18.790167       | [+2.502064, +42.344273] |
| head_manual − base_manual | 生成输入、复制和同步              | +5.459004        | [+0.233394, +6.892539]  |
| head_auto − head_manual   | 生成输入、复制和同步              | -3.810773        | [-10.607427, -0.867501] |
| once_auto − stock_auto    | 导入 Torch 和 torch-npu，设置线程 | +39.605267       | [+6.605930, +59.460229] |

### 独立插桩

另取一份未改的 opbase v9.1.0，用 `index_probe.py` 为动态索引遍历中的每一项取局部时间，加载到独立进程。每次扫描的顺序为 D、W、D、内置项。排除区组 0，以下为 12
次独立测量的毫秒数。

| 扫描位置 | 最小值     | 中位数     | 最大值     |
| -------- | ---------- | ---------- | ---------- |
| D 首次   | 2.182596   | 2.225562   | 3.084974   |
| W        | 5.041134   | 5.132747   | 6.778401   |
| D 第二次 | 1.956801   | 1.979306   | 2.808509   |
| 内置项   | 207.111708 | 209.537020 | 277.728875 |

插桩库的 SHA256 为
`40828c946d33746e878eb366cfd3a806fabb577ebf311c9788e3efb6422ec1e4`。这里的局部计时覆盖单项索引的读取、解析和登记，包含计时开销，结束时尚未析构局部
JSON 对象。它只用于定位重复工作，不能当作进程启动的净收益。插桩进程未纳入前面的对照。

## 索引与厂商顺序

在系统环境中，D 和 W 的动态索引分别为 55,830 和 133,769 字节，包含 9 个和 31 个顶层键，交集为空。对两份 `libcust_opapi.so` 执行
`nm -D --defined-only` 后，`aclnn` 开头的名称分别为 37 个和 82 个，也无交集。仅跑原有路径无法证明多个厂商同时提供同一算子时的顺序。

另在独立目录复制 W 的全部文件，逐个核对哈希，构造内容相同、路径不同的 A、B、E。M 是没有索引的空目录，S 是指向 A 的目录软链接。除系统条件外，使用私有 `config.ini`。开启
CANN 诊断和 `LD_DEBUG=bindings`，分别检查 `aclnnAddRmsNormBiasGetWorkspaceSize` 与 `aclnnAddRmsNormBias`
的首次绑定和内核二进制选择日志。副本内容相同，输出哈希本身不能区分来源。带日志的进程不纳入时延统计。

下表给出已成功读取的非内置厂商索引顺序。默认配置一列来自 `config.ini`，注册一列是子进程中生效的
`ASCEND_CUSTOM_OPP_PATH`。最后一列为三个环境中两个符号及内核共同选用的路径。

| 条件          | 默认配置 | 注册       | 系统库            | 未改重编          | 去重重编  | 选用 |
| ------------- | -------- | ---------- | ----------------- | ----------------- | --------- | ---- |
| `system`      | D        | 自动 D:W   | D → W → D         | D → W → D         | D → W     | W    |
| `forward`     | A,B      | 自动 A:B:W | A → B → W → A → B | A → B → W → A → B | A → B → W | A    |
| `reverse`     | B,A      | 自动 B:A:W | B → A → W → B → A | B → A → W → B → A | B → A → W | B    |
| `explicit`    | A,B      | 显式 E     | E → A → B         | E → A → B         | E → A → B | E    |
| `mixed`       | A,B      | 显式 B:E   | B → E → A → B     | B → E → A → B     | B → E → A | B    |
| `wheel_first` | A,B      | 显式 W     | W → A → B         | W → A → B         | W → A → B | W    |
| `missing`     | A,B      | 显式 M:W   | W → A → B         | W → A → B         | W → A → B | W    |
| `retry`       | M,A,B    | 显式 M:W   | W → A → B         | W → A → B         | W → A → B | W    |
| `alias`       | A,B      | 显式 E:S   | E → A → B         | E → A → B         | E → A → B | E    |

以下两项另列实际尝试顺序，以区分未成功读取和按不同路径读取。

| 条件  | 系统库            | 未改重编          | 去重重编          |
| ----- | ----------------- | ----------------- | ----------------- |
| retry | M → W → M → A → B | M → W → M → A → B | M → W → M → A → B |
| alias | E → A → B         | E → A → B         | E → A → B         |

在 `retry` 中，M 同时出现在显式路径和默认配置。三种库均尝试两次 M，没有成功读取过它。去重保留了失败后重试的机会。`alias` 的 S
在三种库的扫描尝试中都未出现，不能将这一现象归因于补丁。

### 路径进入扫描前的处理

另用 `pathcheck.py` 在同一私有目录检查两种写法。保持显式路径 E 在最前，第二项分别给出指向 A 的软链接 S 和含 `/./` 的 A 路径。记录 CANN
对第二项的路径检查日志条数及各路径成功读取的次数。

| 运行库 | 第二项  | 通过 | 跳过 | 第二项读取 | 原 A 读取 | E 读取 | B 读取 |
| ------ | ------- | ---- | ---- | ---------- | --------- | ------ | ------ |
| head   | symlink | 0    | 1    | 0          | 1         | 1      | 1      |
| head   | dotted  | 1    | 0    | 1          | 1         | 1      | 1      |
| stock  | symlink | 0    | 1    | 0          | 1         | 1      | 1      |
| stock  | dotted  | 1    | 0    | 1          | 1         | 1      | 1      |
| once   | symlink | 0    | 1    | 0          | 1         | 1      | 1      |
| once   | dotted  | 1    | 0    | 1          | 1         | 1      | 1      |

`head` 使用系统库，`stock` 和 `once` 分别表示未改重编库与去重重编库。三种库都在路径入口把 S 判为无效并跳过。含 `/./`
的写法均获准进入扫描，且与原路径各有一次读取。这说明在本次环境中，实验补丁保留了指向同一目录但写法不同的路径，无法消除这类额外读取。

### 旧版厂商顺序对照

`original.py` 复用同一套 A、B、E 和同一系统库，分别执行两份旧 wheel。旧版本应保持已有环境变量不变，因此对 `start.py` 的私有副本只调整这一处断言。对照中 A、B 或
E 已提供本算子，无需依赖旧版加载自身的 W。

| 条件       | 51133d99 读取 | 549103a0 读取 | 14880cff 读取     | 三版均选用 |
| ---------- | ------------- | ------------- | ----------------- | ---------- |
| `forward`  | A → B         | A → B         | A → B → W → A → B | A          |
| `reverse`  | B → A         | B → A         | B → A → W → B → A | B          |
| `explicit` | E → A → B     | E → A → B     | E → A → B         | E          |
| `mixed`    | B → E → A → B | B → E → A → B | B → E → A → B     | B          |

### 输出和数值误差

所有正式和预热进程中的 FP32 输入与第二轮一致，首末输出一致，均满足上述 CPU 容差。另用 `precision.py` 在 `14880cff`
下分别配置系统库、未改重编库及去重重编库，保持自动注册。各取 13 组 FP32、FP16、BF16 输入。每组的 `y`、`rstd` 和 `residual` 共 39
份输出哈希逐项一致，并复现第二轮所列输出和误差。三份完整精度记录的 SHA256 均为
`33d7e57fb7543663cf2b0287f7150a9a28379f044a19331078571b239a210faa`。

每份记录的 `rstd` 和 `residual` 均在规定容差内。48,367,536 个 `y` 元素与两种固定 CPU 舍入参考比较，`single_round` 有 104
个超差，`kernel_round` 有 758
个超差。后者把统一的分阶段舍入用于所有分块，不能完整反映不同实现路径。参见[前次逐项说明](../ascend-op-registration-20270102/README.md)。跨运行库输出一致只说明这些输入上未观察到变化。

## 范围和局限

结论限于这台机器上的单进程自定义算子加载。未启动推理服务、加载模型或发起模型请求，不能据此估计服务就绪时间、首个 token 延迟或模型吞吐。后续逐次同步均值包含 Python
调用和设备同步时间。原有 B0/B1 正式成绩保持不变。

本轮的去重实验只改变隔离进程加载的 CANN 支持库。默认厂商与 wheel 的真实目录、构造的冲突副本、空目录和软链接覆盖所列表格中的情形。没有穷尽所有 CANN
版本、路径组合或第三方算子包。是否采用 CANN 去重还需结合上游评审和更广的算子覆盖判断。

## 核对公开记录

在 benchmark 仓库根目录运行。第一条命令检查公开存档，第二条用纯 Python 重算全部时延和置信区间。第三条核对三轮数据关联和对照结果。三条命令均不调用 NPU。

```sh
sha256sum --check --strict reports/ascend-op-startup-20270102/SHA256SUMS
python -B reports/ascend-op-startup-20270102/summarize.py --check
python -m pytest -q tests/test_ascend_pr_checks.py tests/test_ascend_op_registration.py tests/test_ascend_op_startup.py
```

## 设备复测

复测需匹配的环境，仅让测试进程看到已分配的一张 NPU，进程内使用逻辑设备 0。将 `WORK` 设为全新工作目录的绝对路径。从源码目录之外运行探针，避免其他 vllm-ascend 安装通过
`PYTHONPATH` 或 `LD_LIBRARY_PATH` 影响结果。

按[第一轮](../ascend-pr-checks-20270102/README.md)和[第二轮](../ascend-op-registration-20270102/README.md)的完整
A2 构建说明准备三份 wheel。将 `BASE_WHEEL`、`PREV_WHEEL`、`HEAD_WHEEL` 分别设为 `51133d99`、`549103a0` 和 `14880cff`
产物的绝对路径。同名 wheel 须放入不同目录。

在匹配的 CANN 开发环境中设置 `ASCEND_HOME_PATH`、`ASCEND_OPP_PATH` 及开发库依赖。标准环境要求 `vendors/config.ini` 中仅有
`load_priority=batch_invariant`。若配置不同，应隔离新环境并记录差异，不要改动共享配置。按固定版本 `cann-cmake/third_party/` 下
`eigen.cmake`、`json.cmake` 和 `protobuf.cmake` 的上游地址准备脚本所列的三个压缩包，放到 `ARCHIVES` 指定目录。其他依赖（如 abseil）由
CMake 处理。命令会拉取源码和构建依赖，运行前请确认网络和磁盘条件。

从 benchmark 仓库根目录运行下列命令。提取时保留 `runner.py`、`start.py` 和 `vendors.py`
的原文件名和目录关系。`index_probe.py.source` 的公开 Git blob 常量有一处扫描器标注，下方提取代码按存档行号移除标注后核对原脚本 SHA256。

```sh
set -eu
mkdir -p "$WORK/probes"
python - "$WORK/probes" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import shutil

report = Path("reports/ascend-op-startup-20270102")
for name, info in json.loads((report / "evidence.json").read_bytes())["probes"].items():
    lines = (report / "probes" / (name + ".source")).read_bytes().split(b"\n")
    for position in info.get("digest_lines", []):
        suffix = b"  # pragma: allowlist secret"
        assert lines[position - 1].endswith(suffix)
        lines[position - 1] = lines[position - 1].removesuffix(suffix)
    src = b"\n".join(lines) + b"\n" * info["extra_lf"]
    assert hashlib.sha256(src).hexdigest() == info["sha256"]
    (Path(sys.argv[1]) / name).write_bytes(src)
first = report.parent / "ascend-pr-checks-20270102" / "probes"
shutil.copyfile(first / "verify_install.py.source", Path(sys.argv[1]) / "verify_install.py")
shutil.copyfile(report / "summarize.py", Path(sys.argv[1]).parent / "summarize.py")
PY
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPYCACHEPREFIX="$WORK/pycache"
unset PYTHONDONTWRITEBYTECODE ASCEND_CUSTOM_OPP_PATH LD_DEBUG LD_DEBUG_OUTPUT
unset ASCEND_SLOG_PRINT_TO_STDOUT ASCEND_GLOBAL_LOG_LEVEL
mkdir -p "$WORK" "$WORK/pycache"
for name in base prev head
do
    case "$name" in
        base) wheel=$BASE_WHEEL ;;
        prev) wheel=$PREV_WHEEL ;;
        head) wheel=$HEAD_WHEEL ;;
    esac
    python -m pip install --no-deps --no-compile --target "$WORK/$name" "$wheel"
    python -B probes/verify_install.py "$wheel" "$WORK/$name"
done

third="$WORK/third"
mkdir -p "$third"
git clone --depth 1 --branch master-026 https://gitcode.com/cann/cmake.git "$third/cann-cmake"
test "$(git -C "$third/cann-cmake" rev-parse HEAD)" = 7e5691ce110367662017d9d94114845a7d6a8d8a
for archive in eigen-5.0.0.tar.gz json-3.11.3.tar.gz protobuf-25.1.tar.gz
do
    cp "$ARCHIVES/$archive" "$third/"
done
git clone --depth 1 --branch v9.1.0 https://gitcode.com/cann/opbase.git "$WORK/opbase"
test "$(git -C "$WORK/opbase" rev-parse HEAD)" = 0e247b8c759c48ae42fda6c6f2bd5daab323be0f
git -C "$WORK/opbase" worktree add --detach "$WORK/instrumented" HEAD

configure_opbase() {
    cmake -S . -B build -DBUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG=ON \
        -DCANN_3RD_LIB_PATH="$third" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$WORK/stage" -DENABLE_UT=OFF -DENABLE_ST=OFF \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
}
save_library() {
    mkdir "$WORK/$1"
    lib=$(find build -name libnnopbase.so -type f | head -n 1)
    test -n "$lib"
    cp "$lib" "$WORK/$1/libnnopbase.so"
}
(
    cd "$WORK/opbase"
    configure_opbase
    cmake --build build -j12 --target nnopbase
    save_library stock
    src=src/nnopbase/individual_op/executor/indv_collecter.cpp
    test "$(git hash-object "$src")" = 7899c71f516af2765dce07605a247549951e769f
    git apply --unidiff-zero "$WORK/probes/once.patch"
    test "$(git hash-object "$src")" = 2a552c1c5938ef97e4528e558696b81abadf2130
    cmake --build build -j10 --target nnopbase
    save_library once
)
(
    cd "$WORK/instrumented"
    python -B "$WORK/probes/index_probe.py" instrument "$PWD"
    configure_opbase
    cmake --build build -j12 --target nnopbase
    save_library meter
)

python probes/runner.py "$WORK" "$WORK/records.jsonl"
python -B summarize.py records.jsonl --output rerun.json
python probes/vendors.py "$WORK" "$WORK/vendor-check" "$WORK/vendors.jsonl" head stock once
python probes/pathcheck.py "$WORK" "$WORK/vendor-check" > "$WORK/paths.jsonl"
python probes/original.py "$WORK" "$WORK/vendor-check" "$WORK/original.jsonl"
for name in factory stock once
do
    (
        if [ "$name" != factory ]
        then
            export LD_LIBRARY_PATH="$WORK/$name:$LD_LIBRARY_PATH"
        fi
        python probes/precision.py --site "$WORK/head" --device 0 --out "$WORK/$name.json"
    )
done
python probes/index_probe.py measure "$WORK" --output "$WORK/index.jsonl"
python -B probes/index_probe.py summarize "$WORK/index.jsonl"
```

每次重测使用全新目录。`records.jsonl` 包含所有正式进程和预热进程，`summarize.py` 只统计区组 1 至 12。依次运行
`vendors.py`、`pathcheck.py` 和 `original.py`，后两者沿用第一步创建的私有目录。请保留文件名并依次检查注册顺序、路径筛选和历史对照。`precision.py`
和 `index_probe.py` 分别输出多精度结果和局部计时。请核对每个运行库的来源和实际加载记录。重编产物的文件哈希可能随环境变化，以本地实际哈希为准。
