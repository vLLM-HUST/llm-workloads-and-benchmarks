# vLLM-Ascend #12316 · 安装 wheel 后的算子注册与 EZ1009

[上游 PR](https://github.com/vllm-project/vllm-ascend/pull/12316) ·
[首轮对照](../ascend-pr-checks-20270102/README.md) · [逐场景证据](evidence.json) ·
[官网双语摘要](../../website-publication/data/ascend-op-registration-v1.json) ·
[数据核验](../../tests/test_ascend_op_registration.py) · [校验清单](SHA256SUMS)

在同一张 Ascend 910B2 上复测 #12316 的两个已安装 wheel，比较 549103a0 与 14880cff。两版各核对 2,179 个带哈希的安装文件。

旧版能绑定包内 API，但未设置 ASCEND_CUSTOM_OPP_PATH 时，CANN 找不到算子索引。14880cff 在导入 Python
扩展时自动注册包内算子目录，直接导入和按包名导入都能执行 AddRmsNormBias。

| 控制条件          | 实测结果                                                                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 旧版 · 拆分目录   | 只注册 op_api 仍报 EZ1009。仅注册 op_impl 即通过。从完整副本仅移除 ascend910b/binary_info_config.json，又出现 EZ1009。                                                                |
| 旧版 · 注册时机   | 在首次调用前注册可执行。第一次失败后才设置路径并在同一进程重试，两次均报 EZ1009，日志只记录一次注册表扫描。                                                                           |
| 新版 · 导入与负控 | 7 项常规检查通过，包括空字符串、预热后导入和显式覆盖。导入后删除路径、用 torch.ops.load_library 绕过 Python 初始化，这两个负控仍报 EZ1009。                                           |
| 新版 · 显式覆盖   | 导入后显式指定完整副本，两个 API 符号都优先绑定到副本。副本 948 个文件逐个核验，三个输出均与提前注册一致。                                                                            |
| 新增回归用例      | 同一用例在旧版报 EZ1009，在新版通过。三个内核对象和 910B 索引的摘要均未变化。                                                                                                         |
| 两版数值对照      | 旧版提前注册，新版自动注册。FP32、FP16 和 BF16 共 13 组的 39 个输出摘要逐一一致。每版 48,367,536 个 y 元素中，按末端及分步舍入的 CPU 参考分别有 104 和 758 个超差，分布在相同测试项。 |

自动注册会修改当前进程的环境，保留已有非空配置。默认厂商仍排在 wheel 前面，本机一次注册表扫描读取了两次同一默认索引。未测启动开销、吞吐或整模型精度。B0/B1 正式成绩不变。

## Operator registration in installed wheels

Retested two installed wheels from #12316 on the same Ascend 910B2. Verified all 2,179 hashed files
in each installation, comparing 549103a0 with 14880cff.

The previous revision bound the packaged API, but CANN missed the operator index when
ASCEND_CUSTOM_OPP_PATH was unset. Revision 14880cff registers the packaged vendor on Python
extension import. AddRmsNormBias ran after both direct and package imports.

| Condition                      | Observed result                                                                                                                                                                                                                                                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Previous · Directory controls  | Registering op_api alone still gave EZ1009. Registering just op_impl worked. Removing only ascend910b/binary_info_config.json from a full copy brought the error back.                                                                                                                                                  |
| Previous · Timing              | Registering before the first call worked. Setting the path after a failure and retrying in the same process gave two EZ1009 errors and only one registry scan.                                                                                                                                                          |
| Current · Imports and controls | Seven checks passed, including an empty path, import after warm-up and explicit override. Both negative controls still gave EZ1009 when the path was removed after import or torch.ops.load_library bypassed Python initialization.                                                                                     |
| Current · Priority             | After import, an explicit copy took priority for both API symbols. All 948 files were verified. The three outputs matched the early-registration control.                                                                                                                                                               |
| New regression test            | The same test gave EZ1009 on the previous revision and passed on the new one. The three kernel objects and the 910B index had unchanged hashes.                                                                                                                                                                         |
| Output comparison              | With early registration on the previous revision and automatic registration on the new one, all 39 output hashes matched across 13 FP32, FP16 and BF16 cases. Of 48,367,536 y elements per revision, 104 exceeded tolerance with the final-rounding CPU reference and 758 with staged rounding, in the same test cases. |

Automatic registration changes the process environment and preserves nonempty user settings. Default
vendors stay ahead of the wheel. Here CANN read the same default index twice in one scan. Startup
cost, throughput and model accuracy were not measured. Official B0/B1 scores are unchanged.

## 版本与输入

首轮对照区分了两类故障。原始代码 `51133d99` 在未注册时无法解析 `aclnnAddRmsNormBias` 的符号。#12316 的 `549103a0` 已能绑定 wheel
的接口库，首次执行仍报 EZ1009。本轮从 `549103a0` 继续验证，首轮记录和当时的结论原样保留。

| 分组     | 提交                                                                                                                | wheel SHA256                                                       | 带哈希的 RECORD 文件数 |
| -------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------- |
| previous | [549103a0](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/549103a024096228774b3dd03af40356b3a52e6b) | `a682dbe788ba10327562b74f84bba58778ab14fcefd1f9c1ede12a1cef6b7e15` | 2,179                  |
| current  | [14880cff](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/14880cfff984142128ca9cd0916129eb939ae3cc) | `ea440a009280937f09d360151f20e97bd38f52bfd2e199026836c0b334de4217` | 2,179                  |

设备为 Ascend 910B2，运行 openEuler aarch64、CANN 9.1.0、驱动 26.0.rc1、Python 3.12.13、Torch 2.13.0+cpu 和公开版
torch-npu 2.13.0.post1。两个版本使用独立 pip 安装目录。旧版 wheel 摘要与首轮一致。两个版本各核对 2,179 个带哈希的安装文件和 948 个厂商目录文件，扩展与
`libcust_opapi.so` 的摘要发生变化。三个 AddRmsNormBias 内核对象和 910B 的 `binary_info_config.json` 逐文件 SHA256 相同。

两个版本都使用完整 A2 wheel。旧版构建用 `MAX_JOBS=8`，自定义算子命中 128 个上游缓存项。新版用 `MAX_JOBS=10` 和
`CMAKE_BUILD_PARALLEL_LEVEL=7`，复用本轮从源码预编译的算子和第三方构建缓存，自定义算子命中 133 项。两侧均核对源码文件的 Git
blob。本实验只检查加载路径和算子结果，不比较构建时间。

固定输入组使用 FP32，种子 45。两个输入矩阵的形状均为 1,000 × 128，缩放和偏置向量长度为 128。令 `x = x1 + x2`，CPU 参考计算
`rstd = 1 / sqrt(mean(x²) + 1e-6)` 和 `y = x × rstd × gamma + beta`。比较 `y`、`rstd`、`residual`（即
`x`）时，相对和绝对容差均为 2⁻¹²。三个输出分别与首轮提前注册正控核对 SHA256。

## 固定输入下的逐项复测

每个测试在独立进程中执行。`ASCEND_CUSTOM_OPP_PATH` 的初始状态、扩展加载后的状态和算子调用前的状态分别记录在 `before`、`after`、`call`。记录同时检查
Python 与 libc 读取的环境是否一致。`api` 记录的是进程映射，精确判断符号的来源需另看绑定证据。

`549103a0` 的 15 项中，13 项由初版探针完成。初版在预热组导入扩展之前要求进程未映射任何 `libcust_opapi.so`，但 `torch-npu` 在执行 NPU
加法时已能加载配置过的接口库。这一断言误拒了 `warm_early` 和
`warm_late`。修订探针记录预热后的库映射，仍要求扩展和插件未提前加载。两项均已用修订探针重跑，并按场景与独立诊断结果核对。新版 wheel 的 9 项均使用本次公开的修订探针。两次脚本摘要见
`previous_probe` 与 `probes`。

### 549103a0 · 15 项

| 场景             | 导入前   | 导入后   | 首次调用前 | 执行            |
| ---------------- | -------- | -------- | ---------- | --------------- |
| `bare`           | 未设置   | 未设置   | 未设置     | EZ1009          |
| `late`           | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `api`            | 副本     | 副本     | 副本       | EZ1009          |
| `impl`           | 副本     | 副本     | 副本       | 数值通过        |
| `no_index`       | 副本     | 副本     | 副本       | EZ1009          |
| `after_device`   | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `after_copy`     | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `after_add`      | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `registered_add` | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `warm_late`      | 未设置   | 未设置   | 安装目录   | 数值通过        |
| `warm_early`     | 安装目录 | 安装目录 | 安装目录   | 数值通过        |
| `package`        | 未设置   | 未设置   | 未设置     | EZ1009          |
| `early`          | 安装目录 | 安装目录 | 安装目录   | 数值通过        |
| `copy`           | 副本     | 副本     | 副本       | 数值通过        |
| `retry`          | 未设置   | 未设置   | 未设置     | 连续两次 EZ1009 |

### 14880cff · 9 项

| 场景           | 导入前   | 导入后          | 首次调用前      | 执行     |
| -------------- | -------- | --------------- | --------------- | -------- |
| `bare`         | 未设置   | 其他 + 安装目录 | 其他 + 安装目录 | 数值通过 |
| `package`      | 未设置   | 其他 + 安装目录 | 其他 + 安装目录 | 数值通过 |
| `early`        | 安装目录 | 安装目录        | 安装目录        | 数值通过 |
| `empty`        | 空串     | 其他 + 安装目录 | 其他 + 安装目录 | 数值通过 |
| `override`     | 未设置   | 其他 + 安装目录 | 副本            | 数值通过 |
| `warm`         | 未设置   | 其他 + 安装目录 | 其他 + 安装目录 | 数值通过 |
| `warm_package` | 未设置   | 其他 + 安装目录 | 其他 + 安装目录 | 数值通过 |
| `removed`      | 未设置   | 其他 + 安装目录 | 未设置          | EZ1009   |
| `torchlib`     | 未设置   | 未设置          | 未设置          | EZ1009   |

`api` 和 `impl` 分别只复制 `op_api` 和 `op_impl`。`no_index` 从完整独立副本单独移除
`op_impl/ai_core/tbe/kernel/config/ascend910b/binary_info_config.json`。保留原 wheel 的全部文件。`copy` 和
`override` 使用完整副本，后者在导入后再指定。`after_add` 在一次 NPU 加法之后才注册，`registered_add` 在加法前注册。`warm` 系列先做一次 NPU
加法，再导入目标扩展。`retry` 在同一进程的第一次 EZ1009 后注册路径再调用一次。`torchlib` 用 `torch.ops.load_library` 加载动态库，不走 Python
扩展初始化。

## 单独核查索引加载

在两个版本上另起进程记录 CANN 日志。以下按日志统计 `custom_index`、`add_rms_norm_bias_config`、`registry_scans` 和
`reports_ez1009`。两版各组均有 6 次内置索引加载记录。通用 `static_kernel` 索引不计入表中。取 CANN 日志中 `Reading json path:` 对应的
`binary_info_config.json` 和 `add_rms_norm_bias/AddRmsNormBias_` 记录。以
`Start get path and read binary_info_config json.` 和 `error_code:EZ1009`
的出现次数计算后两列。主探针不输出原始日志，`evidence.json` 单列诊断记录和各日志的 SHA256。

| 版本     | 场景        | 默认索引 | 自定义索引 | AddRmsNormBias 配置 | 注册表扫描 | EZ1009 次数 |
| -------- | ----------- | -------- | ---------- | ------------------- | ---------- | ----------- |
| 549103a0 | `bare`      | 1        | 0          | 0                   | 1          | 1           |
| 549103a0 | `late`      | 1        | 1          | 1                   | 1          | 0           |
| 549103a0 | `impl`      | 1        | 1          | 1                   | 1          | 0           |
| 549103a0 | `retry`     | 1        | 0          | 0                   | 1          | 2           |
| 549103a0 | `after_add` | 1        | 1          | 1                   | 1          | 0           |
| 14880cff | `bare`      | 2        | 1          | 1                   | 1          | 0           |
| 14880cff | `warm`      | 2        | 1          | 1                   | 1          | 0           |

在旧版的 `bare` 测试中，未设置路径。CANN 在这次运行中没有读取 wheel 的自定义索引和该算子的配置。`late` 在导入后、调用前注册，`impl`
只注册实现目录，`after_add` 在另一项加法后注册，三者均出现索引和配置的加载记录。`retry` 在首次失败后才注册，整个进程只观察到一次注册表扫描，第二次调用仍报
EZ1009。对这次调用顺序，路径必须在首次查找时可见。仅设置设备或先做常规加法与已经失败一次的情况不同。日志不能证明所有 CANN 版本、算子或预热顺序都采用相同的缓存策略。

`14880cff` 在 Python 扩展的 `PyInit_vllm_ascend_C` 内检查路径。已有非空设置时保留原值。未设置或为空、包内接口库和内核配置目录可用时，通过
`os.environ` 注册 vendor 根目录。默认配置里的有效厂商路径排在包内目录前。这样 Python 和 libc 能读到同一份路径。直接用
`torch.ops.load_library` 加载不会调用这段 Python 初始化代码。

该改动影响整个进程的环境。新版的直接导入和预热后导入各出现 1 次注册表扫描、1 次包内索引读取和 1 次算子配置读取，但同一默认厂商的索引在每轮扫描里被读了 2
次。保留默认厂商优先级的同时引入了这一额外读取，尚未测量对应的启动开销。

## 绑定、回归用例和主机检查

新版的直接导入、导入后显式注册和提前注册均绑定 wheel 内两个接口符号，三个输出各自与首轮提前注册的正控逐位一致。独立副本对照逐个核对 948
个文件，导入后显式指定副本时，两个接口的首次绑定和地址归属均指向副本。副本的三个输出与本轮提前注册的正控逐位一致。

复用[首轮探针存档](../ascend-pr-checks-20270102/probes)，`adapt.py` 让两个绑定探针在导入后检查自动注册和 Python 与 libc
的一致性。`adapted` 记录上轮输入的摘要、需要补回的 LF 数及本轮实际执行脚本的摘要。绑定只核查 `aclnnAddRmsNormBiasGetWorkspaceSize` 和
`aclnnAddRmsNormBias` 两个符号，先在算子调用窗口裁取 glibc `LD_DEBUG=bindings` 结果，再以 `dladdr` 确认归属。主探针 `api`
字段本身不能证明符号的实际来源。

[新回归测试](https://github.com/vllm-project/vllm-ascend/blob/14880cfff984142128ca9cd0916129eb939ae3cc/tests/e2e/pull_request/ops/singlecard_ops/test_packaged_custom_ops.py)
采用同一份代码，在两个 pip 安装目录上分别运行。该测试先移除子进程的自定义路径，再按包名导入扩展，用 1 × 128 的全 1 输入检查三个输出。测试使用默认 NPU
设备，复测时须将获分配的单卡映射为该进程默认设备。执行前将测试文件复制到仓库之外，避免源码目录覆盖已安装的模块。旧版执行时报
EZ1009，新版同一用例通过。仅发布退出结果及日志摘要。该设备侧回归检查不代表上游完整 CI。

另在 CPU 上用模拟动态库检查了缺失路径、显式配置、默认配置、导入后注册、缺少包内副本和第二个扩展六种场景，49 个符号查找结果全部符合预期。9
组环境检查涵盖缺少实现、默认顺序、空串、显式路径、无包、符号链接、重复配置、无默认路径、路径含冒号。每组调用注册函数两次，均符合预期且 Python 与 libc 的环境一致。模拟检查不计入 NPU
用例。归档保留模拟结果和日志摘要，下方复测命令只覆盖设备侧实验。

## 多精度数值对照

旧版在导入前显式注册，新版从空缺路径启动。每个版本各跑一次 `precision.py`，使用相同的输入生成顺序。两条路径均按包名导入。`precision` 保留每项的 4 个输入摘要、3
个输出摘要、容差、最大绝对误差和超差元素数。这里的输入序列与前面的固定输入组独立。

`torch.isclose` 的绝对和相对容差相同，FP32 为 2⁻¹²，FP16 为 0.0010986328125，BF16 为 0.0079345703125。key 为两版相同的
`tilingKey`。其后五列分别为输出 `y` 超出相应 CPU 参考容差的元素数。破折号表示该参考路径未用于该数据类型。

| 类型 | 形状         | key | 末端舍入 | 分步舍入 | 分步及实测 rstd | FP32 求和 | FP32 求和及实测 rstd |
| ---- | ------------ | --- | -------- | -------- | --------------- | --------- | -------------------- |
| FP32 | 1 × 8        | 23  | 0        | 0        | 0               | —         | —                    |
| FP32 | 1000 × 128   | 22  | 0        | 0        | 0               | —         | —                    |
| FP32 | 128 × 7168   | 20  | 0        | 0        | 0               | —         | —                    |
| FP32 | 1000 × 15000 | 21  | 0        | 0        | 0               | —         | —                    |
| FP16 | 1 × 8        | 13  | 0        | 0        | 0               | —         | —                    |
| FP16 | 1000 × 128   | 12  | 0        | 0        | 0               | —         | —                    |
| FP16 | 128 × 7168   | 14  | 2        | 1        | 0               | —         | —                    |
| FP16 | 1000 × 15000 | 11  | 67       | 8        | 0               | —         | —                    |
| FP16 | 77 × 3000    | 10  | 3        | 0        | 0               | —         | —                    |
| BF16 | 1 × 8        | 33  | 0        | 0        | 0               | 0         | 0                    |
| BF16 | 1000 × 128   | 32  | 0        | 0        | 0               | 61        | 59                   |
| BF16 | 128 × 7168   | 30  | 32       | 644      | 641             | 0         | 0                    |
| BF16 | 1000 × 15000 | 31  | 0        | 105      | 0               | 9,561     | 9,558                |

- 末端舍入（`single_round`）先在输入精度求残差，之后用 FP32 完成归一化、缩放和偏置，最后转回输入精度。
- 分步舍入（`kernel_round`）在归一化后先转回输入精度，再进行仿射变换。FP16 乘法和加法各自舍入。BF16 使用 FP32 做仿射变换后转回 BF16。
- FP32 求和（`full_sum`）只用于 BF16。先转 FP32 后求和，并使用该和计算归一化因子，再按分步舍入的方式计算仿射变换。
- 两种使用实测 `rstd` 的列分别将后两条路径中的归一化因子替换成 NPU 输出。它们用于定位差异，不是独立 CPU 参考。

旧版 13 项共 48,367,536 个 `y` 元素。相对末端舍入参考有 104 个超差，相对统一分步舍入参考有 758 个超差。两套参考未区分算子的分块方式。

BF16 的 128 × 7,168 项对应
`tilingKey=30`。[对应的内核实现](https://github.com/vllm-project/vllm-ascend/blob/549103a024096228774b3dd03af40356b3a52e6b/csrc/moe/add_rms_norm_bias/op_kernel/add_rms_norm_bias.h#L134-L139)
保留 FP32 的求和结果用于归一化，返回的残差另行舍入。将该项按 FP32 求和后代入实测 `rstd`，其余 12 项按分步舍入代入实测 `rstd`，均可逐元素重现
`y`。这有助于辨别中间舍入差异，不能证明相对独立 CPU 参考零误差。

新版按相同顺序运行，13 组 tilingKey、输入摘要、39 个输出摘要和两套参考的超差统计均与旧版一致。两版全部 rstd 与 residual 均在对应参考容差内。两个多精度 JSON 的
SHA256 均为 `33d7e57fb7543663cf2b0287f7150a9a28379f044a19331078571b239a210faa`。

补充探针的退出码只要求形状、类型、有限性和 `rstd`、`residual` 的容差检查通过。`y` 的所有参考误差均需单独核查。`unequal` 表示不完全相同的元素数，`failures`
才表示超过指定绝对和相对容差的元素数。

## 从归档复核

在 benchmark 仓库根目录执行。第一条检查存档文件，第二条验证输入与输出、路径状态、场景边界及官网摘要和两轮数据的关联。这两步不调用
NPU。原始日志含运行环境细节，仅保留脱敏记录和摘要。源文件 SHA256 供持有原件者核对。

```sh
sha256sum --check --strict reports/ascend-op-registration-20270102/SHA256SUMS
python -m pytest -q tests/test_ascend_pr_checks.py tests/test_ascend_op_registration.py
```

## 在设备上复测

归档中的 `isolated.py.source` 仅为固定输入张量的 SHA256 标注了扫描误报。以下步骤移除行尾标记，再校验实跑脚本的哈希。

使用与实测匹配的环境。先让测试进程只看见获配的一张卡。新增的 pytest 子进程使用默认设备，其他探针指定同一张逻辑卡。

将 `WORK` 指向全新工作目录，`PREVIOUS` 和 `CURRENT` 分别指向上表两个固定提交的独立源码树。三个路径都使用绝对路径。按各自的 `.gitmodules` 准备
Catlass 提交 `41bf90da655bba3c66d0acd7e00abe33960ecfd6` 的
`csrc/third_party/catlass/include`。`0.36.0.dev0` 仅用作本地构建标签。构建后从源码树外运行探针。检查 `PYTHONPATH` 和
`LD_LIBRARY_PATH`，避免其他 vllm-ascend 安装干扰。不要设置 `LD_PRELOAD` 或 `LD_AUDIT`。

```sh
set -eu
NPU=0
mkdir -p "$WORK/probes"
python - "$WORK/probes" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

report = Path("reports/ascend-op-registration-20270102")
for name, info in json.loads((report / "evidence.json").read_bytes())["probes"].items():
    src = (report / "probes" / (name + ".source")).read_bytes()
    if name == "isolated.py":
        src = src.replace(b"  # pragma: allowlist secret\n", b"\n", 1)
    src += b"\n" * info["extra_lf"]
    assert hashlib.sha256(src).hexdigest() == info["sha256"]
    (Path(sys.argv[1]) / name).write_bytes(src)
prior = report.parent / "ascend-pr-checks-20270102" / "probes"
for name in ("probe12316_import.py", "probe12316_priority.py", "verify_install.py"):
    src = (prior / (name + ".source")).read_bytes()
    if name.startswith("probe12316_"):
        src += b"\n" * 1
    (Path(sys.argv[1]) / name).write_bytes(src)
PY
cd "$WORK"
(cd probes && python -B adapt.py .)
export SETUPTOOLS_SCM_PRETEND_VERSION=0.36.0.dev0
export SOC_VERSION=ascend910b2
export COMPILE_CUSTOM_KERNELS=1
(cd "$PREVIOUS" && MAX_JOBS=8 python setup.py bdist_wheel)
(cd "$CURRENT" && MAX_JOBS=10 CMAKE_BUILD_PARALLEL_LEVEL=7 python setup.py bdist_wheel)
unset ASCEND_CUSTOM_OPP_PATH
for arm in previous current
do
    src=$PREVIOUS
    if [ "$arm" = current ]
    then
        src=$CURRENT
    fi
    set -- "$src"/dist/*.whl
    [ "$#" -eq 1 ] || exit 1
    wheel=$1
    site="$WORK/site-$arm"
    python -m pip install --no-deps --no-compile --target "$site" "$wheel"
    python -B probes/verify_install.py "$wheel" "$site"
    python -B probes/isolated.py --revision "$arm" --site "$site" --device "$NPU" --out "$WORK/$arm"
    if [ "$arm" = current ]
    then
        python -B probes/registered_import.py --wheel "$wheel" --site "$site" --device "$NPU" --out import-current
        python -B probes/registered_priority.py --wheel "$wheel" --site "$site" --device "$NPU" --out priority-current --control import-current
        python -B probes/precision.py --site "$site" --device "$NPU" --out multi-current.json
    else
        python -B probes/precision.py --site "$site" --device "$NPU" --out multi-previous.json --early
    fi
    cp "$CURRENT/tests/e2e/pull_request/ops/singlecard_ops/test_packaged_custom_ops.py" "$WORK/test_registration.py"
    rc=0
    PYTHONPATH="$site" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider test_registration.py || rc=$?
    printf '%s pytest exit %s\n' "$arm" "$rc"
done
```

`isolated.py` 逐项输出 `<case>.json` 和汇总 `summary.json`。仅检查安装和独立副本时，指定另一个空输出目录并加 `--check-only`，此模式不导入
Torch 或执行 NPU 算子。完整运行会记录预期的 EZ1009，退出码 0 仅表示探针完成且没有其他种类的错误，须逐项检查 `passed`、`phase` 和
`ez1009`。不同构建可能生成不同的 wheel 字节，重新构建时应以各自的 RECORD 和实际安装文件核对。
