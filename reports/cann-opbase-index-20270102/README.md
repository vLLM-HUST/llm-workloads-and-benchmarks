# CANN opbase 补充实验 · 同一份厂商索引能否只读一次

[上轮启动实验](../ascend-op-startup-20270102/README.md) · [改动与新增测试](changes.json) ·
[CPU 复现](replay/README.md) · [设备记录](measurements.json) · [统计结果](summary.json) · [校验清单](SHA256SUMS)

**重复读取可以省，重复登记需要保留。** 同一轮扫描中，若同一厂商目录再次出现，可复用先前成功解析并登记的
JSON，按原顺序重新登记。直接跳过第二次登记，会在两个厂商为同名算子采用不同简化键模式时改变命中的实现。本轮用这个反例重新检查了上一轮实验方案。在 910B2 上，默认索引由读取两次变为一次，9
个厂商场景命中一致。12 对计时的首调中位差为 −2.649 ms，95% 区间跨零。

该候选改动只涉及 CANN opbase 的动态算子索引。设备对照固定使用
[vLLM-Ascend #12316 的 14880cff](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/14880cfff984142128ca9cd0916129eb939ae3cc)，未改动该
wheel。以下记录单独归档，既有 B0/B1 正式成绩保持原值。

## 同名算子为何会换厂商

[官方运行时加载说明](https://asc.gitcode.com/guide/programming_guide/advanced_programming/aclnn_operator_development/invocation/runtime_loading_mechanism.html)规定先查
`ASCEND_CUSTOM_OPP_PATH`，再按 `vendors/config.ini` 中的 `load_priority`
查默认厂商。[主线采集器](https://gitcode.com/cann/opbase/blob/fdff2eb78d9c96c8f40017f556548750cf22ffde/src/nnopbase/individual_op/executor/indv_collector.cpp#L84-L92)把两组路径依次加入列表，最后追加内置目录。例如，显式列表为
A、B，默认列表为 A，则动态索引按 A → B → A → 内置包的次序读取。

[每次登记](https://gitcode.com/cann/opbase/blob/fdff2eb78d9c96c8f40017f556548750cf22ffde/src/nnopbase/individual_op/executor/indv_collector.cpp#L408-L429)都可能改变这个算子的
`customizedSimplifiedKey`。查找先按最终模式生成键，随后才在对应的二进制条目中[选取首个匹配项](https://gitcode.com/cann/opbase/blob/fdff2eb78d9c96c8f40017f556548750cf22ffde/src/nnopbase/individual_op/executor/indv_collector.cpp#L660-L709)。因此，保留目录首次出现的相对顺序仍可能改变结果。

下表是隔离 CPU 反例。A、B 为同一算子提供实现，模式 2 表示自定义键，模式 0 表示常规键。每格为最终模式和命中厂商。

| A、B、A 的模式          | 原始主线 | 跳过重复登记 | 缓存 JSON 并重新登记 |
| ----------------------- | -------- | ------------ | -------------------- |
| 2、0、2                 | 2 / A    | 0 / B        | 2 / A                |
| 0、2、0                 | 0 / A    | 2 / B        | 0 / A                |
| 2、2、2                 | 2 / A    | 2 / A        | 2 / A                |
| A 的读取次数 / 登记次数 | 2 / 2    | 1 / 1        | 1 / 2                |

上轮在同一份 wheel 的多个完整副本之间检查厂商冲突，这类副本使用相同模式，无法覆盖前两行。上一轮的硬件观察仍适用于当时的输入。若不限定厂商配置，就不能从这些观察推出跳过登记一定安全。

## 修改范围和边界

候选改动在一次动态索引扫描内保留一个局部缓存。它不改环境变量、厂商列表、内置包下标、静态算子包或接口库搜索顺序。

1. 只有非内置、类型为 `kOpp`，且后面还会遇到完全相同的路径字符串及类型时，才缓存这次读取且登记成功的 JSON。不同写法、不同目录和不同标签保持独立。
1. 再次命中时取出并删除缓存项，按原来的路径、标签和轮次调用登记函数。只有本次登记也成功且仍需重用时才放回。
1. 首次读取或登记失败时，下一个相同路径仍可从磁盘重试。若三次访问中第二次重放失败，第三次也会重新读取。扫描结束即释放缓存。

假设同一次扫描中文件内容和权限稳定。若索引在两次访问间原地更新，复用会延后看到变更。检查后续重复项需要在列表里向后查找，最坏比较次数随路径数平方增长，缓存也可能增加峰值内存。本次没有量化超长路径列表及峰值内存。

### 源码核对与回归

| 核对对象         | 固定版本                                                                                                                                                                             | 动态索引扫描                                |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| 9.1 设备实验基线 | [v9.1.0 · 0e247b8c](https://gitcode.com/cann/opbase/blob/0e247b8c759c48ae42fda6c6f2bd5daab323be0f/src/nnopbase/individual_op/executor/indv_collecter.cpp#L1449-L1483)                | 逐项读取，文件名为 `indv_collecter.cpp`     |
| 后续发布版       | [v9.2.5 · 3052c296](https://gitcode.com/cann/opbase/blob/3052c296821403ead94a61068ee963fbd3294951/src/nnopbase/individual_op/executor/indv_collector.cpp#L1260-L1290)                | 仍逐项读取，文件名改为 `indv_collector.cpp` |
| 预发布版         | [v9.3.0.pre · 8fe441c5](https://gitcode.com/cann/opbase/blob/8fe441c50b753643144b094d1e6d1e09b1c80b9c/src/nnopbase/individual_op/executor/indv_collector.cpp#L1269-L1298)            | 采集器文件与以下两项相同                    |
| 发布分支         | [9.3.0 和 9.3.0-beta.5 · 43e06468](https://gitcode.com/cann/opbase/blob/43e0646862f98d337ea8c6793673bb3cff23f288/src/nnopbase/individual_op/executor/indv_collector.cpp#L1269-L1298) | 仍逐项读取                                  |
| 主线             | [master · fdff2eb7](https://gitcode.com/cann/opbase/blob/fdff2eb78d9c96c8f40017f556548750cf22ffde/src/nnopbase/individual_op/executor/indv_collector.cpp#L1269-L1298)                | 仍逐项读取                                  |

截至 2027-01-02，查到的最高正式 opbase 标签为
v9.2.5。[9.3.0 发布记录](https://gitcode.com/cann/release-management/blob/04d98d16d0024a8015ea302284bb8455af8193b6/9.3.0/release-notes.md)指向
v9.3.0，但本次查询 opbase 远端没有找到同名正式标签，故分别列出预发布标签与分支。该核对只涉及 opbase 的采集器源码。

[函数级复现](replay/README.md)从本地 Git 对象提取固定源码。原始 v9.2.5 和主线在上表三个模式组合中均选中 A。对主线原版和缓存版，按 1 至 5
项路径序列、内置位置、键模式和注入失败条件构造 11,616
对输入，返回码、成功登记顺序、登记尝试数、最终模式与命中结果一致，读取尝试数未增加。该试验使用模拟的索引输入和设备依赖，验证范围限于这些组合。

### 主线主机端单元测试

使用 openEuler 24.03 LTS SP3、aarch64、GCC 12.3、CMake 4.4.2 和
[cann/cmake 的 master-066 固定版本](https://gitcode.com/cann/cmake/commit/554820eb5034fecde3a1b3bcc68023e8f6872cf4)，以
Release 模式构建主线 `nnopbase_utest`。本机 CANN 9.1.0 SDK 缺少
`ACL_RT_LAUNCH_KERNEL_ATTR_ENABLE_PROFILING`，两侧都在独立头文件副本中替换了
[acl_rt.h](https://gitcode.com/cann/runtime/blob/570fc64d97ca8b0c39b066739de38096228b658d/include/external/acl/acl_rt.h)，仅向测试目标优先提供该目录。本次未在完整的
CANN 9.3 系统上运行。

| 完整测试集         |  通过 | 跳过 | 失败 |  合计 |
| ------------------ | ----: | ---: | ---: | ----: |
| 固定主线原版       | 1,351 |    3 |    3 | 1,357 |
| 缓存版，含新增测试 | 1,358 |    3 |    3 | 1,364 |

[两份 XML 的逐例状态](host_tests.json)按测试类名和用例名对齐。原有 1,357 项状态均相同，新增 7 项通过。两个完整测试集各有 3 项共同失败，均涉及
profiling，未确定原因。

- `KernelLaunchUT.op_profiling_attr_non_cache`
- `KernelLaunchUT.op_profiling_attr_from_cache`
- `IndividualOpProfilingUt.LaunchProfilingAttrAddedWhenOperatorSelected`

另行只运行 `NnopbaseCollectorUnitTest.*` 时，两侧的 `test_get_path_and_read_config_fail` 和
`test_get_base_path_fail` 都失败。这是按测试类过滤后的独立观察，不计入上表。

新增测试覆盖单轮复用与跨轮清空、读取失败、登记失败、重放失败、混合键模式、路径和标签、内置包。把这 7 项单独放到原始主线上时通过 5 项。两轮 A → B → A 扫描共读 6 次，预期 4
次。第二次登记失败后再试的用例共读 3 次，预期 2 次。对直接跳过登记的旧候选，`DynamicVendorIndexReplaysMixedKeyModes` 失败。

## 9.1.0 实机验证

同一张 Ascend 910B2 使用相同的安装包和输入，分别加载未改重编的 `libnnopbase.so` 和缓存版重编库。补丁只改
[9.1.0 源码](https://gitcode.com/cann/opbase/blob/0e247b8c759c48ae42fda6c6f2bd5daab323be0f/src/nnopbase/individual_op/executor/indv_collecter.cpp#L1449-L1483)中动态索引读取部分。两侧都由扩展自动注册厂商，沿用
[上轮安装与构建条件](../ascend-op-startup-20270102/README.md)，使用 Python 3.12.13、PyTorch 2.13.0+cpu、torch-npu
2.13.0.post1 和驱动 26.0.rc1。安装包中 2,179 个成员已核对。两侧的时延进程均检查实际加载的支持库及其 SHA-256。

**本轮标签只在本目录内解释。** 原始文件为兼容上一轮脚本沿用 `stock`、`once` 命名。这里的 `once` 表示缓存 JSON
并逐次登记。上轮同名标签对应直接跳过重复登记，二者不能合并计算。

### 厂商选择和读取次数

两个运行库分别测试 9 个场景。D 表示环境中的默认厂商，W 表示 wheel 包，A、B、E 是该 wheel 的校验副本，M 是空目录。两个接口符号
`aclnnAddRmsNormBiasGetWorkspaceSize` 和 `aclnnAddRmsNormBias`
的动态绑定目标、所选内核及三个输出哈希均按场景逐项检查。下表每个字母代表一次索引读取尝试，末尾六个内置包的读取顺序相同，省略不列。M 的读取失败，其余符号对应成功读取。

| 场景                  | 原版尝试  | 缓存版尝试 | 两侧命中 |
| --------------------- | --------- | ---------- | -------- |
| 系统默认目录          | D W D     | D W        | W        |
| 默认 A 优先           | A B W A B | A B W      | A        |
| 默认 B 优先           | B A W B A | B A W      | B        |
| 显式 E                | E A B     | E A B      | E        |
| 显式 B、E             | B E A B   | B E A      | B        |
| 显式 W                | W A B     | W A B      | W        |
| 缺失后回退            | M W A B   | M W A B    | W        |
| 同一缺失目录再次出现  | M W M A B | M W M A B  | W        |
| 另含指向 A 的符号链接 | E A B     | E A B      | E        |

空目录 M 第二次仍会重试。最后一项的符号链接在进入扫描前已被筛掉，无法用它证明缓存合并了别名。此处测试的是实际库与相同实现的副本间的优先级，混合键模式反例由前述 CPU 用例另行覆盖。

### 数值核验

单独执行 FP32 4 组、FP16 5 组、BF16 4 组。两侧 13 组输入相同，合计 39 个输出张量哈希逐一一致。按
[原有精度探针](../ascend-op-startup-20270102/probes/precision.py.source)核对 CPU 参考，残差和 rstd 都通过。下表列出每侧 y
的超差元素数。

| 类型 |   元素总数 | 单次舍入参考 | 分步舍入参考 |
| ---- | ---------: | -----------: | -----------: |
| FP32 | 16,045,512 |            0 |            0 |
| FP16 | 16,276,512 |           72 |            9 |
| BF16 | 16,045,512 |           32 |          749 |
| 合计 | 48,367,536 |          104 |          758 |

两种参考的舍入顺序不同，不能把超差数相加。两侧偏差相同，不能据此宣称全部数值均满足参考容差。

### 配对时延

先预热两个进程，随后做 12 对正式试验，每侧每次都启动新进程。奇数轮原版先跑，偶数轮缓存版先跑。每个进程调用一次 FP32 `npu_add_rms_norm_bias`，同步后再调用 50
次并逐次同步。首次和第 50 次重复调用的输出哈希均经核对。启动耗时从拉起进程计至首次算子调用同步完成，包含各项准备工作。首调单独计时，后续均值是每个进程 50 次的平均值。

差值为同一区组内缓存版减原版，再取 12 个差值的中位数。采用配对区组百分位自助法，种子 20270102，按完整区组有放回重采样 20,000 次，每次抽取 12 对。按零起算秩
`(N−1) × p` 线性插值计算 2.5% 和 97.5% 分位数。两侧的中位数之差可能不等于配对差值的中位数。后续 50 次调用只形成一个进程级样本。

| 指标                     | 原版中位数 | 缓存版中位数 | 配对中位差 | 配对差 95% 区间    | 缓存版较短 |
| ------------------------ | ---------: | -----------: | ---------: | ------------------ | ---------: |
| 启动至首次同步（ms）     |  6,890.244 |    6,908.211 |    −20.103 | [−30.966, +26.006] |       9/12 |
| 扩展导入（ms）           |     24.182 |       24.842 |     +0.428 | [−0.172, +1.863]   |       4/12 |
| 设备初始化（ms）         |  1,335.512 |    1,314.143 |    −14.846 | [−44.434, −0.827]  |       9/12 |
| 目标算子首调（ms）       |    414.259 |      419.336 |     −2.649 | [−22.808, +16.191] |       6/12 |
| 扩展导入与首调之和（ms） |    439.089 |      442.358 |     −0.008 | [−22.003, +16.426] |       6/12 |
| 后续逐次同步均值（µs）   |    141.652 |      141.302 |     −1.018 | [−4.901, +3.081]   |       6/12 |

首次调用按顺序拆开后，先运行原版的 6 对中位差为 −16.494 ms，先运行缓存版的 6 对为 +3.699 ms。可在 [summary.json](summary.json) 的
`timing.metrics.first.block_delta_ms` 数组上，分别取奇数轮和偶数轮的中位数复核。

**启动、首调和后续调用的区间均跨零。**
当前样本既不能确认稳定加速，也不能排除小幅开销。设备初始化的单项区间偏负，但该阶段还包含设备和运行时初始化，未隔离索引处理成本，且各阶段的区间没有做多重比较校正。上轮插桩统计包含再次登记的成本，本轮保留登记，不能把那段时间直接算作本轮收益。

## 复算和复现

### 仅检查公开数据

从 benchmark 仓库根目录运行，使用 Python 3.10 及以上版本的标准库。校验清单也覆盖从上一轮复用的四个脚本。按 Git 的 LF 行尾读取文件。

```sh
R="$PWD/reports/cann-opbase-index-20270102"
sha256sum --check --strict "$R/SHA256SUMS"
python -B "$R/compare_ut.py"
python -B "$R/summarize.py" --check
```

[主机端对照脚本](compare_ut.py)将每个测试的类名和用例名组成 JSON 数组，采用紧凑编码，按 SHA-256 对齐身份，分别保留两份 XML
的状态及原文件摘要。输出已去除本机路径和日志。另存新增、失败和跳过项目的名称。[统计脚本](summarize.py)先还原四份记录并校验摘要，再检查进程顺序、输入输出、库哈希、厂商命中、索引读取和精度矩阵。以下命令可将四个原始统计输入恢复到一个新目录，并独立重算。

```sh
python -B "$R/summarize.py" --extract recovered-index-run
python -B "$R/summarize.py" --raw recovered-index-run
```

### 在独立的源码副本中应用改动

[apply.py](apply.py)只读取本地 Git 对象。[changes.json](changes.json)保存准确的提交号、按零起算行偏移的修改、目标文件修改前后的
SHA-256、构建依赖版本与 wheel 核对记录。只携带新增内容和删除行数。默认仅验证，显式加 `--write` 才会更新文件。校验忽略 LF 和 CRLF
的差别，写入时保留原有行尾形式。请使用独立、干净的检出目录。

```sh
# MAIN 是固定主线 fdff2eb7，REL 是 v9.1.0 的 0e247b8c。
for tree in "$MAIN" "$REL"; do
    python -B "$R/apply.py" "$tree"
    python -B "$R/apply.py" "$tree" --write
    git -C "$tree" diff --check
    git -C "$tree" diff --no-ext-diff --no-color --abbrev=7 | sha256sum
done
```

主线改动包含 7 个新增用例，9.1.0 只改采集器。需要核对原版能否通过新增用例时，另取干净主线副本并运行
`python -B "$R/apply.py" "$CLEAN_MAIN" --tests-only --write`。生成的 diff 摘要与本次 Git 的 7 位缩略格式对应，若本地 Git
配置不同，请以修改前后逐文件摘要为准。

### 主机端复验

[独立 CPU 函数测试](replay/README.md)只需一个包含两份固定快照的 opbase 仓库，以及支持 C++17 和 UBSan 的编译器。

```sh
python -B "$R/replay/reproduce.py" "$MAIN" "$WORK/cpu-replay"
```

完整主机单元测试另需 CANN 开发环境及 opbase 测试依赖。以下按本轮 SDK 组合给出构建步骤。在两个独立源码目录中分别放置原版、候选版的主线检出，各自使用对应的 `SRC`、`WORK`
和 `RESULT`。设置 `RUNTIME` 指向主机端单元测试一节指定的 runtime 源码，`THIRD` 指向已准备好依赖及上述 master-066 版本的第三方目录。每个 `WORK`
初始为空，`RESULT` 使用不同的绝对路径。仅在当前工作目录组织头文件副本。

```sh
mkdir -p "$WORK/sdk"
cp -RL "$ASCEND_HOME_PATH/include/acl" "$WORK/sdk/acl"
cp "$RUNTIME/include/external/acl/acl_rt.h" "$WORK/sdk/acl/acl_rt.h"
sha256sum "$WORK/sdk/acl/acl_rt.h"
export PROBE_SDK="$WORK/sdk"
cat > "$WORK/inject.cmake" <<'CMAKE'
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_language(DEFER CALL target_include_directories nnopbase_utest BEFORE PRIVATE "$ENV{PROBE_SDK}")
endif()
CMAKE
cmake -S "$SRC" -B "$WORK/build" -DBUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG=ON \
    -DCANN_3RD_LIB_PATH="$THIRD" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$WORK/stage" -DENABLE_UT=ON -DENABLE_ST=OFF \
    -DENABLE_COVERAGE=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_opbase_INCLUDE="$WORK/inject.cmake"
cmake --build "$WORK/build" --target nnopbase_utest -j9
(
    cd "$WORK/build/tests/nnopbase/ut"
    export LD_LIBRARY_PATH="$WORK/build:$LD_LIBRARY_PATH"
    ./nnopbase_utest --gtest_output="xml:$RESULT"
)
```

上表的两个完整运行均有失败项，测试进程会返回非零退出码。请保留两份 XML 并用 `python -B "$R/compare_ut.py" --xml "$OLD_XML" "$NEW_XML"`
核对。单独运行新增用例使用 `--gtest_filter='NnopbaseCollectorUnitTest.DynamicVendorIndex*'`。

### 设备复测

需要独占一张已获分配的 910B2，在隔离进程中映射为逻辑 0。按[上一轮复现说明](../ascend-op-startup-20270102/README.md)准备相同的 CANN 9.1.0
环境、[cann/cmake master-026](https://gitcode.com/cann/cmake/commit/7e5691ce110367662017d9d94114845a7d6a8d8a)、构建依赖和
wheel。设备实验只使用 `14880cff` 对应的 wheel。不要替换共享库或改动系统厂商配置。标准环境的 `vendors/config.ini` 只有
`load_priority=batch_invariant`。请准备新的绝对路径 `WORK` 和安装到其 `head` 子目录的独立 pip 目标。

请另取一份干净的 v9.1.0 检出，按上一轮配置函数先编译未修改版本，将产出的 `libnnopbase.so` 放入 `$WORK/stock`。在同一份源码中仅应用本报告的
`apply.py --write`，再次构建 `nnopbase` 并将新库放入 `$WORK/once`。这两个目录各自只含一个库文件。不要套用上轮的
`once.patch`。此时用下列命令提取探针并复测。

```sh
P="$WORK/probes"
mkdir -p "$P" "$WORK/pycache"
for probe in runner start vendors precision; do
    cp "$R/../ascend-op-startup-20270102/probes/$probe.py.source" "$P/$probe.py"
done
cp "$R/paired.py.source" "$P/paired.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPYCACHEPREFIX="$WORK/pycache"
unset PYTHONDONTWRITEBYTECODE ASCEND_CUSTOM_OPP_PATH LD_DEBUG LD_DEBUG_OUTPUT
unset ASCEND_SLOG_PRINT_TO_STDOUT ASCEND_GLOBAL_LOG_LEVEL
cd "$WORK"
python "$P/paired.py" "$WORK" "$WORK/paired.jsonl"
python "$P/vendors.py" "$WORK" "$WORK/vendor-check" "$WORK/vendors.jsonl" stock once
for arm in stock once; do
    LD_LIBRARY_PATH="$WORK/$arm:$LD_LIBRARY_PATH" python "$P/precision.py" \
        --site "$WORK/head" --device 0 --out "$WORK/$arm.json"
done
python -B "$R/summarize.py" --raw "$WORK"
```

[配对入口](paired.py.source)使用前一轮进程环境和子进程测量代码，硬件复测及统计记录与上轮隔离。重新构建所得库的文件摘要和时延会随环境变化。这里验证单算子的加载、派发与同步，没有测模型吞吐、首个
token 延迟或服务启动。
