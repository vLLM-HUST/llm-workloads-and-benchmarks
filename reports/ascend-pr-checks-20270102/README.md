# vLLM-Ascend 三项修复的昇腾实机对照 · 2027-01-02

本次在 Ascend 910B2 上分别验证已安装 wheel 的算子加载、Triton 导入回退和 CMake 配置。三项补丁单独对照，均未改变 B0/B1
正式成绩。验证范围不含整模型推理、性能对比或上游精度 CI。

[脱敏逐场景记录](evidence.json) · [官网中英摘要](../../website-publication/data/ascend-pr-checks-v1.json) ·
[复算检查](../../tests/test_ascend_pr_checks.py) · [校验清单](SHA256SUMS)

| 检查   | 修复前                                                                                                  | 修复后                                                                                                              | 核心改动                                   |
| ------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| #12316 | [51133d99](https://github.com/vllm-project/vllm-ascend/commit/51133d998eea2dbfb16d14cadbcc75c7df652dd5) | [549103a0](https://github.com/vllm-project/vllm-ascend/pull/12316/commits/549103a024096228774b3dd03af40356b3a52e6b) | `csrc/aclnn_torch_adapter/op_api_common.h` |
| #15543 | 51133d99                                                                                                | [148473cb](https://github.com/vllm-project/vllm-ascend/pull/15543/commits/148473cbab4bfcb7c859adcef0712136c22313fb) | `vllm_ascend/__init__.py`                  |
| #15544 | 51133d99                                                                                                | [76ecf3c4](https://github.com/vllm-project/vllm-ascend/pull/15544/commits/76ecf3c47df80c332a3d8d76fb0964a081465419) | `CMakeLists.txt`                           |

系统为 openEuler aarch64，CANN 9.1.0，驱动 26.0.rc1，Python 3.12.13。设备具体编号、进程号、主机、账号和私有路径均不公开。

## [#12316](https://github.com/vllm-project/vllm-ascend/pull/12316) 安装 wheel 后加载自定义算子

分别构建并安装两个完整 A2 wheel，每份核对 2,179 个带哈希的文件。用 AddRmsNormBias 区分符号查找和 NPU 执行。

- 修复前 未注册或在导入后才注册算子目录，均找不到所需符号。提前注册可正常执行。
- 修复后 导入后再注册也可执行。指定独立副本时，两个符号均优先来自该副本。若始终未注册，虽能绑定包内符号，执行仍报 EZ1009。

成功用例的三个输出分别逐位一致。当前环境执行该算子仍需设置 ASCEND_CUSTOM_OPP_PATH。

**Custom operator lookup in installed wheels**

Built and installed both full A2 wheels and verified all 2,179 hashed members per wheel. Tested
symbol lookup and NPU execution separately with AddRmsNormBias.

- Before · Lookup failed when the operator directory was unset or registered after import.
  Registering it before import worked.
- After · Late registration worked. Both symbols came from the explicitly registered copy when
  supplied. Without registration, the packaged symbols bound but execution still failed with EZ1009.

All successful runs produced bitwise-identical results for each of the three outputs. This operator
still needs ASCEND_CUSTOM_OPP_PATH in the tested environment.

| 在新进程中的操作                  | 修复前         | 修复后                              |
| --------------------------------- | -------------- | ----------------------------------- |
| 不设算子目录，直接导入扩展        | 找不到所需符号 | 包内两个符号均已绑定，执行报 EZ1009 |
| 导入扩展后注册安装目录中的 vendor | 找不到所需符号 | 绑定成功，数值通过                  |
| 导入扩展后注册独立 vendor 副本    | 找不到所需符号 | 首次绑定来自显式副本，数值通过      |
| 启动前注册安装目录中的 vendor     | 数值通过       | 数值通过                            |
| 按包名导入，不设算子目录          | 找不到所需符号 | 包内库已映射，执行报 EZ1009         |
| 按包名导入，导入前注册 vendor     | 数值通过       | 数值通过                            |

安装前后分别核验 wheel 的 `RECORD`、扩展、`libcust_opapi.so` 和算子内核。基线 wheel SHA256 为
`d6993355f04bdb322b169eb0c0c8f51dcc54d141d57b118c3cfb2407831eb263`，补丁为
`a682dbe788ba10327562b74f84bba58778ab14fcefd1f9c1ede12a1cef6b7e15`。两份 wheel 的 3 个 AddRmsNormBias
内核对象逐字节一致，扩展和部分厂商库的摘要发生变化。两边检出的源码均按提交逐文件核对 Git blob。扩展各自新编译，基线与补丁分别用 12 和 8 个构建任务，补丁侧命中上游
`csrc/build_cache/custom_operator` 中的 128 个缓存项。此对照不比较构建时间。

直接扩展组从安装目录加载已编译扩展，跳过 Python 插件。仅在调用期间从 glibc `LD_DEBUG=bindings` 记录
`aclnnAddRmsNormBiasGetWorkspaceSize` 和 `aclnnAddRmsNormBias` 的绑定，再用 `dladdr` 核实地址所属库。独立副本组复制并逐项核对同一
wheel 的 948 个 vendor 文件，确认其与原件不共享文件实体。按包名导入组另用
`import vllm_ascend.vllm_ascend_C`，核对扩展来源、库映射和数值，不据此单独判断符号提供方。

输入为 FP32，形状 1,000 × 128，种子 45，epsilon 为 1e-6。CPU 参考取
`x = x1 + x2`、`rstd = 1 / sqrt(mean(x²) + epsilon)` 和 `y = x × rstd × gamma + beta`，相对与绝对容差均为
2⁻¹²。直接扩展组成功用例的 y、rstd、x 最大绝对误差依次为 3.81×10⁻⁶、1.49×10⁻⁸ 和 0。所有成功用例对应输出 SHA256 与提前注册的基线一致。

基线失败时报告 `not in libopapi.so`。补丁可在未设置 `ASCEND_CUSTOM_OPP_PATH` 时定位包内 API 库，但 CANN 执行阶段仍返回
EZ1009。实测仅能确认显式注册后该算子可执行，不能凭该错误码进一步确定 CANN 内部失败的唯一原因。

## [#15543](https://github.com/vllm-project/vllm-ascend/pull/15543) Triton 与 Gluon 的导入回退

分别注入 6 种导入故障。正常环境另用原生 Gluon 和实际日志模块加载插件，在 NPU 上运行 Triton JIT 向量加法。

- 修复前 6 种故障都触发 Gluon 占位模块，内部依赖缺失和导入异常也被掩盖。
- 修复后 仅缺少 experimental 或 Gluon 时使用占位模块。Triton 缺失或不可用时标记为不可用，另外两种内部异常原样抛出。

两版正常路径各测 65,536 和 65,539 个 FP32 元素，均与 CPU 逐元素一致。故障注入仅验证导入逻辑。

**Triton and Gluon import fallback**

Checked six induced import failures separately. With native Gluon and the real logger, loaded the
plugin and ran Triton JIT vector addition on the NPU.

- Before · All six faults installed Gluon stubs, hiding a missing internal dependency and a separate
  import error.
- After · Only missing experimental or Gluon triggered stubs. Missing or broken Triton was marked
  unavailable. Both internal errors propagated.

Both revisions matched the CPU reference exactly for 65,536 and 65,539 FP32 elements on the normal
path. The induced faults test import behavior only.

| 受控条件                         | 修复前                            | 修复后                     |
| -------------------------------- | --------------------------------- | -------------------------- |
| 找不到 Triton                    | 标记不可用，仍注册 Gluon 占位模块 | 标记不可用，不注册占位模块 |
| Triton 运行时损坏                | 误标可用，注册占位模块            | 标记不可用，不注册占位模块 |
| 缺少 `triton.experimental`       | 注册占位模块                      | 保持回退                   |
| 缺少 `triton.experimental.gluon` | 注册占位模块                      | 保持回退                   |
| Gluon 内部缺少其他依赖           | 注册占位模块，原异常被掩盖        | 抛出 `ModuleNotFoundError` |
| Gluon 内部导入失败               | 注册占位模块，原异常被掩盖        | 抛出 `ImportError`         |

各条件在独立 Python 进程验证。故障组隔离日志模块，正常组未注入故障、未隔离日志，均加载原生 Gluon 并完成 NPUPlatform 注册。后续 Triton 加法验证运行时可用性，未执行
Gluon 编写的算子。

## [#15544](https://github.com/vllm-project/vllm-ascend/pull/15544) CMake 探测 Torch 路径和版本

用 CMake 4.4.2 配置项目，分别允许和阻断探测进程导入 Torch。两版各自用普通配置编译扩展，在 NPU 上运行 Gemma RMSNorm。

- 修复前 普通配置成功，两次探测都加载了 torch 和 torch_npu。阻断后，配置在探测路径时失败。
- 修复后 两种配置均成功。路径和版本与安装值一致，两次探测都没有尝试导入 torch 或 torch_npu。

两个扩展的 FP32 输出 y 和 rstd 分别逐位一致。相对 CPU 参考，最大绝对误差分别为 4.77×10⁻⁷ 和 1.19×10⁻⁷。仅验证 127 × 1,024 这一种形状。

**Torch path and version discovery in CMake**

Ran CMake 4.4.2 with and without Torch imports blocked in the probes. Built the extension from each
normal configuration and ran Gemma RMSNorm on the NPU.

- Before · Configuration succeeded normally. Both probes loaded torch and torch_npu. Blocking
  imports caused configuration to fail at path discovery.
- After · Both configurations succeeded with the installed path and version. Neither probe attempted
  to import torch or torch_npu.

Both extensions produced bitwise-identical FP32 y and rstd. Maximum absolute errors against the CPU
reference were 4.77×10⁻⁷ and 1.19×10⁻⁷, respectively. Only shape 127 × 1,024 was tested.

普通配置时，两次探测分别读取 CMake 前缀和 Torch 版本。基线的两个子进程均加载 `torch` 与 `torch_npu`。通过 Python
审计钩子仅在这两个子进程阻断导入时，基线在第一次探测即失败。修复后两组配置都解析到已安装的 Torch CMake 目录和 `2.13.0+cpu`。此处 `+cpu` 是 Torch
发行包标识，NPU 由 torch-npu 提供。

两边仅在普通配置目录编译 `vllm_ascend_C` 目标，直接从各自的构建目录加载扩展。两份扩展的 SHA256 不同。Gemma RMSNorm 测试输入和权重使用相同的精确二进制分数。CPU
以双精度计算 `rstd = 1 / sqrt(mean(x²) + 1e-6)` 和 `y = x × rstd × (1 + gamma)`，再转换为 FP32。两组 NPU
均在同步后通过比较，绝对与相对容差均为 1e-5。阻断导入组只测配置。独立的 `torch.add` 检查仅验证设备可用性。

## 运行环境及复算边界

#15543 和 #15544 使用 Torch 2.13.0+cpu、公开版 torch-npu 2.13.0.post1、pybind11 3.1.0，不含开发包
2.13.0.post1+dev20261216。环境列出的 vLLM 0.23.0+empty、vllm-ascend 0.23.0 和 triton 3.5.0
是发行包元数据。插件从指定源码树导入，CMake 直接读取指定版本的工程文件，实际 Triton 来自隔离的 triton-ascend 3.6.0.post4，运行时自报
3.6.0。每次运行在入口校验所测核心文件的 Git blob ID。

Triton 加法和独立的 Torch 加法都采用 FP32 向量，长度为 65,536 和 65,539，分别覆盖完整块和尾块。对下标 i，从 CPU 构造
`x = (i % 257 - 128) / 8` 和 `y = ((17 * i) % 509 - 254) / 16`。两臂分别执行 NPU 加法并同步，全部元素与 CPU
参考逐一相等。复算脚本用标准库按小端 FP32 编码各项参考结果，独立比对输出摘要。

## 复核方法

在 benchmark 仓库根目录执行以下两条命令，前者校验脱敏记录、官网摘要、本文与探针，后者核对场景结果和输出摘要。离线复核不重新执行 NPU
算子。原始日志含本地细节，不随报告发布。`source_sha256` 供持有原件者按原始字节核对。

```sh
sha256sum --check --strict reports/ascend-pr-checks-20270102/SHA256SUMS
python -m pytest -q tests/test_ascend_pr_checks.py
```

复测需要匹配的昇腾环境和已分配的空闲设备。将 `WORK` 指向新的独立工作目录，`NPU` 指向已分配的逻辑设备号，`BASE`、`PR12316`、`PR15543` 和 `PR15544`
分别指向表中固定提交的源码树。将探针从只读存档复制到工作目录并恢复原文件名，以保留脚本间的导入关系。`probe.py.source` 的五个公开 Git blob 常量行附有扫描器注释，恢复时用
sed 去除。仓库文本检查将末尾空行规范为单个换行。下方第二个循环为 3 个脚本各补回一个 LF。测试按 `evidence.json` 的 `probe_sources` 核验恢复后的 9
份源码与探针原始摘要。

```sh
mkdir -p "$WORK/probes"
for src in reports/ascend-pr-checks-20270102/probes/*.py.source
do
    name=$(basename "$src" .source)
    sed 's/  # pragma: allowlist secret$//' "$src" > "$WORK/probes/$name"
done
for name in probe12316_import.py probe12316_priority.py compare12316.py
do
    printf '\n' >> "$WORK/probes/$name"
done
cd "$WORK"
python -B probes/probe.py triton --role base --source "$BASE" --out triton-base --device "$NPU"
python -B probes/probe.py triton --role head --source "$PR15543" --out triton-head --device "$NPU"
python -B probes/probe.py cmake --role base --source "$BASE" --out cmake-base --device "$NPU" --soc ascend910b2
python -B probes/probe.py cmake --role head --source "$PR15544" --out cmake-head --device "$NPU" --soc ascend910b2
for arm in cmake-base cmake-head
do
    cmake --build "$arm/normal/build" --target vllm_ascend_C --parallel 3
    python -B probes/op15544.py --build "$arm/normal/build" --out "$arm/npu-op.json" --device "$NPU"
done
```

### 从实际 wheel 复测 #12316

两份源码均按 `.gitmodules` 中固定的 Catlass 提交 `41bf90da655bba3c66d0acd7e00abe33960ecfd6` 准备
`csrc/third_party/catlass/include`。`0.36.0.dev0` 仅为本地构建标签，实际版本以上表提交为准。使用全新构建和安装目录，从源码目录外运行探针。避免通过
`PYTHONPATH` 或 `LD_LIBRARY_PATH` 引入其他构建。不要设置 `LD_PRELOAD` 或 `LD_AUDIT`。

```sh
export SETUPTOOLS_SCM_PRETEND_VERSION=0.36.0.dev0
export SOC_VERSION=ascend910b2
export COMPILE_CUSTOM_KERNELS=1
(cd "$BASE" && MAX_JOBS=12 python setup.py bdist_wheel)
(cd "$PR12316" && MAX_JOBS=8 python setup.py bdist_wheel)
unset ASCEND_CUSTOM_OPP_PATH
for arm in base head
do
    src=$BASE
    if [ "$arm" = head ]
    then
        src=$PR12316
    fi
    set -- "$src"/dist/*.whl
    [ "$#" -eq 1 ] || exit 1
    wheel=$1
    site="$WORK/site-$arm"
    python -m pip install --no-deps --no-compile --target "$site" "$wheel"
    python -B probes/verify_install.py "$wheel" "$site"
    python -B probes/probe12316_import.py --site "$site" --wheel "$wheel" --device "$NPU" --out "import-$arm"
    python -B probes/probe12316_priority.py --site "$site" --wheel "$wheel" --device "$NPU" --control "import-$arm" --out "priority-$arm"
    python -B probes/package_import.py --site "$site" --device "$NPU" --out "bare-$arm.json"
    python -B probes/package_import.py --site "$site" --device "$NPU" --out "early-$arm.json" --early
done
python -B probes/compare12316.py import-base import-head
```

请逐项记录失败。基线的副本检查和两版的未注册包名导入均预期返回非零退出码，应继续运行后续对照。`compare12316.py` 检查两侧直接扩展实验是否可比及提前注册正控是否通过。还须分别查看
`priority.json` 和按包名导入的两个结果，不能仅凭比较脚本的退出状态判定修复范围。
