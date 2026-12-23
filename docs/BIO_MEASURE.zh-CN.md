# BioVLLM 测量精度与异机复现

`bio-benchmark measure` 用于离线测量。已有原件时使用 `review`。要衡量复现性，先在各自主机用 `replay` 验证同一个 R3 包，再用 `compare`
分开核对两台主机的新采样。发布判定见[候选版本验收](BIO_CANDIDATE.zh-CN.md)。

## 从原始计时到报告

使用可信来源提供的冻结计划指纹和采集回执指纹。两者都按紧凑、键排序 JSON 计算。留存控制台输出，不能用待核验目录自行计算的指纹代替外部凭证。复核仅需 Python 3.12、Linux 和基础
wheel，输入目录可以只读。所有输出使用新路径。

```bash
unset PYTHONPATH
python3 -m venv archive
archive/bin/python -m pip install --no-index --no-deps "$WHEEL"
archive/bin/bio-benchmark measure review "$RAW" --pin "$PLAN" --receipt "$RECEIPT" --output results
python3 -I -S scripts/audit_bio_measure.py "$RAW" --pin "$PLAN" --receipt "$RECEIPT" \
  --review results/review.json
```

打开 `results/index.html`。同目录下的 `calls.csv` 逐条给出纳秒单调时钟，`review.json`
保留每对启动、诊断理由、温度、频率、负载、内存及线程证据。保留相对目录结构，点击启动编号可查看原件。复核脚本不导入生产统计代码。它验证时钟、顺序、质量判据记录及预算，不能从输出摘要恢复原始张量。

## 三种环境

| 路径 | 依赖和预检                                                                                           | 可以验证的内容                     |
| ---- | ---------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 归档 | 基础 wheel。第三阶段压缩包还要系统 zstd。运行 `measure doctor archive`                               | 原件文件、时钟、工作量和记录的判据 |
| 张量 | 独立虚拟环境、系统 zstd、`scripts/bio_measure/tensor.txt`。第三阶段还需兼容 Scientist 检出和登记输入 | 数值与历史报告重建，无设备采集     |
| 设备 | 完整 Git 检出、同版本运行时、驱动、注册文件、权重及参考。运行 `measure doctor device`                | 真实启动、计时和设备传感器         |

```bash
archive/bin/bio-benchmark measure doctor archive --output archive-lock.json
archive/bin/bio-benchmark analytics verify --package "$STAGE3" --sha256 "$STAGE3_SHA"
python3 -m venv tensor
tensor/bin/python -m pip install "$WHEEL" -r scripts/bio_measure/tensor.txt
tensor/bin/python -m pip check
tensor/bin/bio-benchmark measure doctor tensor --phase3 --base "$S" --output tensor-lock.json
tensor/bin/bio-benchmark analytics verify --package "$STAGE3" --sha256 "$STAGE3_SHA" \
  --replay --scientist-root "$S"
tensor/bin/bio-benchmark measure replay "$R3_ZIP" --output replay.json
```

`--phase3` 会同时核验原登记的四个文件及其摘要，包括 `.local/acceptance/data/P00698.fasta`。缺失时从可信登记源恢复。第三阶段核验的是同一包的 1,170
个文件，历史记录复算与主包数值重放在结果中分列。R3 重放仅接受固定的正式归档，使用独立临时目录和包内验证程序，需预留解压空间。

## 在设备上采集

本协议固定 R2 的两个版本和既有非视频用例。准备官方环境中的两份 vLLM Git 库、登记资源和已验收的 R2
解压目录。以下变量均使用绝对路径。准备工具把文件放到独立的工作目录，共用只读源仓库对象及数据。保持原仓库和对象不变，运行期间不要回收 Git 对象。

```bash
export M="$(git rev-parse --show-toplevel)"
export S=/path/to/scientist-with-registered-assets
export SC=/path/to/scientist-with-both-commits
export L=/path/to/verified-R2
export X="$(mktemp -d)"
export Q="$M/scripts/bio_measure"
mkdir "$X/wheels"
python3 -m pip download --no-deps --only-binary=:all: -d "$X/wheels" \
  biopython==1.86 prometheus-fastapi-instrumentator==7.1.0
bash "$Q/provision.sh"
export PYTHONPATH="$M/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
measure() { "$X/device/bin/python" -m vllm_hust_benchmark.bio measure "$@"; }
measure doctor device --base "$X" --output device-lock.json
measure plan --base "$X" --launcher "$Q/launch.sh" --scope full --output primary \
  --lock device-lock.json --sha256 "$(sha256sum device-lock.json | cut -d' ' -f1)" > primary.pin
set -o pipefail
measure collect primary --pin "$(cat primary.pin)" | tee primary.log
```

首次建锁须审阅内容，重测沿用经过核对的锁和文件 SHA-256。计划执行指定的启动脚本，只能使用可信计划。复跑机换成 `--scope replica`
及独立输出名，使用相同源码、参考文件和锁。主机及拓扑独立记录。采集回执指纹是成功完成时最后一行输出。中断后重复同一条 collect
命令会重新核验已完成的启动。未完成、已失败或被改写的启动会阻止继续，保全整个目录，排除故障后另建计划。不能删除坏样本续接后半段。

### 设备环境的适用范围

本例使用 910B2、CANN 9.1.0、vLLM 0.23.0 开发镜像，一台主机只暴露一张空闲卡。使用 `npu-smi` 读取物理卡标识和本地 CPU 范围，逻辑可见卡使用 0。两个
Scientist 检出分别固定到 `fdefe91` 和 `eefc9d8`，各自安装到隔离的 core 和插件目录。请保留 Benchmark 的 Git 信息，单独复制 Python
源码无法通过运行时源码审计。

此镜像中的 OpenCV 要求 NumPy 2，triton-ascend 固定 NumPy 1.26.4。准备工具从可信镜像链接已有软件，隔离视频依赖，并用已验证的两个 wheel
补齐运行路径。不要在链接环境中更新、卸载软件或修改共享包。完整 vLLM 的 `pip check` 仍报告缺少 OpenCV。预检列出该可选项，设备入口若能导入 cv2
将拒绝非视频协议，工作进程也会检查实际导入状态。本结果不覆盖视频任务。

## 如何解释数字

- 默认调度各 4 对同版 A/A。仅限制本地 CPU 的对照各 2 对。ESM2 三例在同一次启动中顺序运行，每例各有独立启动对，不把不同用例、首条、预热或常驻调用相加当作样本量。另做 3
  次规模扫描及各 2 对带追踪和无追踪的 A/B，合计 35 次启动。异机小集只执行 4 次无追踪启动。
- 对内取稳态 P50，跨对计算 `1 − exp(mean(log(B/A)))`。正数表示延迟降低。按 AB、BA 分层重采样 10,000 次，每层少于两对不给区间。预算使用同版对数差标准差的
  1.5 倍，下限 0.02，双侧 95% 与 80% 功效。5% 降幅和升幅分别按对数尺度向上取平衡偶数。预算只供后续设计参考。
- 每层两对时，分层自助法只有 16 个等可能的有序抽样，区间端点可直接求得。模拟 4,000 次零均值正态对数差，评估区间覆盖与误报。覆盖低于 93%、误报高于 7%、顺序差超过 5
  个百分点、预算不足或绑核告警时降级。记录线程掩码与最近运行核心，不能由两个快照推断全程固定。约半秒一次的 DCMI 采样不保证覆盖短调用。
- 冷启动计进程发起至运行时就绪。常驻局部计 driver 调用。完整任务从重新准备已解析用例至 CPU
  数组可用。每例只计通过登记形状和数值判据的技术有效作业，分母含首个稳态开始至末次稳态完成之间的间隙，下游有效性未知。分配器峰值按用例重置，结束 RSS 属于快照。
- 追踪分支单独启动，在同一主机的单调时钟上切分锁等待、分发、worker 方法、回传、恢复与转数组。RPC
  总时长包含执行过程。归因图只加互斥区间，保留未归因间隙。追踪组相对同顺序同版本控制组报告扰动。超上限请求只证明上下文边界。
- 跨机比较先检查 R3 复算的稳定字段，再校验物理身份、输入与环境。命令执行耗时和临时目录不参与一致性判断。程序按主机分列新采样，永不把两机拼成一组启动对。`compare`
  返回成功表示已完成核对，需另读 `reasons`、`pooled` 和 `release_evidence`。身份无法证明或重放不一致返回 1，输入错误返回 2。

```bash
archive/bin/bio-benchmark measure compare --output comparison.json \
  --primary primary "$PLAN1" "$RECEIPT1" replay1.json \
  --secondary secondary "$PLAN2" "$RECEIPT2" replay2.json
```
