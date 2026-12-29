# Qwen3.5-35B-A3B `qwen35-gdn-prepost-fusion` 五项冻结数据集完整实验证据包

- **Bundle ID**: `opset-qwen35-gdn-prepost-five-datasets-20261216`
- **关联代码 PR**: [`vLLM-HUST/vllm-hust-opset#10`](https://github.com/vLLM-HUST/vllm-hust-opset/pull/10) (`qwen35-gdn-prepost-fusion`)
- **前序证据包**: [`reports/opset-qwen35-gdn-prepost-20261215/`](../opset-qwen35-gdn-prepost-20261215/README.md)（PR `#820`，无 MTP / `legacy-small` 三轮 C8 + Small MMLU200 + 单算子/Profiler；保留原件不动）
- **评测标准**: `five-datasets-20261113-v1`（文本项启用 `MTP=2`、`async-scheduling`、`mamba-cache-mode align`、`kv-cache-memory-bytes 21474836480`、`max-model-len 65536`、`FULL_AND_PIECEWISE` Graph 模式；多模态 HLE 启用 `image:1`、`FULL_DECODE_ONLY` Graph 模式，无 `--enforce-eager`）
- **硬件与软件栈**: `2 × Huawei Ascend 910B2 (64GB HBM)`（物理卡 `6, 7`，`TP=2`），`CANN 9.1.0`，`torch 2.10.0+cpu`，`torch_npu 2.10.0.post4`，`triton_ascend 3.2.2`，`vllm=0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`，`vllm-ascend=5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`
- **归档说明**: 实验执行于旧集群 `coder-9450`（`user/hust-shzhou`，原始目录 `/root/exp-gdn-prepost-frozen-mmlu` 与 `/root/exp-gdn-prepost-four-datasets`）；因集群迁移至 `coder-9460`，本证据包基于本机完整保留的原始执行日志与服务端核算回执（`evidence/logs/**`）构建并通过 `SHA256SUMS` 校验。

## 1. 五项冻结数据集 + C8 连续流性能总表（同卡 `NPU 6, 7`，全部 0 失败）

| 评测项 | 模式与配置 | 指标 | `B0` 原生 | `B1` `qwen35-gdn-prepost-fusion` | 变化 (`B1` vs `B0`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **C8 `4096-formal`** (300s) | `FULL_AND_PIECEWISE` + `MTP=2` | 完成请求 / Out TPS | 230 / 196.27 | **241 / 205.65** | **+4.78%** |
| | | TTFT / TPOT / E2E | 1547.2ms / 35.16ms / 10.51s | **1332.8ms / 34.03ms / 10.01s** | **-13.86% / -3.21% / -4.76%** |
| **C8 `16384-formal`** (300s) | `FULL_AND_PIECEWISE` + `MTP=2` | 完成请求 / Out TPS | 79 / 67.41 | **83 / 70.83** | **+5.06% / +5.07%** |
| | | TTFT / TPOT / E2E | 6597.2ms / 95.43ms / 30.93s | **5603.5ms / 92.31ms / 29.14s** | **-15.06% / -3.27% / -5.79%** |
| **1. MMLU-Pro (`fixed200`)** | `FULL_AND_PIECEWISE` + `MTP=2` | 整批耗时 (wall) | 852.5 s | **821.2 s** | **-3.67%** |
| (200 reqs, C=200) | | Out TPS / TTFT / TPOT | 830.7 / 374.7s / 26.70ms | 825.6 / **369.6s** / 27.14ms | -0.61% / **-1.36%** / +1.65% |
| **2. SWE-bench Pro (`fixed32`)** | `FULL_AND_PIECEWISE` + `MTP=2` | 整批耗时 / Out TPS | 287.9 s / 28.4 tok/s | **281.5 s / 29.0 tok/s** | **-2.23% / +2.31%** |
| (64 reqs, C=8) | | TTFT / TPOT | 12500.6ms / 270.74ms | 13521.3ms / **246.05ms** | +8.16% / **-9.12%** |
| **3. Terminal-Bench 2.1 (`fixed32`)** | `FULL_AND_PIECEWISE` + `MTP=2` | 整批耗时 / Out TPS | 155.2 s / 89.8 tok/s | **147.8 s / 93.4 tok/s** | **-4.73% / +3.94%** |
| (48 reqs, C=8) | | TTFT / TPOT | 7328.8ms / 92.44ms | **7104.8ms / 84.90ms** | **-3.06% / -8.16%** |
| **4. FrontierScience (`full160`)** | `FULL_AND_PIECEWISE` + `MTP=2` | 整批耗时 / Out TPS | 1702.1 s / 705.4 tok/s | **1654.3 s / 720.7 tok/s** | **-2.81% / +2.16%** |
| (160 reqs, C=16) | | TTFT / TPOT | 2031.4ms / 21.68ms | **1973.4ms / 21.64ms** | **-2.86% / -0.21%** |
| **5. HLE-Verified (`fixed200`)** | 多模态 `FULL_DECODE_ONLY` | 整批耗时 / Out TPS | 3999.8 s / 561.6 tok/s | **3544.9 s / 595.3 tok/s** | **-11.37% / +5.99%** |
| (200 reqs, C=16, 含图像) | | TTFT / TPOT | 1952.3ms / 28.34ms | 2264.5ms / **26.78ms** | +15.99% / **-5.49%** |

## 2. 质量与精度核验总表（全部通过 `≤ 5 pp` 门禁）

| 数据集 | 评审方式 | `B0` 原生 | `B1` `qwen35-gdn-prepost-fusion` | 差值 (`B1 - B0`) |
| :--- | :--- | ---: | ---: | ---: |
| **MMLU-Pro (`fixed200`)** | 官方规则抽取 (`mmlu_pro_pyramidkv.py`) | 146/200 (73.00%) | **149/200 (74.50%)** | **+1.50 pp** (`both=129, B0_only=17, B1_only=20`) |
| **FrontierScience — Olympiad** | 统一 `B1 xgrammar` 裁判 (`inv: 4 vs 5`) | 61/100 (61.00%) | **61/100 (61.00%)** | **0.00 pp** |
| **FrontierScience — Research (`≥7`)** | 统一 `B1 xgrammar` 裁判 (`inv: 3 vs 3`) | 4/60 (6.67%) | 3/60 (5.00%) | -1.67 pp |
| **HLE-Verified (`fixed200` 总体)** | 统一 `B1 xgrammar` 裁判 (`inv: 4 vs 3`) | 54/200 (27.00%) | 50/200 (25.00%) | -2.00 pp |
| — `gold_text` (64) / `gold_image` (10) | 分层明细 | 17.2% / 30.0% | **21.9%** / 10.0% | +4.7 pp / -20.0 pp |
| — `revision_text` (113) / `revision_image` (13) | 分层明细 | 33.6% / 15.4% | 28.3% / **23.1%** | -5.3 pp / +7.7 pp |
| **SWE-bench Pro / Terminal-Bench 2.1** | 纯 trace 推理（无质量打分） | 64/64, 48/48 | 64/64, 48/48 | 100% 完成 |

## 3. 异常重跑披露与负对照留档

1. **重装插件前脏 `B1` 轮次披露**：首次在 `coder-9450` 重启后执行的 `task-639` / `task-709` 中，因容器非持久化 rootfs 重置导致 `site-packages` 中的 `vllm-hust-opset` editable 安装丢失，`B1` 未能加载 `operator_optimizations`（表现为 16K 吞吐持平 `79 vs 79`、TPOT `+1.99%`）。发现后已重新安装（`pytest 29/29 passed`），并在 `run_small_mmlu200.py` 与 `run_four_datasets.py` 中加入 fail-closed 插件 entry-point 断言，随后在同一 `NPU 6, 7` 上完整重跑了真实 `B1`（`task-739` 与 `task-752`），原始日志一并留档于 `evidence/logs/`。
2. **负对照：`qwen35-gdn-chunk-layout-opt` 未晋级留档**（`evidence/chunk_layout_negative_control.json`）：单算子 `NPUGraph` 融合 5 路输入转置并消除死代码加速 **5.82×–8.00×**（bit-exact），但因 `vllm::qwen_gdn_attention_core` 在 `FULL_AND_PIECEWISE` 下作为 `splitting_op` 仅在 Prefill 阶段以 Eager 执行，30 层理论上限仅省 ~5.1ms/step（~0.4% TTFT，Decode 零收益），在 `NPU 0, 2` 同卡对照中被宿主机抖动（±5%）淹没，故不予晋级并保持默认关闭。

## 4. 校验与复现入口

```bash
sha256sum --check --strict SHA256SUMS
```

复现实验脚本位于 `vLLM-HUST/vllm-hust-opset`：
- `experiments/qwen35_gdn_prepost_fusion/run_small_mmlu200.py --profile frozen-text`
- `experiments/qwen35_gdn_prepost_fusion/run_four_datasets.py --datasets swe,terminal,frontier,hle`
