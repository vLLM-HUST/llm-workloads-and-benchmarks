# Qwen3.5-35B-A3B `qwen35-gdn-prepost-fusion` 正式实验证据包

- **Bundle ID**: `opset-qwen35-gdn-prepost-20261215`
- **Optimization ID**: `qwen35-gdn-prepost-fusion` (`VLLM_PLUGINS=ascend,operator_optimizations`,
  `VLLM_HUST_OPERATOR_OPTIMIZATIONS=qwen35-gdn-prepost-fusion`)
- **模型**: `Qwen3.5-35B-A3B` (TP=2, 30 层 Gated DeltaNet `linear_attention`)
- **硬件与软件栈**: `2 × Huawei Ascend 910B2 (64GB HBM)`（物理卡 `4, 7`，容器逻辑卡
  `0, 1`），`CANN 9.1.0`，`torch 2.10.0+cpu`，`torch_npu 2.10.0.post4`，`triton_ascend 3.2.2`
- **上游基线 Commit**:
  `vllm=0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`，`vllm-ascend=5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`
- **执行模式**: 全部正式实验均在 **Graph 模式 (`FULL_AND_PIECEWISE`, capture sizes `[1,2,4,8,16,32]`)** 下完成，无
  `--enforce-eager`。

## 1. 三轮配对 Graph 模式端到端汇总（Gate 3）

三轮配对实验采用交替顺序（`r1: B0->B1`、`r2: B1->B0`、`r3: B0->B1`），全部阶段 `failed = 0`。

### `4096-formal` (C8, 300s)

| 轮次           | 顺序     |        B0 Req |        B1 Req | B0 Output TPS | B1 Output TPS |        `η_B0` (TPS) | B0 TTFT mean (ms) |         B1 TTFT mean (ms) | B0 TPOT mean (ms) |     B1 TPOT mean (ms) |
| :------------- | :------- | ------------: | ------------: | ------------: | ------------: | ------------------: | ----------------: | ------------------------: | ----------------: | --------------------: |
| `r1`           | `B0->B1` |           224 |           255 |        189.07 |        211.77 |         **112.01%** |           1494.06 |                   1262.20 |             36.60 |                 32.84 |
| `r2`           | `B1->B0` |           224 |           256 |        190.35 |        215.79 |         **113.36%** |           1583.97 |                   1201.65 |             35.97 |                 32.50 |
| `r3`           | `B0->B1` |           232 |           256 |        194.05 |        213.69 |         **110.12%** |           1509.84 |                   1236.79 |             35.45 |                 32.72 |
| **Mean ± Std** | 3 轮     | 226.67 ± 4.62 | 255.67 ± 0.58 | 191.16 ± 2.59 | 213.75 ± 2.01 | **111.83% ± 1.63%** |   1529.29 ± 48.01 | 1233.55 ± 30.41 (-19.34%) |      36.01 ± 0.58 | 32.69 ± 0.17 (-9.22%) |

### `16384-formal` (C8, 300s)

| 轮次           | 顺序     |        B0 Req |        B1 Req | B0 Output TPS | B1 Output TPS |        `η_B0` (TPS) | B0 TTFT mean (ms) |         B1 TTFT mean (ms) | B0 TPOT mean (ms) |      B1 TPOT mean (ms) |
| :------------- | :------- | ------------: | ------------: | ------------: | ------------: | ------------------: | ----------------: | ------------------------: | ----------------: | ---------------------: |
| `r1`           | `B0->B1` |           120 |           138 |         99.39 |        114.97 |         **115.68%** |           3682.36 |                   2964.05 |             66.28 |                  57.23 |
| `r2`           | `B1->B0` |           117 |           140 |         96.50 |        116.31 |         **120.53%** |           3846.24 |                   2861.11 |             67.31 |                  57.07 |
| `r3`           | `B0->B1` |           120 |           140 |        100.98 |        116.50 |         **115.37%** |           3600.71 |                   2925.11 |             65.32 |                  56.73 |
| **Mean ± Std** | 3 轮     | 119.00 ± 1.73 | 139.33 ± 1.15 |  98.96 ± 2.27 | 115.93 ± 0.83 | **117.19% ± 2.89%** |  3709.77 ± 125.04 | 2916.76 ± 51.98 (-21.38%) |      66.30 ± 1.00 | 57.01 ± 0.26 (-14.02%) |

## 2. MMLU-Pro Small 200 题质量与性能核验（`r1`）

| Arm  | Completed / Failed | Correct / Total | Accuracy | Truncated | Unparsed | Output TPS | Mean TPOT (ms) | P95 TPOT (ms) |
| :--- | :----------------: | :-------------: | -------: | --------: | -------: | ---------: | -------------: | ------------: |
| `B0` |      200 / 0       |    143 / 200    |   71.50% |        21 |        0 |     592.40 |          48.82 |         50.55 |
| `B1` |      200 / 0       |    143 / 200    |   71.50% |        24 |        0 |     600.64 |          47.38 |         49.11 |

- 逐题配对: `both_correct=120`, `both_wrong=34`, `B0_only=23`, `B1_only=23`（准确率差 `+0.00%`，吞吐
  `η_B0 = 101.39%`）。

## 3. 单算子正确性与 NPUGraph 微基准（Gate 1）及硬件 Profiler 实证（Gate 4）

- **正确性 (`evidence/singleop_results.json`)**: `bfloat16` 与 `float16` 覆盖 15 组对齐/非对齐形状
  (`M = 1..2048`)，6 路输出 (`q, k, v, g, beta, y`) 全部有限、重复确定、与原生路径最大绝对误差 `0.0` (bit-exact)。
- **NPUGraph Replay 微基准**: `M=1` `3.19×` (`30.09 -> 9.43 us`)，`M=4` `4.12×`
  (`40.90 -> 9.92 us`)，`M=8` `4.79×` (`48.94 -> 10.22 us`)，`M=16` `3.75×`
  (`48.75 -> 13.01 us`)，`M=32` `2.84×` (`58.06 -> 20.43 us`)，`M=64..2048` `1.58×–2.63×`。
- **Ascend Profiler 硬件核级实证 (`evidence/profile_summary_M8.json`, `M=8` NPUGraph)**:
  - `B0 native`: **12.0 kernels/iter**，纯 device 时间 **46.22 us** (`ConcatD` + `6× Slice` +
    `FusedGdnGating` + `_layer_norm_fwd_1pass_kernel_npu` + `2× l2norm_fwd_kernel2` + `Cast`)。
  - `B1 fused`: **2.0 kernels/iter**，纯 device 时间 **6.81 us** (**6.79×** device-time
    加速：`_fused_gdn_post_conv_token_kernel` 3.66 us + `_fused_gdn_gated_rmsnorm_token_kernel` 3.14
    us)。

## 4. 原始封存目录索引与复现边界

- Gate 1 单算子原始数据: `/root/exp-gdn-prepost-singleop/`
- Gate 4 Profiler 原始数据: `/root/exp-gdn-prepost-profile/`
- Gate 3 Round 1 (`B0->B1`, 含 MMLU-200): `/root/exp-gdn-prepost-small/`
- Gate 3 Round 2 (`B1->B0`): `/root/exp-gdn-prepost-formal/r2/`
- Gate 3 Round 3 (`B0->B1`): `/root/exp-gdn-prepost-formal/r3/`
- 适用范围边界: 仅针对 `Qwen3.5` 非交错布局 (`gqa_interleaved_layout=False`) 的 GDN 层，在
  310P、`spec_sequence_masks`、`pcp > 1` 或非预期 shape/dtype 时自动 fail-closed 回退原生实现；本证据包结果仅归档至
  `vllm-hust-benchmark`，不合入 `vllm-hust-opset`。
