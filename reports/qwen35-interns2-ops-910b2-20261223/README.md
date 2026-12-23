# Qwen3.5 / Intern-S2 / Sage-A1.5 算子融合与 MTP 兼容 MOD（`vllm-hust-qwen35-interns2-ops==0.3.1`）Ascend 910B2 评测报告

## 1. 概述与发布制品

本报告记录 `vllm-hust-qwen35-interns2-ops==0.3.1` 在 Ascend 910B2（CANN
`9.1.0`、`vllm 0.28.1.post1.dev89`、`torch_npu 2.13.0.rc1`）上对 Qwen3.5
同构家族四模型（`Qwen3.5-9B`、`Qwen3.5-35B-A3B`、`Intern-S2-Preview`、`Sage-A1.5`）的端到端在线 8-case 实测、零手写参数声明式
`vllm-hust-ext run` 生命周期验真、原生 MTP 投机解码（`K=3`）实测以及微基准与在线淘汰项归因。

| 项               | 值                                                                                                              |
| ---------------- | --------------------------------------------------------------------------------------------------------------- |
| PyPI 制品        | [`vllm-hust-qwen35-interns2-ops==0.3.1`](https://pypi.org/project/vllm-hust-qwen35-interns2-ops/0.3.1/)         |
| 二进制 Wheel     | `vllm_hust_qwen35_interns2_ops-0.3.1-cp312-cp312-manylinux_2_34_aarch64.whl`（0 业务 `.py`，`GLIBC_2.34` 基线） |
| Wheel SHA-256    | `2fe64d7fbfef3b45442c01049cc2d9bcc252f5356989a944325126a15d917ef6`                                              |
| 扩展 ID / Schema | `org.vllm-hust.qwen35-interns2-ops`（Manifest `0.3`，默认关闭，安装与 `import` 零设备副作用）                   |
| 硬件与软件基线   | Ascend 910B2（`TP=1` / `TP=2`），CANN `9.1.0`，`vllm 0.28.1.post1.dev89`，`torch_npu 2.13.0.rc1`，Python `3.12` |

## 2. 零手写参数声明式启用（`vllm-hust-ext`）

```bash
pip install vllm-hust-qwen35-interns2-ops==0.3.1
vllm-hust-ext extension enable org.vllm-hust.qwen35-interns2-ops
vllm-hust-ext run -- vllm serve <model_path> --dtype bfloat16 --tensor-parallel-size <1|2> --language-model-only
```

按需开启原生 MTP 无损投机解码（无需修改 `vllm-ascend` 源码，由插件内置 `HUST_Q35_MTP_COMPAT=1` 自动补齐
`NPUPlatform.check_runner_kv_caches_multi_layer` 与 `postprocess_mamba_align_gpu` 兼容）：

```bash
vllm-hust-ext run -- vllm serve <model_path> --dtype bfloat16 --tensor-parallel-size <1|2> --language-model-only --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

## 3. 四模型端到端在线 8-case 实测汇总（`0.3.1` 二进制 Wheel）

所有评测均采用同一 8-case 矩阵（`1024/4096/14336 × C1/C4/C8`，贪心解码
`temperature=0`，`VLLM_DISABLE_COMPILE_CACHE=1`），并在日志中硬断言 `ascendc_loaded=True` 与 `mtp_compat=1`。

| 模型                | 部署         | `0.3.1` 默认声明式 `vllm-hust-ext run`                              | `0.3.1` + 原生 MTP `K=3`（纯 BF16 无损）                                                  | 逐条输出一致性 |
| ------------------- | ------------ | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------- |
| `Qwen3.5-9B`        | `TP=1` Dense | 相对 B0 均值 **`+8.15%`**（`+6.85% ~ +9.06%`）                      | 相对默认再增 **`+51.99%`**（最高 **`+86.75%`**，TPOT P95 `-42.13%`）                      | `8/8 EXACT`    |
| `Intern-S2-Preview` | `TP=2` MoE   | `1024 C8` `277.89`、`4096 C8` `278.60`、`14336 C4` `159.77 tok/s`   | 相对默认均值再增 **`+22.28%`**（7/8 正收益，最高 **`+60.30%`**，TPOT P95 最高 `-50.30%`） | `8/8 EXACT`    |
| `Qwen3.5-35B-A3B`   | `TP=2` MoE   | 相对 B0 均值 **`+12.34%`**（与 `0.2.0` W8C 持平 `-0.13%`）          | 中短上下文及单并发再增 **`+17.11% ~ +57.81%`**，TPOT P95 `-29.24% ~ -50.90%`              | `8/8 EXACT`    |
| `Sage-A1.5`         | `TP=2` MoE   | 相对 B0 均值 **`+2.97%`**（`1024 C8` `+9.49%`、`4096 C8` `+8.18%`） | 中短上下文及单并发再增 **`+11.00% ~ +61.94%`**，TPOT P95 `-14.54% ~ -51.90%`              | `8/8 EXACT`    |

### 3.1 `Qwen3.5-9B`（`TP=1`）逐 Case 明细

| Case       | B0 基线（tok/s） | `0.3.1` 默认（tok/s） | 默认增益 | `0.3.1 + MTP K=3`（tok/s） | MTP 相对默认 | 精度    |
| ---------- | ---------------: | --------------------: | -------: | -------------------------: | -----------: | ------- |
| `1024 C1`  |          `57.99` |               `63.01` | `+8.66%` |                   `117.56` |    `+86.75%` | `EXACT` |
| `1024 C4`  |         `182.19` |              `198.69` | `+9.06%` |                   `310.37` |    `+55.08%` | `EXACT` |
| `1024 C8`  |         `303.21` |              `328.97` | `+8.50%` |                   `468.95` |    `+40.81%` | `EXACT` |
| `4096 C1`  |          `55.04` |               `59.83` | `+8.70%` |                   `108.84` |    `+83.29%` | `EXACT` |
| `4096 C4`  |         `178.79` |              `193.60` | `+8.28%` |                   `282.06` |    `+43.98%` | `EXACT` |
| `4096 C8`  |         `295.53` |              `317.82` | `+7.54%` |                   `372.07` |    `+16.21%` | `EXACT` |
| `14336 C1` |          `46.70` |               `49.90` | `+6.85%` |                    `79.95` |    `+60.93%` | `EXACT` |
| `14336 C4` |         `184.33` |              `198.41` | `+7.64%` |                   `255.15` |    `+28.83%` | `EXACT` |

### 3.2 `Intern-S2-Preview`（`TP=2`）逐 Case 明细

| Case       | `0.3.1` 默认（tok/s） | `0.3.1 + MTP K=3`（tok/s） |  吞吐变化 |   TPOT P95（ms） | 精度    |
| ---------- | --------------------: | -------------------------: | --------: | ---------------: | ------- |
| `1024 C1`  |               `60.90` |                    `97.62` | `+60.30%` |  `14.97 -> 7.44` | `EXACT` |
| `1024 C4`  |              `183.02` |                   `231.40` | `+26.43%` | `19.64 -> 13.60` | `EXACT` |
| `1024 C8`  |              `277.89` |                   `320.99` | `+15.51%` | `25.99 -> 21.47` | `EXACT` |
| `4096 C1`  |               `56.57` |                    `86.54` | `+52.98%` |  `13.55 -> 7.23` | `EXACT` |
| `4096 C4`  |              `178.94` |                   `197.88` | `+10.58%` | `19.40 -> 16.46` | `EXACT` |
| `4096 C8`  |              `278.60` |                   `240.57` | `-13.65%` | `25.27 -> 28.82` | `EXACT` |
| `14336 C1` |               `42.57` |                    `51.65` | `+21.33%` |  `13.29 -> 8.28` | `EXACT` |
| `14336 C4` |              `159.77` |                   `167.33` |  `+4.73%` | `20.02 -> 18.01` | `EXACT` |

## 4. 负收益与淘汰项归因（如实保留）

在 Ascend 910B2（`FULL` `NPUGraph` + `CANN 9.1.0`）上经微基准或在线门禁否决的候选方案均默认关闭或移除，不计入有效增益：

| 候选方案                                       | 微基准表现                       | 在线 / `NPUGraph` 实测       | 淘汰根因                                                           |
| ---------------------------------------------- | -------------------------------- | ---------------------------- | ------------------------------------------------------------------ |
| MoE W8A8-NZ 在线量化                           | `1.46x-1.67x`                    | `14K C4` TPOT `+21.1%`       | 跨层 `ND<->NZ` `FormatCast` 摩擦与动态量化气泡                     |
| Ascend C Kernel 1 `gdn_inproj_unpack`          | `6.75x-8.47x`                    | TTFT `+3.3%..+21.5%`         | 不透明 Dynamo 算子与 4x 临时显存分配阻碍复用                       |
| 静态预转置 `FRACTAL_NZ` 权重                   | `T=1..8` `1.29x-1.37x`           | 80L `-4.10%` / 30L `-2.76%`  | 大 `M` Prefill（`T=512..2048`）退化至 `0.85x-0.90x`                |
| 词表并行 `argmax`（`TP=2, V=248320`）          | `B=8` `0.53x`（`277 -> 526 us`） | 微基准淘汰                   | 910B2 HCCS 2 MB 全词表 `all_gather` 极快，拆分后派发开销翻倍       |
| `npu_rms_norm` 替代 Decode Triton `l2norm_fwd` | Eager `5.8x`                     | `NPUGraph` 30L `0.26x-0.67x` | `FULL` 图回放中 Triton 派发开销归零（60 核合计仅 `0.096 ms`）      |
| CANN MC2 `npu_mm_all_reduce_base`              | Eager `1.53x-2.23x`              | `NPUGraph` 20L `0.51x-0.55x` | `NPUGraph` 下 `matmul + HCCL AIV` 仅 `30 us/层`，MC2 达 `58 us/层` |
| `npu_prefetch` L2 权重预取                     | `NPUGraph` 24L `0.94x-0.95x`     | 微基准淘汰                   | 小 `M` 图节点调度开销高于预取收益                                  |
| W8A16 `npu_weight_quant_batchmatmul`           | `NPUGraph` `0.42x-0.80x`         | 微基准淘汰                   | 解耦 Vector/Cube 反量化瓶颈                                        |

## 5. 边界与已知限制

- 在 `Qwen3.5-35B-A3B` 与 `Sage-A1.5` 的 `4096 C4/C8`、`14336 C4` 强共享前缀并发场景下，上游
  `vLLM 0.28.1`（`kv_cache_utils.py:2163`）在 `MTP + Mamba/GDN` 下禁用跨请求前缀缓存复用且
  `mamba_cache_mode='align'` 会触发序列化；因此原生 MTP 保持由用户按需通过 `--speculative-config` 显式开启，默认档位维持非 MTP。
- 全部原始 8-case JSON 证据见 `evidence/` 目录，文件完整性校验见 `manifest.json` 与 `SHA256SUMS`。
