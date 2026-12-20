# SliceGPT 昇腾 910B2 完整栈实机验收与评测（2026-12-06）

本目录归档 [vLLM-HUST/vllm-hust-slicegpt](https://github.com/vLLM-HUST/vllm-hust-slicegpt) 主干合并提交
`9b568cb`（PR #6 + PR #7）及 BF16 转换器修复 [PR #9](https://github.com/vLLM-HUST/vllm-hust-slicegpt/pull/9)
在真实硬件上的端到端验收与性能证据，涵盖：

1. 昇腾 910B2（CANN 9.1.0 + `vllm-ascend` `g83a519c8e` 含 `vllm_ascend_C` 自定义算子）服务验收门 Gate 1 / Gate 2 /
   Gate 5（disable、配置回滚、forget、wheel 卸载重装）/ Gate 6（11 项拒绝边界含真机非 eager 拒绝）。
1. Qwen2.5-14B-Instruct（25% 稀疏度，FP16）在 910B2 完整栈上的 ShareGPT 3 轮 5 变体消融与官方对齐
   `slicegpt-compression-online`（`random 1024+256`，`request_rate=1` 与饱和 `request_rate=inf`）在线评测。
1. `SliceGPTLlamaForCausalLM`（Llama-2-7B 25% 稀疏度）在 910B2 与 A800 CUDA 上的跨平台逐位一致生成与 Stage-1 / Stage-2
   实测加速。
1. Qwen2.5-14B-Instruct BF16 产物转换（PR #9）与 A800 CUDA `dtype=auto` BF16 serving WikiText-2 PPL 对齐验证。

## 边界与口径声明

- **执行模式（`enforce_eager=True`）**：SliceGPT 当前运行时契约强制要求 `enforce_eager=True` （见 `compatibility.py`
  与官方草案 `official-ascend-jan-2026-v0180-slicegpt-compression-online-qwen25-14b-910b2.json`）。 遵循
  `agent.md` 约束，本报告作为独立标注的硬件验收证据归档于 `reports/`，**不混入**图模式公共榜单快照。
- **Gate 4（`runtime_effective: null`）**：宿主侧拥有者进程 ECPA 观测点尚未交付，所有回执中 `runtime_effective` 显式保持
  `null`，不做伪造。
- 完整提交哈希、wheel/权重/数据集 SHA-256 及冻结参数见 [contract.json](contract.json)，聚合汇总见
  [summary.json](summary.json)。

## 1. 昇腾 910B2 服务验收门（Gates 1 / 2 / 5 / 6）

原始回执：[raw/gates/serving_gates.json](raw/gates/serving_gates.json)（宿主
`vllm 0.29.1.post1.dev298+g3e67bc6b5`

- `vllm-ascend 0.25.1rc2.dev754+hust.20260903.4.g83a519c8e`，`runtime_effective=null`）。

| 验收门  | 验证项                                                                                                                          | 结果           |
| ------- | ------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| Gate 1  | wheel 已装但 `disable`，启动 dense 无 SliceGPT 注册/导入，保留 `ascend` 插件                                                    | passed         |
| Gate 2  | `enable` 并通过 `vllm-hust-ext run` 启动 `qwen14b-s025-v1` 完成真实生成                                                         | passed         |
| Gate 5a | `disable` 后重启 dense 恢复原生路径，生成 token 逐位一致                                                                        | passed         |
| Gate 5b | 恢复已保存禁用配置快照（rollback）后重启 dense 恢复原生路径                                                                     | passed         |
| Gate 5c | 启用态拒绝 `forget`，`disable` 后 `forget` 并重启 dense 恢复原生路径                                                            | passed         |
| Gate 5d | 卸载 wheel 后重启 dense 恢复原生路径，再按原 SHA-256 重装 wheel                                                                 | passed         |
| Gate 6  | 11 项拒绝边界（未来 schema、非法宿主/脏构建、TP/PP>1、非 eager、量化、损坏权重、重复归属及真机 `enforce_eager=False` 启动拒绝） | 11/11 rejected |

## 2. Qwen2.5-14B（25% 稀疏度，FP16）910B2 完整栈实测

### 2.1 ShareGPT 200 prompts 3 轮 5 变体消融

原始数据：`raw/qwen14b-stage2-sharegpt/`（含 `ppl-s2.json`、`smoke-s2.json`、`schedule.log`）。 Stage-2
WikiText-2 PPL（146×2048 chunks）为 **`8.732741`**，smoke 生成逐位一致。

| 变体                      | 3 轮均值 Total tok/s | 3 轮均值 req/s | 相对 dense | 相对 Stage-1 |
| ------------------------- | -------------------: | -------------: | ---------: | -----------: |
| `dense`                   |               841.74 |           1.91 |          — |            — |
| `s1`（Stage-1）           |              1081.69 |           2.45 |    +28.51% |            — |
| `s2-directattn`           |              1125.13 |           2.55 |    +33.67% |       +4.02% |
| `s2-splitqkv`             |              1140.41 |           2.58 |    +35.48% |       +5.43% |
| `s2-both`（Stage-2 默认） |              1138.38 |           2.58 |    +35.24% |       +5.24% |

### 2.2 官方对齐 `slicegpt-compression-online`（`random 1024+256`，200 prompts）

原始数据：`raw/qwen14b-random-online/`（`request_rate=1` 各 3 轮全部 200/200 完成；饱和 `request_rate=inf` 含 dense
3 轮与 `s2-both` 2 轮）。

| 口径与指标                                  | `dense` 均值 | `s2-both` 均值 | 相对 `dense` |
| ------------------------------------------- | -----------: | -------------: | -----------: |
| `request_rate=1` Mean TPOT (ms)             |       123.34 |          92.63 |      -24.90% |
| `request_rate=1` Median TPOT (ms)           |       123.54 |          92.38 |      -25.22% |
| `request_rate=1` P99 TPOT (ms)              |       125.47 |          98.50 |      -21.50% |
| `request_rate=1` Mean TTFT (ms)             |       391.87 |         361.36 |       -7.79% |
| `request_rate=1` Median TTFT (ms)           |       344.83 |         301.23 |      -12.65% |
| `request_rate=1` Total throughput (tok/s)   |      1108.52 |        1154.62 |       +4.16% |
| `request_rate=inf` Total throughput (tok/s) |      2851.78 |        3222.52 |      +13.00% |
| `request_rate=inf` Mean TTFT (ms)           |     27213.36 |       23095.83 |      -15.13% |
| `request_rate=inf` P99 TPOT (ms)            |       222.46 |         198.17 |      -10.92% |

## 3. `SliceGPTLlamaForCausalLM` 跨平台实测与 Qwen2.5-14B BF16 验证

- **Llama-2-7B（25% 稀疏度，FP16，ShareGPT 200 prompts）**：
  - 跨平台生成一致性：A800 CUDA（`eager` / `fused`）与 910B2 NPU（`eager` / `stage1` / `stage2`）全部 5 组 smoke 生成
    token 逐位一致。
  - 昇腾 910B2（2 轮对称交替，原始数据 `raw/llama2-7b-npu/`）：`eager` `900.52` → `stage1` `963.03`（`+6.94%`）→
    `stage2` **`973.40 total tok/s`**（`+8.09%` vs eager）。
  - NVIDIA A800 CUDA（原始数据 `raw/llama2-7b-cuda/`）：`eager` `4336.05` → `fused`
    **`4419.36 total tok/s`**（`+1.92%`）。
- **Qwen2.5-14B BF16 转换与 serving PPL（PR #9，原始数据 `raw/qwen14b-bf16-cuda/ppl.json`）**：
  - 使用修复后的 `slicegpt-convert-qwen2 --dtype auto` 保留 578 个 `bfloat16` 张量并通过
    `slicegpt-artifact validate`；A800 CUDA 上 `dtype=auto` 自动加载为 `torch.bfloat16`，WikiText-2（146×2048
    chunks）PPL 为 **`8.7344`**（相对 toolkit BF16 参考 `8.7330` 误差 `+0.0014`）。

## 校验与复算

```bash
cd reports/slicegpt-ascend-910b2-20261206
sha256sum --check --strict SHA256SUMS
python3 verify.py
```
