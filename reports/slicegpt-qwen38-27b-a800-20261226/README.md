# SliceGPT `Qwen3.8-27B` (`SliceGPTQwen3_5ForCausalLM`) A800 CUDA 实测与验收门证据包

> 日期：2026-12-26 代码仓库与合入 PR：`vLLM-HUST/vllm-hust-slicegpt` PR #13 (`879ed9f`,
> `vllm-hust-slicegpt==0.1.0a1`) 硬件与宿主栈：
>
> - **NVIDIA A800 80GB CUDA
>   13.0（TP=1，BF16，`enforce_eager=True`）**：`vllm 0.29.1.post1.dev298+g3e67bc6b5`、`torch 2.13.0+cu130`、`transformers 5.17.0`
> - **Ascend 910B2 64GB NPU 宿主边界诊断（TP=1，BF16）**：`vllm 0.29.1.post1.dev298+g3e67bc6b5` +
>   `vllm-ascend 0.25.1rc2.dev754+hust.20260903.4.g83a519c8e` + `transformers 5.17.0`
>   目标模型：`Qwen/Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，64 层 = 48 层 Gated DeltaNet + 16 层 Full
>   Gated
>   Attention，`hidden_size=5120`，`intermediate_size=17408`，`head_dim=256`，`vocab_size=248320`，Apache-2.0
>   许可） 评测与校准数据：官方 `Salesforce/wikitext`
>   `wikitext-2-raw-v1@b08601e04326c79dfdd32d625aee71d232d685c3`（CC-BY-SA-3.0，`train` 64×2048 校准 →
>   `test` 32×2048 = 65,504 tokens 评测，严格不重叠）；对话校准对照混入 50%
>   `ShareGPT_V3_unfiltered_cleaned_split.json` 对话模板样本 原始证据目录：[evidence/](evidence/) ｜
>   结构化汇总：[summary.json](summary.json) ｜ 校验脚本：[verify.py](verify.py) ｜
>   完整性清单：[manifest.json](manifest.json) & [SHA256SUMS](SHA256SUMS)

______________________________________________________________________

## 一、核心结论（Executive Summary）

1. **首个混合架构（Gated DeltaNet + Full Gated Attention）SliceGPT 端到端闭环落地**：
   - 将 `vllm-hust-slicegpt` 扩展至 `Qwen3.5/3.6/3.8` 稠密混合架构（`SliceGPTQwen3_5ForCausalLM`），支持零中心
     `GemmaRMSNorm (1.0 + weight)` 精确融合（不动 `q_norm`/`k_norm`/`linear_attn.norm`）、GDN 四路投影联合旋转、分片
     `slicegpt-artifact/1` SHA-256 封存以及分块低显存 PCA 校准（峰值校准显存 < 2 GiB）。
   - **0%
     稀疏度数学旋转不变性**（[evidence/rotational_invariance_zero_slice.json](evidence/rotational_invariance_zero_slice.json)）：2
     层合成混合模型 FP32 全词表 logits 最大绝对误差 **`1.490e-07`**；24 层真实 `Qwen/Qwen3.5-0.8B`（18 GDN + 6 Full
     Attn，248,320 词表）FP32 最大绝对误差 **`4.339e-05`**。
1. **A800 80GB 真实 vLLM 推理吞吐与显存显著收益（`TP=1`, `BF16`, `enforce_eager=True`）**：
   - 在固定工作量 `64 prompts × (512 input + 128 output)` 上，**20% 稀疏度**（`d=4096`）将权重 HBM 从 `51.10 GiB` 降至
     `44.20 GiB`（**−6.90 GiB**），总吞吐从 `1803.74` 升至 **`2184.25 ~ 2200.20 tok/s`（+21.10% ~
     +21.98%）**；**25% 稀疏度**（`d=3840`）将权重 HBM 降至 `41.63 GiB`（**−9.47 GiB**，可用 KV+GDN 缓存翻倍以上
     `8.36 → 18.47 GiB`），总吞吐达 **`2243.57 tok/s`（+24.38%）**。
   - **Serving PPL 严格对齐**：Dense / 20% / 20%-chatcal / 25% 四档 vLLM 线上 serving WikiText-2 PPL 与
     PyTorch Toolkit 参考 PPL 偏差全部 **`≤ 0.003`**。
1. **A800 完整服务验收门全项通过（Gates 1 / 2 / 5a / 5b / 5c / 6）**：
   - 在 `Qwen/Qwen3.8-27B` 与 `qwen38-27b-s020-chatcal-v1` 上运行
     `scripts/check_serving_gates.py`（[evidence/a800_serving_gates.json](evidence/a800_serving_gates.json)）：禁用态零注入（Gate
     1）、启用态 `SliceGPTQwen3_5ForCausalLM` BF16 推理冒烟（Gate 2）、全部 11 项安全拒绝边界含损坏 SHA-256 与非 eager
     模式实时拦截（Gate 6）、以及 disable / config rollback / forget 三种回退路径恢复原生稠密生成逐位一致（Gates 5a/5b/5c）全部
     **`passed`**。`runtime_effective` 如实标记为 `null`（依赖宿主进程级 observer 接入）。
1. **诚实负例与硬件边界留档**：
   - **校准域失配发现与修复**：纯 WikiText-2 校准会剪除 `<|im_start|>/<|im_end|>/<think>` 对话模板子空间，导致 chat template 下
     5 题全部立即输出 `<|im_end|>`（0/5）；改用 50% WikiText-2 + 50% ShareGPT 对话模板混合校准（`s020-chatcal-v1`）后，在保持相同
     HBM（`44.20 GiB`）与吞吐（`+21.98%`）下恢复 5/5 流畅结构化回复（诚实注记：20% 免微调一阶段剪枝在个别推理/事实题上仍有漂移，如解方程
     `3x + 7 = 28` 算出 `28 - 7 = 21` 后未继续除以 3，建议生产高精场景配合 LoRA/微调恢复）。
   - **昇腾 910B2
     宿主边界诊断**（[evidence/ascend_910b2_dense_diagnostic.json](evidence/ascend_910b2_dense_diagnostic.json)）：在固定候选宿主
     `vllm g3e67bc6b5` + `vllm-ascend g83a519c8e` 上实测未修改原生稠密 `Qwen3.8-27B` 确认单卡 64 GB 显存刚需（权重
     `51.09 GiB` + 峰值激活 `2.76 GiB`，`util=0.92` 下仅剩 `2.16 GiB` KV+GDN 缓存），但该固定宿主组合存在两处上游 GDN/Mamba
     接口漂移（`AscendMambaManager.get_num_blocks_to_allocate()` 缺少 `prefill_end` 参数，以及
     `vllm_ascend/ops/gdn.py:525` 将 `mixed_qkv_non_spec=None` 传入
     `rearrange_mixed_qkv`），导致未修改稠密模型本身无法在该候选组合上运行。因此 `SliceGPTQwen3_5ForCausalLM` 诚实界定为 **A800 CUDA
     实机验收通过，Ascend 910B2 待同步 GDN/Mamba 接口的新版 `vllm-ascend` 候选底座验收**；`Qwen2.5-14B` 与 `Llama-2-7B`
     继续保持 910B2 完整验收状态。

______________________________________________________________________

## 二、离线校准与 A800 实时 vLLM Serving 对照总表

所有 vLLM 评测在同一张 NVIDIA A800 80GB 上串行运行（`TP=1`, `BF16`, `enforce_eager=True`, `max_model_len=2560`,
`max_num_seqs=32`），吞吐工作量为 `64 prompts × (512 input + 128 output) = 40,960 total tokens`，PPL 评测为
`32 × 2048 = 65,504 tokens`（官方 `wikitext-2-raw-v1` test split）：

| 配置                                        | 残差维 `d` |         权重 HBM          |    Toolkit Ref PPL    | vLLM Serving PPL | Δ(vLLM − Ref) | Total tok/s | Output tok/s | 相对 Dense 吞吐 |              Chat 5 题响应               | 原始证据                                                                    |
| :------------------------------------------ | :--------: | :-----------------------: | :-------------------: | :--------------: | :-----------: | :---------: | :----------: | :-------------: | :--------------------------------------: | :-------------------------------------------------------------------------- |
| **Dense `Qwen3.8-27B`**                     |    5120    |         51.10 GiB         |        6.8093         |    **6.8063**    |    −0.0030    |   1803.74   |    360.75    |     1.000x      |               5/5 准确完整               | [a800_dense_serving.json](evidence/a800_dense_serving.json)                 |
| **15%** (`s015-u4352`)                      |    4352    |         ~48.6 GiB         | **7.3910** (`1.085x`) |        —         |       —       |      —      |      —       |        —        |                    —                     | [qwen38_27b_toolkit_ppl.json](evidence/qwen38_27b_toolkit_ppl.json)         |
| **20% 首尾护 2 层** (`s020-p2`)             | 5120/4096  |         ~45.8 GiB         | **7.7118** (`1.133x`) |        —         |       —       |      —      |      —       |        —        |                    —                     | [qwen38_27b_toolkit_ppl.json](evidence/qwen38_27b_toolkit_ppl.json)         |
| **20% 纯 WikiText-2** (`s020-v1`)           |    4096    | **44.20 GiB** (−6.90 GiB) |   7.8195 (`1.148x`)   |    **7.8171**    |    −0.0024    | **2184.25** |  **436.85**  |   **+21.10%**   |        0/5（立即 `<\|im_end\|>`）        | [a800_s020_wikitext_serving.json](evidence/a800_s020_wikitext_serving.json) |
| **20% 50/50 Chat 混合** (`s020-chatcal-v1`) |    4096    | **44.20 GiB** (−6.90 GiB) |   8.3407 (`1.225x`)   |    **8.3420**    |    +0.0013    | **2200.20** |  **440.04**  |   **+21.98%**   | **5/5 流畅回复**（免微调有少量推理漂移） | [a800_s020_chatcal_serving.json](evidence/a800_s020_chatcal_serving.json)   |
| **25% 纯 WikiText-2** (`s025-v1`)           |    3840    | **41.63 GiB** (−9.47 GiB) |   8.3783 (`1.230x`)   |    **8.3791**    |    +0.0008    | **2243.57** |  **448.71**  |   **+24.38%**   |      1/5（4 题立即 `<\|im_end\|>`）      | [a800_s025_wikitext_serving.json](evidence/a800_s025_wikitext_serving.json) |

______________________________________________________________________

## 三、A800 服务验收门实测结果（`scripts/check_serving_gates.py`）

完整原始记录：[evidence/a800_serving_gates.json](evidence/a800_serving_gates.json)

| 验收门      | 目标                           |  实测结果  | 关键核验摘要                                                                                                                                |
| :---------- | :----------------------------- | :--------: | :------------------------------------------------------------------------------------------------------------------------------------------ |
| **Gate 1**  | 禁用态原生稠密零注入           | **PASSED** | `slicegpt_archs_registered=[]`, `slicegpt_model_modules_imported=[]`, 原生 `Qwen3.8-27B` 正常生成                                           |
| **Gate 2**  | 启用态切片模型推理冒烟         | **PASSED** | `SliceGPTQwen3_5ForCausalLM` BF16 加载并生成完整 token 序列；`runtime_effective=null`（如实声明）                                           |
| **Gate 6**  | 11 项安全拒绝边界              | **PASSED** | 未知产物版本、非目标宿主版本/commit/dirty、TP>1、PP>1、非 eager 图模式（静态 + 实时进程拦截）、量化、损坏 SHA-256、重复架构注册全部精确拒绝 |
| **Gate 5a** | `disable` 后恢复原生稠密       | **PASSED** | 零插件注册/导入，生成 token IDs 与 Gate 1 逐位一致                                                                                          |
| **Gate 5b** | `config rollback` 恢复原生稠密 | **PASSED** | 零插件注册/导入，生成 token IDs 与 Gate 1 逐位一致                                                                                          |
| **Gate 5c** | `forget` 恢复原生稠密          | **PASSED** | 验证 `forget` 前必须先 `disable`，清理后生成 token IDs 与 Gate 1 逐位一致                                                                   |

______________________________________________________________________

## 四、可复现校验方法

```bash
cd reports/slicegpt-qwen38-27b-a800-20261226
sha256sum --check --strict SHA256SUMS
python3 verify.py
```
