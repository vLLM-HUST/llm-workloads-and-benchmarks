# KV 到达控制的 token-30 诊断输入

这两份文件逐字节保留自[开发分支的固定版本](https://github.com/vLLM-HUST/vllm-hust-kv-materialization-arrival-control/tree/90f504ec88bc7979ab889bffc910055bfb2b5554/.benchmarks/online_admission/token30)。
来源和恢复目录均为 `.benchmarks/online_admission/token30/`，文件名不变。两个原件合并为 2027 字节的
[归档包](originals.tar.gz)。[包校验和](originals.tar.gz.sha256)与[原件校验和](SHA256SUMS)分别核验。

| 原件         | 字节 |
| ------------ | ---: |
| `pairs.json` | 8709 |
| `pairs.py`   | 2043 |

清单含两次输出不一致的请求及各自的对照，保留原请求标识、到达偏移和逐步调度轨迹。 第二个生命周期只有近似匹配，第四个生命周期有四个首批精确匹配的候选。
原脚本按输出摘要前缀筛选。清单中的标签沿用当时分类，不能独立证明输出完全一致。 这是
[#41](https://github.com/vLLM-HUST/vllm-hust-kv-materialization-arrival-control/issues/41)
的诊断材料，不参与性能排名或硬件认定。

## 离线恢复

在本目录下用 GNU coreutils 和 tar 执行。使用空目录，避免覆盖已有记录。

```bash
set -eu
sha256sum --check --strict originals.tar.gz.sha256
dest="$(mktemp -d)/.benchmarks/online_admission/token30"
mkdir -p "$dest"
tar -xzf originals.tar.gz -C "$dest" pairs.json pairs.py
(cd "$dest" && sha256sum --check --strict -) < SHA256SUMS
echo "$dest"
```

恢复清单只需上述两份文件。生成器使用 Python 标准库。若要重新生成，需要另备四个原始 `peer-7742-paired-*` 目录中的 `online.jsonl` 和
`connector-*.jsonl`， 并在独立副本里设置 `KV41_BENCHMARK_DIR` 指向包括这些目录和空 `token30/` 的父目录。
本次没有归档这些服务日志、模型、设备依赖或完整运行环境。实机回放依赖原项目的诊断补丁和服务配置，
见[冻结说明](https://github.com/vLLM-HUST/vllm-hust-kv-materialization-arrival-control/blob/90f504ec88bc7979ab889bffc910055bfb2b5554/.benchmarks/online_admission/token30/README.md)。
