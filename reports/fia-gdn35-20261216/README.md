# Qwen3.5 双卡 FIA 与 GDN 实验原件

本目录保存[源 PR](https://github.com/vLLM-HUST/vllm-ascend-fia-shared-prefix/pull/2)在[固定提交](https://github.com/vLLM-HUST/vllm-ascend-fia-shared-prefix/tree/8e61a53a6665fec6f64a46afe767af895a6b1269/experiments/gdn35/fg-910b2)中已公开的实验目录。189
个文件，合计 36264434 字节，按原相对路径和 Git 执行位打包。每个原件见 [SHA256SUMS](SHA256SUMS)，15 个分卷见
[PARTS.sha256](PARTS.sha256)。归档不代表硬件认证、正式榜单结果或启用建议。

## 结果与边界

作者使用 Qwen3.5-35B-A3B、BF16、双卡 910B2、TP2、原生前缀缓存和单草稿 MTP。四个数据集共 16
个独立请求，正反序两轮。下表依据已保存记录复算。吞吐分母包含公共种子请求的墙钟时间，分子只计有效输出。种子时间也计入相应热批次的请求延迟。每组 32 次观测，均无长度截断。

| 方案                  | 输出 token | token/s | 请求/s | P95 秒 |
| --------------------- | ---------: | ------: | -----: | -----: |
| 原生 A                |       7735 |  67.457 |  0.279 | 30.499 |
| 页映射与分叉共读 DG   |       7619 | 113.133 |  0.475 | 19.701 |
| 共享掩码与分叉共读 FG |       8143 | 106.742 |  0.419 | 20.310 |

输出长度不同，重复测量未增加独立样本数。短前缀共享掩码有负收益，FG 的 GSM8K 冷启动 P95 上升，热批次 MTP 接受率下降。质量非劣未建立。HBM
来自独立采样窗口，不能直接当作整轮耗时的归因。保留原记录中的失败和边界。

## 恢复与离线复算

在本目录使用 GNU coreutils、tar 和 Python 3.12。恢复到空目录，不安装归档内的 wheel。脚本只复算已保存数据，不启动推理。先验证分卷，再验证拼接包与还原的文件。

```bash
set -eu
sha256sum --check --strict PARTS.sha256
tmp="$(mktemp -d)"
dest="$tmp/experiments/gdn35/fg-910b2"
mkdir -p "$dest"
cat originals.tar.gz.part-* > "$tmp/originals.tar.gz"
echo "cfc7cf8198acacbf8a2a8080ff01340d8ebef4c3fd75dd9feea432ff57931c65  $tmp/originals.tar.gz" | sha256sum --check --strict -
tar -xzf "$tmp/originals.tar.gz" -C "$dest"
(cd "$dest" && sha256sum --check --strict -) < SHA256SUMS
cd "$dest"
sha256sum --check --strict CHECKSUMS.sha256
python3.12 bench/pool.py
python3.12 bench/recompute_model.py n1 z1
python3.12 bench/recompute_device.py
python3.12 bench/report.py
python3.12 bench/table.py results/long.jsonl
echo "$dest"
```

复算无需模型和加速卡。重新推理另需按还原目录内的 SETUP.md 和 METHOD.md 准备固定宿主、权重、数据集和设备。原始提示词、逐题 token 及生成正文未随源 PR
公开，不能从散列重新评分或定位首个分叉。仅对已公开文件承诺逐字节恢复。
