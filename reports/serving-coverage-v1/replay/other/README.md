# 重建 Sonnet、ShareGPT V3、BurstGPT 和 WildChat 输入

脚本从自备原件离线重建四组服务性能请求，每组 200 条。这里不提供用户对话、已生成的请求、模型文件或仓库访问凭据。重建输入不会启动模型、计算质量成绩或重放完整的线上到达过程。

## 备齐原件和依赖

请按各项目的使用条件取得所需文件。将表中列出的文件按所示名称保存在 originals 目录。链接指向公开来源或项目说明，公开项目页不保证原始数据可匿名取得。输入文件以
[sources.json](sources.json) 的 SHA-256 为准。若无权使用某项原件，使用 --only 选择其他项目即可。

| 数据集键       | 原件与来源                                                                                                                                                          | 生成规则                                                                                                                                                                                                               |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sonnet         | [sonnet.txt](https://github.com/vllm-project/vllm)                                                                                                                  | 使用 vLLM 0.23 SonnetDataset，seed=0，input_len=550，prefix_len=200，output_len=256，return_prompt_formatted=False，生成 200 条。长度参数为生成器设置。                                                                |
| sharegpt-v3    | [ShareGPT_V3_unfiltered_cleaned_split.json](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)                                              | ijson 3.5.1 按原序取前 200 条满足条件的首轮用户正文。至少两轮，首轮 from=human，首轮长度 4–1,024，第二轮至少 4 个 token，不加特殊 token。仅使用自行合法取得且哈希一致的原件。                                          |
| burstgpt-trace | [BurstGPT_3.csv](https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv)                                                                           | pandas 3.0.5 筛选 GPT-4、输出长度为正、输入长度 4–32,000 的记录。sample(n=200, random_state=0) 后按输入长度确定性生成 token ID 并用 35B 分词器解码。两个受测模型共用文本。只回放长度，无用户原文、到达时间或完整会话。 |
| wildchat       | [train-00000-of-00006.parquet](https://huggingface.co/datasets/allenai/WildChat/resolve/f66566ceaaeb619dd98ffb0f3bf3ce1f86775ac4/data/train-00000-of-00006.parquet) | PyArrow 25.0.1 按首分片原序排除会话级 toxic 或 redacted，首条 role=user 且 content.strip() 非空、原文不超过 18,000 个 UTF-8 字节。取前 200 条，保留首尾空白。                                                          |

- Sonnet 使用 vLLM 0.23 版本中的 benchmarks/sonnet.txt 及相同版本的 SonnetDataset。以实际分发的文件哈希确认版本。使用保留原换行符的文本原件。
- ShareGPT V3 仅记录公开项目线索，固定版本以原件哈希为准。未确认该文件的再分发许可。
- Sonnet、ShareGPT V3、BurstGPT 共用 [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
  的分词器。将完整的分词器和配置文件置于 tokenizer 目录，使用 transformers 5.5.4。脚本会核对 tokenizer.json 的
  SHA-256，仅读取本地文件。无需准备模型权重。WildChat 可单独重建，无需分词器。
- 按表中版本准备选中项的 Python 依赖。可分环境、按项运行。BurstGPT 第 i 个样本用 (i + j) % vocab_size 作为第 j 个 token 的 ID，i 和 j 均从
  0 开始。解码后再分词的实际长度可能有变化。脚本不会将请求数、响应长度或请求间隔解释为线上轨迹。

## 运行与复核

在本目录执行以下命令，示例中的目录均可自行指定。

```bash
python rebuild_inputs.py --originals originals --tokenizer tokenizer --out rebuilt
python rebuild_inputs.py --originals originals --tokenizer tokenizer --out rebuilt --check-only
```

单独重建一个数据集时可直接传入原文件名。例如，只需本地 Parquet 原件和 PyArrow 即可重建 WildChat。

```bash
python rebuild_inputs.py --only wildchat --source originals/train-00000-of-00006.parquet --out rebuilt
python rebuild_inputs.py --only wildchat --source originals/train-00000-of-00006.parquet --out rebuilt --check-only
```

没有原始数据、但持有已生成的 JSONL 时，可单独做文件完整性核验。

```bash
python rebuild_inputs.py --out rebuilt --verify-output-only
```

默认和 --check-only 均从原件重建并检查输出哈希，成功时显示 OK REBUILT。默认命令在验证通过后补写缺少的文件，遇到已有不同内容时退出并保留原件。--check-only
只读已有文件并核对字节。--verify-output-only 仅检查结果文件的 SHA-256、行数、UTF-8 格式和字段，显示 OK
OUTPUT_ONLY，不能据此宣称已从原件复现。每行输出均包含文件名、请求数、字节数和 SHA-256。

JSONL 采用 UTF-8 无 BOM、LF 结尾。每条记录仅含 prompt 字符串字段，保留 Python json.dumps
的默认分隔空格，ensure_ascii=False。结果可能含对话原文，应保留在获准的本地环境。
