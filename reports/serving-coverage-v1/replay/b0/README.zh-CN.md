# 从自备源文件重建固定请求

以下三个短请求集供独立补测使用，每组 200 条，衡量服务性能。历史截图没有保留逐条输入，无法据此确认两次请求完全相同。结果不能当作学科准确率、多轮对话质量或完整训练集测试。

[inputs.json](inputs.json)
按数据集键记录源文件链接、固定版本、仓库内路径、文件大小、SHA-256、抽样规则、跳过的空行号和输出摘要。请依照上游条款自行取得对应版本的文件。向脚本传入原始数据文件，避免误用 Git LFS
指针、页面 HTML 或重新打包的 Parquet。脚本不联网，也不打印题文。请在本地妥善保存原件和生成的请求文件，勿公开原始对话。

| 数据集键       | 源文件                                                                                    | 取样                                                                   |
| -------------- | ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| gsm8k          | [OpenAI](https://github.com/openai/grade-school-math) 主测试集 test.jsonl                 | 依文件顺序取前 200 道 question，不附带解答和示例                       |
| ultrachat-200k | [HuggingFaceH4](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) 的 test_gen | 首分片依序取首条消息为用户且正文非空的前 200 份，保留正文原文          |
| wildchat-4.8m  | [AllenAI](https://huggingface.co/datasets/allenai/WildChat-4.8M) 的 train                 | 首分片依序取前 200 份首条用户消息，跳过 7 份空白首条消息，保留正文原文 |

三组均按文件顺序、不去重。WildChat-4.8M 的 200 次请求包含 177 个不同的首轮正文，重复项按原始频次保留。另两组各有 200 个不同的正文。

GSM8K 另与清单所列的 OpenAI 主测试集 Parquet 逐条比对，1,319 条问题及顺序全部一致。重建命令读取 JSONL 原件。

使用 Python 3.10 或更高版本。GSM8K 仅需标准库。读取 Parquet 的两组已用 duckdb 1.4.4 核对，可提前安装同版依赖。下列示例假设源文件放在脚本当前目录下的
originals 文件夹，以源文件名命名。

```sh
python rebuild_inputs.py gsm8k originals/test.jsonl --out private_inputs
python rebuild_inputs.py ultrachat-200k originals/test_gen-00000-of-00001-3d4cd8309148a71f.parquet --out private_inputs
python rebuild_inputs.py wildchat-4.8m originals/train-00000-of-00086.parquet --out private_inputs
```

省略 `--out private_inputs` 时只校验。输出按数据集键命名为同名 .jsonl，每行一个仅含 prompt 字段的 JSON 对象，UTF-8 编码，LF
换行，末行也有换行。程序会核对输入、选取顺序、输出字节数和 SHA-256，拒绝覆盖内容不同的文件。

默认校验整个源文件。原实验对 GSM8K 计算了整文件摘要。两份 Parquet 的整文件摘要来自上游 LFS
元数据，实验只读取并校验了覆盖首个行组和文件尾部的字节区间。若持有按原始文件大小及相同偏移保存的这些片段，可以给对应 Parquet 命令附加
`--ranges-only`。此时只核对记录的区间和完整输出，不能据此断言已校验整个源文件。

## InfiniteBench 的 32K 服务诊断

[infinitebench 的取样清单](math_find.json) 记录了上游文件、SHA-256、模型对应的分词器摘要、输出文件和固定版本的算法依据。原始数据集的 12 个子任务各取开头 3
条时，两个分词器测得的最短纯上下文均有 54,102 个 token。此抽查只涉及开头 36 条，不推断全集的长度下界。

从上游 math_find 的 350 条原题中按文件顺序选开头 200 条，按
[上游提示词](https://github.com/OpenBMB/InfiniteBench/blob/51d9b37b0f1790ead936df2243abbf7f0420e439/src/eval_utils.py#L328-L338)
组织问题。使用各自模型的 tokenizer.json 编码后，按
[上游保留首尾的算法](https://github.com/OpenBMB/InfiniteBench/blob/51d9b37b0f1790ead936df2243abbf7f0420e439/src/eval_chatglm.py#L26-L45)
取首尾各 15,872 个 token 再解码。31,744 的输入上限是本次补测为 32,768 窗口选定的预算，另留 1,024 供模板及输出。逐条复编码后两版均为 31,743 至 31,744
个 token。中间数字已经删去，不能据此评价原题答案或长上下文能力。

使用 Python 和 tokenizers 0.21.4。按对应模型准备分词器，在脚本目录执行如下命令。默认只校验，指定输出目录时额外保存请求文件。

```sh
python rebuild_math_find.py 14b originals/math_find.jsonl originals/14b/tokenizer.json --out private_inputs
python rebuild_math_find.py 35b originals/math_find.jsonl originals/35b/tokenizer.json --out private_inputs
```

两个模型分别使用 infinitebench-14b.jsonl 和 infinitebench-35b.jsonl。每个文件都是 200
行，分词结果不同，两版请求文件不可替换。若上游主分支分词器已更新，请按清单里的 SHA-256 选择匹配的文件。
