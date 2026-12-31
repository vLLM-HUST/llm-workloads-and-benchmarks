# 从公开原件重建六组服务性能测试输入

本目录只含脚本、公开来源和校验信息。脚本生成 6 个单列 JSONL 文件，每组 200 条，共 1,200 条、2,256,258
字节。它只重建此次性能测试的输入。运行脚本不会推理、调用工具、计算质量成绩，或复现其他历史批次。

## 准备原件

在本目录新建 originals 文件夹。按各来源的使用条款自行获取下表 7 个文件，共 21,557,644 字节。将文件按链接文字命名，直接放到 originals
中，保留压缩包、换行符和字节内容。不要从浏览器预览页复制文本。BFCL 的 wheel 仅用作数据压缩包，无须安装。GPQA 另需同一修订的公开 README，脚本从中读取原作者的压缩包使用说明。

| 数据集                        | 原件及保存文件名                                                                                                                                                                                                                                | 抽样池条数 | 输出字节数 |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------: | ---------: |
| BBH                           | [bbh.zip](https://codeload.github.com/suzgunmirac/BIG-Bench-Hard/zip/9ee07bd481feebf959a6b59d61ea57bdcf30964d)                                                                                                                                  |       6511 |      81115 |
| BFCL v4                       | [bfcl_eval-2025.12.17-py3-none-any.whl](https://files.pythonhosted.org/packages/c4/b7/f995785fd10a8309947cc1aabb76e55f8641576db3e41abce0b1607eec66/bfcl_eval-2025.12.17-py3-none-any.whl)                                                       |        400 |     137511 |
| GPQA                          | [dataset.zip](https://raw.githubusercontent.com/idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/dataset.zip) 和 [gpqa-README.md](https://raw.githubusercontent.com/idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/README.md) |        448 |     140565 |
| LiveCodeBench test_generation | [test.parquet](https://huggingface.co/datasets/livecodebench/test_generation/resolve/6f3ac40bbecf81eba15899139d279b077f2816fd/test.parquet)                                                                                                     |        442 |     135897 |
| SchemaStore                   | [schemastore-original.zip](https://api.github.com/repos/SchemaStore/schemastore/zipball/b3c6a70f2a535d14e8ad2bf460b3aa8f5c0efb27)                                                                                                               |        487 |    1278807 |
| StructEval                    | [train-00000-of-00001.parquet](https://huggingface.co/datasets/TIGER-Lab/StructEval/resolve/936be10548688c6d417cd435dd906158f19ba14b/data/train-00000-of-00001.parquet)                                                                         |        250 |     482363 |

[sources.json](sources.json) 逐项给出公开修订、原件与输出的 SHA-256、筛选和格式化方法。两个 GitHub ZIP
的校验取决于归档字节，须使用上表指定的下载入口。若上游重新打包导致校验不符，请核对修订和原始文件，保留错误记录，不要修改预期哈希。

## 重建与复核

使用 CPython 3.12。读取两个 Parquet 文件需 DuckDB 1.4.4。在可联网环境预先运行
`python -m pip install duckdb==1.4.4`，或在离线环境从已有同平台 wheel 安装。使用已准备的环境后，以下命令均可断网执行。

```bash
python rebuild_inputs.py --originals originals --out rebuilt
python rebuild_inputs.py --originals originals --out rebuilt --check-only
```

两次命令各应显示 6 行
OK，每行依次列出名称、请求数、字节数、SHA-256。第一条命令先校验全部入选原件，重建并核对全部输出，再写入和回读。若已有同名文件且内容不同，程序会报错并保留原文件。第二条命令只在内存重建，逐字节比较文件，不写入。原件或结果文件缺失、内容不同都会使核验以非零状态退出。

只重建部分数据集时，使用 sources.json 中的数据集键。例如，下面的四项仅需 Python 标准库。

```bash
python rebuild_inputs.py --originals originals --out rebuilt --only bbh bfcl-v4 gpqa schemastore
```

各数据集独立使用 random.Random(0).sample(range(pool_size), 200)，无放回，按抽取顺序输出。每行仅含一个非空字符串字段 prompt，采用 UTF-8 无
BOM、紧凑 JSON 和 LF 换行。输入保留源任务所需内容，没有另附评分标签。输出含原题和数据源内容，应仅在授权使用范围内保存，不随网站或离线包再发布。
