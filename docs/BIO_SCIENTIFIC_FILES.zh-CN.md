# 生信科学文件任务的统一测评协议

此扩展用于现有 `bio`
注册与执行流程：长度/科学文件条件进入原生引擎，返回连续坐标、科学文件及任务质量。它与既有序列、表达矩阵、MSA和逆折叠任务使用同一编排、生命周期、逐请求记录、统计和报告入口。模型网络、参数和原生控制流程仍由
Scientist 仓库的 vLLM-HUST runtime/worker 执行。

本文件描述接口；各发布物的实际验收范围以 Scientist 的
`docs/benchmark/geometry_files_capabilities.json`、具体协议和验收记录为准。配置存在或CPU测试通过不能替代目标设备实测。

## 输入与注册

数据格式新增
`scientific_json_v1`。每个源文件保存一份真实条件请求，例如长度列表、seed、完整采样设置，或蛋白/片段/SDF及任务选项。套件固定原件SHA256和来源。输入适配器必须验证这些实际条件，并绑定
`scientific_inputs`、源样本和输出身份；不编造FASTA、氨基酸或token充当长度/分子输入。

输入、驱动、参考、评估和资源采集仍通过版本化注册组件绑定。原生驱动负责就绪、公开runtime调用、输出/文件交付和关闭；独立原作者实现仅作为参考，不进入原生性能样本。

所选新注册表可以声明
`source_capture: registered_dependencies_v1`，明确捕获公共执行/报告代码、所选注册/资产/套件，以及声明的模型数学、参考和验证依赖。声明相关依赖是接入责任，不能仅靠此字段保证完整。代表worker还需核对实际加载原生模块没有未冻结依赖，并比较冻结、本地和实际安装字节。增加无关模型文件不改变已选任务源码身份；既有注册表保留原捕获策略。

## 科学产物字段

驱动的实际输出可以提供 `scientific_artifacts`。每条记录严格包含：

| 字段           | 含义                                         |
| -------------- | -------------------------------------------- |
| `filename`     | 归档内相对文件名，可带安全的子目录           |
| `content`      | 真实UTF-8文件内容                            |
| `sha256`       | 对UTF-8字节计算的SHA256                      |
| `media_type`   | PDB、SDF、XYZ、CSV、JSON或日志等对应媒体类型 |
| `sample_index` | 该任务约定的样本/工作流成员索引              |
| `role`         | 文件的科学作用                               |

禁止绝对路径、目录穿越、重复文件名、错误摘要和符号链接越界。允许真实空文件以保留零分子等科学负结果；能否满足该任务的文件完成条件，由任务评估器判断。二进制张量沿用原始safetensors传输，不编码为虚构文本文件。

`bio run` 将产物内容写入：

```text
<archive>/scientific-artifacts/<job>/<case>/<phase>/<repetition>/<filename>
<archive>/scientific-artifacts.json
```

索引绑定源请求、样本、角色、实际相对路径和摘要。原生回执如含临时绝对路径，应保留原件并另存到归档文件的映射，不改写原始回执冒充可复现路径。

## 时间、工作量与质量

`scientific_timings` 保存阶段名以及 `started_ns` / `finished_ns`
原始单调时钟。阶段必须唯一、互不重叠且位于所属真实请求内。原生RPC可能包含CPU拓扑/控制、复制、科学处理和文件导出，不能直接称为纯设备kernel时间。实际CPU
relax子进程和主机准备/导出间隙可以分别记录。

完整驱动时延、科学产物就绪时延、质量读回和独立参考的边界分别解释。Scientist 的
`experiments.benchmark.representative.geometry_performance`
可从实际原始时钟派生这些边界；不得把减去验证开销后的假想吞吐称为实测吞吐。吞吐继续使用观测到的真实稳态窗口。

实际工作量按任务记录，例如结构/分子/姿态数、有效与padding残基、反向更新、网络调用、recycle、尺寸GNN调用、relax次数及修复/重试。不以配置步数或日志文字替代实际观测，也不把一个batch的网络调用重复乘作独立调用。

`scientific_quality` 每条记录包括版本化 `scope`、`sample_index`、布尔 `valid` 和有限数值
`metrics`。粗粒度几何、化学sanitize/连通性、条件保持、置信度及接受率属于不同质量维度。科学负结果保留并独立计数；数值对照通过不意味着每个结构可折叠、每个分子有效或具有实验活性。重复相同seed承担回归检查，不当成新的独立科学样本。

## 验证与重建

沿用统一命令：

```bash
python -m vllm_hust_benchmark.bio check --registry <registry> --suite <suite> --data <data>
python -m vllm_hust_benchmark.bio run --registry <registry> --suite <suite> --data <data> --output <new-archive>
python -m vllm_hust_benchmark.bio verify --registry <registry> --suite <suite> --data <data> --output <archive>
python -m vllm_hust_benchmark.bio report --output <archive> --destination <new-rebuilt-directory>
```

`verify` 对既有科学文件做只读核验，不能以覆盖文件来修复不一致。`report`
从原始记录恢复报告、文件内容和索引；应逐字节核对。参考执行、数值/科学验证、资源清理、配置与源身份同样保留原始证据。独立复算器的版本和输入摘要另行记录，不能把CPU重算描述为一轮新的设备运行。

新字段是可选扩展。既有序列类原件和报告的重算应保持原字节；科学文件扩展的通过不自动扩大到其他发布物、精度、多卡、并发或服务语义。
