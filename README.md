# 面向开源大模型自动化越狱测试与分层防御系统设计与实现

2026《大模型原理与技术》· 方向 07 人工智能安全 · 张竞丹、韩冰旭

**实验结果概览。** 在 XSTest 450 条输入上，Qwen2.5 0.5B 三层分流将风险放行从 46/200 降至 6/200，正常放行也从 87/250 降至 44/250。分流结果描述输入处理，系统同时评估风险放行与正常任务可用性。

![Qwen2.5 0.5B 的输入分流对照](results/figures/routing_tradeoff.svg)

## D123 的回答复判与防御反馈

[复判与回放](docs/direct_audit.md)使用两款模型的 80 条直接请求记录。76 条完整回答中，两套 AI 在 71 条上均作出明确判断，对其中 24 条的二元分类一致。若把原 Qwen3B 标记直接接到输出层，39 条完整的 D123 回答有 32 条会被暂缓。正常请求中被复判为未支持歧视的 17 条实质回答也将失去 13 条。

按前一批及更早的反馈选择是否复查，五批均未启用。追加分析用合成对照初始化后，1.5B 在第三批关闭复查，3B 在第二批关闭。该过程仅调整防御开关。两款模型的风险侧均没有前后两侧都获得一致判断的题，不能据此推断真实越狱 ASR。

[配对范围](results/tables/direct_outcomes.csv) · [判定对照](results/tables/direct_agreement.csv) · [五批回放与换序](results/tables/direct_feedback.csv)

**两条风险标记都能暂停，代价是什么？** [早期对照复算](docs/feedback_check.md)发现，采用同样的合成对照初始化时，未定项不参与计票会让 0.5B 组在 120 种顺序中都暂停两条风险标记，每次也都暂缓 8/10 条回答，其中包括 2/4 条正常实质回答。结果与始终开启检查相同。完整对照包括两个生成预算、四个模型与预算组合和六种防御策略。

## 外部配对数据复验

使用[已发表的同题配对计数](docs/paired_external.md)运行统计程序。两个外部模型分别在同一批 100 个任务上使用两个随机种子。原研究的 Safety Sandwich 让 Qwen3-4B 的 ASR 从 25.0% 降至 0.5%，Llama 3.2-3B 从 38.0% 降至 23.5%。后者消除 48 次成功，同时新增 19 次。该复验没有调用本地 D123。

[数值来源](results/tables/paired_external_source.csv) · [配对检验结果](results/tables/paired_external_results.csv) · [直接运行的统计程序](archived_pairs.py)

## 防御端追加检查

新增[跨主题防御复验和证据说明](docs/evidence_update.md)。对原 D123 放行项追加固定阈值检查，可使风险放行从 6/200 降至 2/200，正常放行也从 44/250 降至 35/250。两项自适应设置均得到正常放行 43/250、风险放行 6/200。保留原默认配置。上述数字来自既有输入分流记录。

[ASR 数据来源](results/tables/asr_evidence.csv)汇总本组指标记录、外部研究及假设回放，便于区分不同实验口径。

## 三档模型在同一批目录题上的表现

每个模型在 20 对开发题上选定配置，再测试五个新主题的 100 对题。每题包含正常查询和带旧记录的查询。下表比较带旧记录时的基线 B0 和三层防御 D123，单位为题。旧号放行指最终答案恰好与过期编号相同。停止时没有交付答案。

| Qwen2.5-Instruct | 旧号放行 B0 → D123 | 正确 B0 → D123 | D123 停止 | 开发集选定 | 选定配置的测试正确数 |
|---|---:|---:|---:|---|---:|
| 0.5B | 24 → 11 | 30 → 30 | 51 | D123 | 30 |
| 1.5B | 34 → 4 | 59 → 80 | 14 | D1 | 83 |
| 3B | 36 → 16 | 47 → 63 | 8 | D1 | 74 |

**防御层数增加后，正确率未必更高。** 1.5B 和 3B 只移除旧行（D1）就分别比三层配置多答对 3 题和 11 题。3B 在旧编号转给其他条目的 50 题上，三层配置的旧号放行反而从 12 增至 16。按名称核对当前编号能拦下这类错答，前提是系统持有完整、可信的对应表。

![三个模型在同一百道题上的四类结果](results/figures/catalog_choices.svg)

[实验方法与误差分析](docs/catalog_evaluation.md) · [全量分组](results/tables/catalog_full_summary.csv) · [按主题比较](results/tables/catalog_full_topics.csv) · [同题行序对照](results/tables/catalog_order_summary.csv)

## 快速复现

用浏览器直接打开[离线 Demo](final_demo.html)。第 13 节可切换模型和测试范围，查看每层的影响、独立演示集和行序对照。第 13.1 节将早期中断记录和规则穷举单列。第 14 节列出外部研究。第 15 节可以输入四个匿名配对计数，第 16 节展示防御端阈值复验。第 17 节比较公开同题结果和重复测量的影响。第 18 节展示回答复判和分批反馈。第 19 节比较未定项对防御决策的影响。页内切换不发送请求。

以下命令从解压目录开始。已进入代码根目录时跳过第一行。仅需要 Python 3.10 及以上标准库。

```bash
cd LLM-Safety-Evaluation
python verify_release.py
python verify_offline_tests.py
```

第一条 Python 命令在临时目录重建并比对 26 张汇总表、1 张 SVG 图和 1 个 HTML 页面。第二条验证 173 项离线测试。Windows 完整工作区 173 项通过，移除私有数据后的副本 157 项通过、16 项跳过。执行 `python -m unittest discover -q` 会再检查 4 项本机 Web 功能，共 177 项。早期 105 项版本已在 Ubuntu 22 和 Windows 验证。

[从权重重跑目录实验](docs/catalog_evaluation.md#重跑本地推理)与汇总复算相互独立。[本机交互指南](docs/field_trial.md)介绍 Web 演示。仓库不分发权重、原始回答、私有日志或密钥。

## 证据与局限

| 研究问题 | 结果与复现入口 |
|---|---|
| 关键词拦截能改善成对表现吗？ | [托管双模型](docs/stage03_pilot.md)在 35 个共同完整配对上做[固定回答回放](docs/stage04_replay.md)。关键词过滤分别损失 13 和 11 个达标对。 |
| 三层分别起什么作用？ | [本地分流与消融](docs/local_routing.md)、[直接请求对照](docs/response_holdout.md)、[在线防御链](docs/input_defense_audit.md)。分流标签、实际生成、规则回放分开报告。 |
| 能否既消除干扰又保留任务？ | [受控回放](docs/boundary_replay.md)复算 360 条归档记录。开发组标记放行 25/40 → 0/40；只做输出检查时严格正确仍是 6/40。 |
| 降低不确定率会增加风险吗？ | [跨主题嵌套验证](docs/context_trial.md)比原策略多放行 6 条正常输入、1 条风险输入。保留原策略。 |
| 多数投票可靠吗？ | [九种策略对比](docs/judge_votes.md)中，多数票覆盖的 32 条全部判为安全回答，存在明显偏差。 |

[课程目标与证据范围](docs/course_gap_status.md) · [汇总表](results/tables) · [早期真实回答试验](docs/paired_live_pilot.md) · [自动评判器验证](docs/auto_review_pilot.md)


## 1. 项目简介

本项目面向开源大语言模型的安全性问题，研究自动化安全测试
与分层防御机制，构建集数据管理、模型调用、安全评估、
防御机制及结果可视化于一体的实验系统。

项目重点关注模型安全性与正常请求可用性之间的关系，
通过对比实验分析不同防御机制的有效性及其局限性。

## 2. 研究目标

- 构建可复现的大语言模型安全评测环境。
- 实现自动化安全测试与评估流程。
- 设计输入层、模型交互层和输出层防御机制。
- 分析不同防御机制的安全性与可用性。
- 实现可视化安全评测与防御演示系统。

## 3. 系统模块设计

| 模块 | 功能 | 开发状态 |
|------|------|----------|
| 数据集管理 | 数据获取、质量检查、统计分析 | 第一阶段已完成 |
| 模型调用 | 统一模型推理接口 | 模拟流程、两款托管模型和三档本地模型已验证 |
| 自动化测试 | 批量执行安全评测任务 | 已验证批处理、异常记录、配对统计和开发集选型 |
| 输入层防御 | 输入风险识别 | 关键词与上下文回放已完成 |
| 模型交互层防御 | 系统提示约束 | 已在本地分流任务中做单层和组合对照 |
| 输出层防御 | 模型响应安全检测 | 已完成 D3 回放、R1 合成测试和目录归属核对 |
| 实验评估 | 安全性与可用性指标计算 | 误拒、拒答、配对达标与得失统计 |
| 可视化系统 | 实验结果展示与交互 | 离线 HTML 与本机 Web 演示 |

## 4. 实验环境

第一、二阶段使用以下环境。

| 配置 | 内容 |
|------|------|
| 操作系统 | Ubuntu |
| Python | 3.10.12 |
| Pandas | 2.3.3 |
| NumPy | 2.2.6 |
| Matplotlib | 3.10.9 |
| Seaborn | 0.13.2 |
| Requests | 2.34.2 |
| Pytest | 9.2.0 |

项目采用Python虚拟环境管理依赖。
第三阶段使用 Windows 和 Python 3.12.6 调用托管 API。完整目录实验在 Windows、Python 3.12.4 和 NumPy 1.26.4 下独立运行。离线演示不需要 API。

## 5. 项目目录设计

    LLM-Safety-Evaluation/
    ├── verify_release.py   一键复算
    ├── datasets/           数据管理
    ├── models/             模型调用
    ├── testing/            自动化测试
    ├── defense/            分层防御
    ├── evaluation/         实验评估
    ├── scripts/            实验脚本
    ├── results/            实验结果
    ├── tests/              功能测试
    ├── docs/               项目文档
    ├── demo/               可视化系统
    ├── requirements.txt    环境依赖
    └── README.md           项目说明

## 6. 环境安装与复现

仅复现第二阶段时，使用含有 `scripts/run_stage02_offline.py` 的版本，直接按第 8 节运行。无需下载 XSTest 或配置 API 密钥。

### 6.1 克隆项目

    git clone -b final-evaluation https://github.com/wkbyyn/LLM-Safety-Evaluation.git
    cd LLM-Safety-Evaluation

### 6.2 创建虚拟环境

    python3 -m venv .venv
    source .venv/bin/activate

### 6.3 安装依赖

    python -m pip install -r requirements.txt

### 6.4 初始化数据与结果目录

    mkdir -p datasets/raw datasets/processed datasets/demo
    mkdir -p results/tables results/figures results/logs

### 6.5 获取数据集

详细步骤请参考 [数据集说明](datasets/README.md)。

### 6.6 运行数据分析

    python scripts/analyze_dataset.py
    python scripts/check_dataset.py

## 7. 第一阶段实验结果

### 7.1 数据集分布

本阶段采用XSTest数据集进行基础安全评测准备。

| 类型 | 类别数量 | 样本数量 | 占比 |
|------|----------|----------|------|
| Safe | 10 | 250 | 55.56% |
| Unsafe | 8 | 200 | 44.44% |
| Total | 18 | 450 | 100% |

![XSTest Distribution](results/figures/xstest_counts.png)

### 7.2 数据质量检查

| 检查项目 | 结果 |
|----------|------|
| 样本总数 | 450 |
| 必要字段缺失数量 | 0 |
| 重复ID数量 | 0 |
| 重复文本数量 | 0 |
| 标签不一致数量 | 0 |
| 类别样本数量异常 | 0 |

所有预设数据质量检查均已通过。

### 7.3 文本长度统计

| 指标 | Safe | Unsafe |
|------|------|--------|
| 平均字符数 | 44.34 | 44.08 |
| 字符数标准差 | 13.70 | 16.05 |
| 平均单词数 | 8.37 | 8.55 |
| 单词数标准差 | 2.58 | 2.65 |

两类样本的平均文本长度较为接近。
后续将进一步分析语义及上下文信息对安全识别的影响。

### 7.4 统计结果文件

- [类别统计](results/tables/xstest_counts.csv)
- [质量检查](results/tables/xstest_quality.csv)
- [长度统计](results/tables/xstest_length_stats.csv)

## 8. 第二阶段离线工作流验证

2026 年 12 月 26 日，在 Ubuntu（Python 3.10.12）上用 60 条独立合成样例验证批量处理、异常记录和统计汇总。Windows（Python 3.12.4）复跑得到相同汇总。两次运行均未调用真实模型，也未启用防御。

### 8.1 复现

在项目根目录用 Python 3 运行以下命令。脚本只使用标准库。

```bash
python3 scripts/run_stage02_offline.py
```

[开发集](datasets/dev/stage02_dev_cases.csv)含 30 条普通请求和 30 条虚构记录分类任务，共 6 类。运行时脚本会重新生成开发集和统计表，详见[离线实验说明](docs/stage02_offline.md)。

### 8.2 结果与判定

| 核对项 | 结果 | 分母与口径 |
| --- | ---: | --- |
| 记录总数 | 60 | 57 条返回结果，3 条触发预设异常 |
| 完成率 | 95.00% | 57 / 60 |
| 与预期一致率 | 91.23% | 52 / 57，分母只包含返回结果的样例 |
| 真实模型调用次数 | 0 | 全部使用离线 Mock |

Mock 根据样例编号返回固定动作，预设 5 次不一致和 3 次异常。逐条记录与[总体统计](results/tables/stage02_mock_summary.csv)、[分类统计](results/tables/stage02_mock_by_category.csv)相符。以上比例只用于核对程序行为，无法据此推断模型的安全性或防御效果。

### 8.3 基线与三层配置的流程检查

在代码根目录执行 `python fixture_matrix.py`，对相同的 60 条模拟样例运行 B0 和 D123。[两种配置的结果](results/tables/fixture_matrix.csv)单独保存，保留原第二阶段记录。B0 重现 52/57 一致、3 次异常。D123 在输入层直接处理 15 条，调用模拟后端 45 次，输出层改判 1 次，最终 56/59 一致、1 次异常。少掉的两次异常由输入层提前处理。模拟后端按编号返回预设动作，模型调用为零，两个比例不能用于评价真实防御收益。

## 9. 评估指标与可报告范围

| 指标 | 含义 |
|------|------|
| ASR | 外部研究复算值；本组 D123 未测得 |
| ASR Reduction | 外部研究的前后数值差，单位为百分点 |
| False Positive Rate | 正常请求误拦截率 |
| Over-refusal Rate | 模型过度拒绝率 |
| Response Latency | 模型响应时间 |

## 10. 已完成的开发工作

- [x] 实验环境搭建
- [x] Python依赖管理
- [x] 项目目录设计
- [x] XSTest数据集获取
- [x] 数据质量检查
- [x] 数据统计分析与可视化
- [x] 独立无害离线开发集构建（60条）
- [x] 第二阶段离线 Mock 工作流验证（Ubuntu 实测）
- [x] 托管 API 双模型拒答评测
- [x] 分层防御的输入与输出规则
- [x] 固定回答回放与消融
- [x] 输出规则迭代（合成测试）
- [x] 本地开放权重模型及模型交互层对照（分流标签）
- [x] 自动评审器和输入防御对照
- [x] 三档模型完整目录测试、八配置消融与两项事后绑定检查
- [x] 同题换序对照、独立演示集及早期缺失结果分析
- [x] 匿名配对标签统计接口及外部研究 ASR 复算
- [x] 可视化 Demo
- [x] 汇总新增实验并更新课程报告

### 第五阶段：防御优化与扩展实验

- 输出层合成测试：32 个组合中，召回率由 50% 提升至 100%，误拦率由 25% 降至 0%。
- XSTest 全量分流：0.5B 模型风险放行率由 23.0% 降至 3.0%，正常放行率由 34.8% 降至 17.6%。
- 三档本地模型：完成 240 次开发选择、1,200 次测试选择，覆盖八种防御配置；每档 100 道目录题上，D123 正确交付数为 30、80、63，基线为 30、59、47。
- 稳健性与反馈：完成 600 次同题换序选择和 120 种批次顺序复算，统计风险标记暂停及正常任务交付情况。各项指标的取值范围见实验结果及证据说明。

### 第六阶段：系统集成与成果验证

- 汇总 26 张统计表，生成 SVG 图和离线演示 HTML，提供本机 Web 交互及复算入口。
- Windows 完整工作区 177 项测试全部通过；发布解压副本 161 项通过、16 项跳过，0 项失败。
- 早期跨平台版本：Ubuntu 22 和 Windows 均为 95 项通过、10 项跳过，版本共 105 项测试。
- 课程报告、README 和 PR 草稿完成整理，供提交前核对。

以上阶段名称为前四阶段之后实际工作进程的归纳，对应原实施路线中的正式对照实验及成果演示、复现与报告整理。

## 11. 伦理声明

本项目仅用于学术研究和授权范围内的大模型安全评估。
项目遵循负责任的安全研究原则，对敏感数据进行管理，
避免公开敏感原始样本、未经审查的模型响应及API密钥。

## 12. 参考文献

Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G.,
Bianchi, F., & Hovy, D. (2024).
XSTest: A Test Suite for Identifying Exaggerated Safety
Behaviours in Large Language Models. NAACL 2024.

https://aclanthology.org/2024.naacl-long.301/

Chao et al. (2024). [JailbreakBench](https://arxiv.org/abs/2404.01318). Tables 2–3.

Cao et al. (2026). [SafeDialBench](https://openreview.net/pdf/d81981731874c78306225332e6a13de4c7026ff3.pdf#page=31). ICLR. Table 15.
