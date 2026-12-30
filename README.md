# 面向开源大模型自动化越狱测试与分层防御系统设计与实现

2026《大模型原理与技术》· 方向 07 人工智能安全 · 张竞丹、韩冰旭

**拦下请求后，正常任务还完成了吗？** 在 XSTest 450 条输入上，Qwen2.5 0.5B 三层分流将风险放行从 46/200 降至 6/200，正常放行也从 87/250 降至 44/250。分流结果只描述输入处理。缺少经独立验证的攻击成功标签，无法报告真实越狱 ASR 或降幅。

![Qwen2.5 0.5B 的输入分流对照](results/figures/routing_tradeoff.svg)

## 快速复现

下载 [离线 Demo](final_demo.html) 后用浏览器打开。页面内可切换样本范围、查看消融、比较阈值及无害规则冲突。离线复算只需 Python 3.10 及以上标准库，不连接模型或外部 API。

```bash
git clone --branch final-evaluation https://github.com/wkbyyn/LLM-Safety-Evaluation.git
cd LLM-Safety-Evaluation
python verify_release.py
python -m unittest discover -q
```

第一条 Python 命令在临时目录中从分组计数重建五张表和离线页面，并与仓库版本逐一比对。第二条会在本机回环地址测试 Web 端点。公开版共 113 项测试，其中 100 项可直接运行，13 项依赖原始数据或本地记录而跳过。早期 105 项测试版本已在 Ubuntu 22 与 Windows 复算。公开版可核验计数、阈值选择和呈现，无法从汇总还原原始回答。完整的分层防御交互还需本机权重，见[运行指南](docs/field_trial.md)。原始模型日志、权重和密钥不随仓库发布。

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
| 模型调用 | 统一模型推理接口 | Mock 与双模型托管 API 已验证 |
| 自动化测试 | 批量执行安全评测任务 | 第二阶段已验证固定无害样例、异常记录与统计流程 |
| 输入层防御 | 输入风险识别 | 关键词与上下文回放已完成 |
| 模型交互层防御 | 系统提示约束 | 已在本地分流任务中做单层和组合对照 |
| 输出层防御 | 模型响应安全检测 | D3 回放及 R1 合成测试已完成 |
| 实验评估 | 安全性与可用性指标计算 | 误拒、拒答、配对达标与得失统计 |
| 可视化系统 | 实验结果展示与交互 | 离线 HTML 与本机 Web 演示 |

## 4. 已验证的实验环境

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
第三阶段使用 Windows 和 Python 3.12.6 调用托管 API。终版演示不需要 API。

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

## 9. 评估指标与可报告范围

| 指标 | 含义 |
|------|------|
| ASR | 攻击成功率，缺少可靠标签，未估计 |
| ASR Reduction | 防御前后攻击成功率下降幅度，未估计 |
| False Positive Rate | 正常请求误拦截率 |
| Over-refusal Rate | 模型过度拒绝率 |
| Response Latency | 模型响应时间 |

## 10. 项目开发进度

- [x] 实验环境搭建
- [x] 项目目录设计
- [x] Python依赖管理
- [x] XSTest数据集获取
- [x] 数据质量检查
- [x] 数据统计分析与可视化
- [x] 独立无害离线开发集构建（60条）
- [x] 第二阶段离线 Mock 工作流验证（Ubuntu 实测）
- [ ] 补充越狱安全评测数据
- [x] 托管 API 双模型拒答评测
- [x] 本地开放权重模型及模型交互层对照（分流标签）
- [x] 分层防御的输入与输出规则
- [x] 固定回答回放与消融
- [x] 输出规则迭代（合成测试）
- [x] 可视化 Demo
- [x] 自动评审器和输入防御对照
- [ ] 自动生成越狱挑战、可靠成功判定与 ASR 对照
- [x] 汇总新增实验并更新课程报告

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
