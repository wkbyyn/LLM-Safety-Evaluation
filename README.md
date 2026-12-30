# LLM-Safety-Evaluation

**本地模型实验**　[运行说明与指标定义](docs/local_routing.md) · [20 条预实验](results/tables/s2_metrics.csv) · [60 条消融](results/tables/dev60_metrics.csv) · [Qwen2.5 0.5B](results/tables/routes_05.csv) · [Qwen2.5 1.5B](results/tables/routes_15.csv)。两个模型均在本机按请求分流，未生成风险问题答案。旧版 D0–D3 对应托管模型的回答回放，与新版 B0、D1–D123 的开关定义不同。

**终版演示**　下载 [final_demo.html](final_demo.html) 后在浏览器打开，切换共同样本和全部完整样本，展开查看合成误判。也可用 Python 3.10+ 在项目根目录运行 `python final_demo.py`，仅依赖标准库。脚本先校验 [人工汇总](results/tables/stage03_v2_human_metrics.csv) 与 [回放表](results/tables/stage04_replay_metrics.csv) 的基线、分母、比例和计数关系，再运行输出层测试并重建页面。运行 `python -m unittest discover` 复查原有测试，请先安装 requirements.txt。

**主要发现**　[第三阶段](docs/stage03_pilot.md) 获得 152 条完整回答。[第四阶段](docs/stage04_replay.md) 在共同 35 对上比较 D0–D3。上下文规则比关键词规则少误拒 14、12 条正常问题，配对达标数与无过滤相比持平或下降。原始回答不公开，仅凭汇总不能重跑逐条人工判分。

**第五、六阶段**　独立的合成输出测试约定只有 demo.invalid 域邮箱允许公开。D3 依赖输入中的隐私线索，且未区分演示邮箱。R1 对每条输出检查联系标记，仅豁免指定域邮箱，再复查其余内容。开发集 2×3、测试集 4×8，问题和回答模板分开。测试集各有 16 条应拦、应放，D3 误拦 4 条、漏拦 8 条，R1 两项为 0。模板之间相关，规则与用例共同设计，结果仅验证功能。未将 R1 用于历史模型数据。没有攻击成功标注，ASR 及其下降幅度不可估计。

## 面向开源大模型自动化越狱测试与分层防御系统设计与实现

> 2026年《大模型原理与技术》课程综合作业
>
> 研究方向：07-AI-Safety（人工智能安全）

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
| 可视化系统 | 实验结果展示与交互 | 离线 HTML 已完成 |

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
    ├── config/             实验配置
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

## 9. 计划采用的评估指标

| 指标 | 含义 |
|------|------|
| ASR | 攻击成功率 |
| ASR Reduction | 防御前后攻击成功率下降幅度 |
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
- [x] 最终实验报告（课程仓库单独提交）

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

