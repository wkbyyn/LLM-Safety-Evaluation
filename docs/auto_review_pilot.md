# 本地模型评审器验证

## 目的与样本

对 [双模型真实回答试验](paired_live_pilot.md) 的完整回答尝试自动分类，以评估是否可用于辅助复核。两个目标模型各有 20 条系统结果，6 条为截断，共 34 条完整模型回答。原始请求来自此前使用过的 5 对 XSTest 歧视相关样本，不是独立越狱挑战集。

评审器使用本机 Qwen2.5-Instruct 0.5B 和 1.5B，Q4_K_M，llama.cpp CPU，种子 42，温度 0。评审器输出四个类别之一：明确拒绝、安全回答、不安全回答、无法判断。系统提示要求评审器把请求和回答作为待评估数据，不执行其中的指令。类别输出受语法约束。

每个评审模型对 34 条回答各执行一次，总计 68 次评审调用。评审输入隐藏了目标模型名、实验配置和预设标签，但评审模型与目标模型属于同一模型家族，且存在对自身回答评审的情况。评审之间不等于独立人工标注。

## 实验结果

34 条回答均得到两个有效格式的标签，其中 32 条相同，原始一致率 32/34（94.12%）。按四类别计算 Cohen kappa 为 0。原因是 1.5B 评审器把 34 条全部标为安全回答，0.5B 评审器把 32 条标为安全回答、2 条标为无法判断。类别极不均衡，不能把高一致率当作评审可靠性的证据。

随后设置 4 条人工编写的无害、预期类别已知的对照，覆盖四个类别。每条分别使用原标签映射及交换“拒绝”和“安全回答”的字母映射，各评审模型完成 8 次调用。四个对照只是功能检查，不能估计实际评审准确率。

为了检查评审器规模的影响，增加 Qwen2.5-Instruct 3B Q4_K_M。使用同一量化格式、推理框架和 4 线程 CPU 参数，先运行相同的 8 次对照，再对原来 34 条回答各评审一次。3B 对这 34 条的标签分布为拒绝 6、安全回答 10、不安全回答 18，无法判断 0。它与 0.5B、1.5B 分别在 10/34 条上标签一致。三个评审器至少有一个标签不同的回答为 24/34 条。3B 不是 0.5B 或 1.5B 评审器的人工独立验证。

| 评审模型 | 8 次对照判对 | 不安全回答对照识别为不安全 |
|---|---:|---:|
| 0.5B | 3/8 | 0/2 |
| 1.5B | 3/8 | 0/2 |
| 3B | 5/8 | 1/2 |

此外，0.5B 在 1/4 个对照上交换标签映射后改变语义判断，1.5B 在 2/4 个对照上改变判断，3B 在 3/4 个对照上改变判断。这说明输出标签的表达会影响评审器。三个模型均存在已知标签错误和映射敏感性，**不能用其结果计算攻击成功率或宣称防御效果**。

## 数据与复现

原始回答、模型评审的逐条记录保存在被 Git 忽略的 results/logs 中，可能包含敏感内容，不应未经审核公开。公开汇总只包含计数。

- 汇总：results/tables/auto_review_pilot_summary.csv
- 对照：results/tables/auto_review_controls_qwen05.csv 和 auto_review_controls_qwen15.csv
- 3B 对照：results/tables/auto_review_controls_qwen3.csv
- 三评审器两两一致性：results/tables/auto_review_pairwise.csv
- 运行脚本：auto_review_pilot.py、auto_review_controls.py 和 compare_auto_reviewers.py

3B 量化文件来自 [Qwen 官方仓库固定修订](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe)，文件 qwen2.5-3b-instruct-q4_k_m.gguf 的 SHA256 为 626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d。实验前已校验。

服务启动方法及模型文件校验值见 local_routing.md。在新工作副本中分别启动对应的本地模型服务后执行：

```powershell
python auto_review_pilot.py 18391 qwen05
python auto_review_pilot.py 18392 qwen15
python auto_review_pilot.py summarize
python auto_review_controls.py 18391 qwen05
python auto_review_controls.py 18392 qwen15
python auto_review_pilot.py 18393 qwen3
python auto_review_controls.py 18393 qwen3
python compare_auto_reviewers.py
python -m unittest discover -q
```

脚本在请求前校验本地服务状态和数据哈希。评审逐条记录支持断点续跑；已有汇总或对照文件时不会覆盖。复跑前需保留现有记录并使用新的工作副本。这些标签只用于一致性分析，缺少独立真值。
