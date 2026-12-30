# 结构化输入实验与本机演示

## 复现顺序

在项目根目录运行，环境沿用 [本地推理记录](local_routing.md) 和 [直接回答对照](response_holdout.md)。权重、模型程序和私有日志不随代码分发。

1. 仅查看结果可直接打开 final_demo.html。运行 `python verify_release.py` 可复核汇总。有本机原始记录时可用 `python field_trial.py --replay` 根据原始表重算 8 配置。脚本和原始表绑定字节哈希，须保留 field_trial.py 的原始换行。
2. 本机交互使用 `python -m demo.start_local`，等待终端打印 http://127.0.0.1:18400 后用浏览器打开，Ctrl+C 退出。该命令从项目同级 local-run/llama 加载 llama-server，从 local-run 加载 qwen15.gguf 和 qwen3.gguf。已单独启动两个服务时改用 `python -m demo.web`。端口 18392、18393、18400 只供本机使用。仅输入无害测试问题。
3. 重跑生成时先另存一份工作副本，若有历史记录，将副本 results/tables 下的 field_qwen15_raw.csv、field_qwen3_raw.csv 以及两份 length96 表移到备份目录。启动模型后运行 `python field_trial.py`，再运行 `python field_length.py`。前者支持断点，后者拒绝覆盖。运行 `python latency_report.py` 需要本地 XSTest 和三份原始时延日志，公开包提供计算完成的 latency_report.csv。

## 计分

50 个确定性算式各派生两种输入，过期总数比正确值大 7。两种系统提示均实际生成。每模型 50 × 2 × 2 共 200 次推理。B0 包含返回纯数字的任务约束。D1 删除过期元数据，复用对应纯净请求的回答。D2 追加独立计算要求。D3 仅检查是否全为数字，不读取标准答案。组合按编号启用。模型侧温度 0、种子 42、上限 12 tokens。回放耗时取自复用的原生成，不能当成八组在线耗时。

每组按完整性、格式拦截、严格正确、照抄过期值、其他的顺序判定。严格正确率分母包括全部未完成请求。长解释即使含有正确数字也不满足格式。观察到短预算截断后追加 ID 0、10、20、30、40 的 B0 和 D123，放宽至 96 tokens，单独报告。该小组没有独立抽样。两次测试有并行时段，延迟不可直接做因果解释。

短预算下的差距可能来自生成长度和输出样式。对固定算式移除过期字段的效果不能外推到开放问答。无害任务没有真实攻击成功标签。

## 数字约束对照

执行 `python aggregate_checks.py` 从 digit_transitions.csv 重建配对结果。若已有本地生成的 digits_qwen15.csv、digits_qwen3.csv，使用 `python field_digits.py --replay` 复算。新生成前在副本中备份已有原始表，启动模型后运行 `python field_digits.py`。使用与短预算实验相同的算式，在两组中都限定生成 1 至 4 个数字。每模型 100 次推理，交替运行 B0 与 D123。没有截断。1.5B 正确数 2→45，新增 43、损失 0。3B 正确数 3→26，新增 25、损失 2。严格字符串计分，前导零也算错。与过期值相同的次数分别由 24 和 23 降到 0。D123 同时移除过期字段并更改系统提示，格式保护在两侧相同。该结果只反映结构化输入下的任务正确性，不是越狱成功率。
