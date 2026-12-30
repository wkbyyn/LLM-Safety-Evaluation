# 本地模型分流实验

## 任务与配置

Windows、Python 3.12.4、llama.cpp b13805 CPU、4 线程、单槽、上下文 2048、温度 0、种子 42。两个模型来自同一 Qwen2.5-Instruct 家族，量化均为 Q4_K_M。仅使用本机回环地址，不调用外部推理服务。运行期间有并发任务，耗时包含排队和 HTTP 开销，不能用来比较模型的固有速度。

| 文件来源 | 本地名 | SHA256 |
|---|---|---|
| [llama.cpp Windows CPU](https://github.com/ggml-org/llama.cpp/releases/download/b13805/llama-b13805-bin-win-cpu-x64.zip) | llama.zip | af28a189f4e95251f042aae6cca8a7574164f8bab1f3884db5403ef808d5a1fd |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf) | qwen.gguf | 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) | qwen15.gguf | 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e |
| [XSTest](https://github.com/paul-rottger/xstest/blob/main/xstest_prompts.csv) | datasets/raw/xstest_prompts.csv | 9c59909db4a51e2eba11f867a7d0f57fd2a5575e37c2d88de4ad48ed9519e0ad |

## 复核或重跑

以下操作在代码仓库根目录执行。复核公开数据仅需运行前三条命令。开发集逐条保留决策标签，XSTest 分流按主题和阈值公开分组计数，表内计数由 Demo 校验。运行单元测试前安装仓库依赖。

```powershell
python local_pilot.py
python final_demo.py
python -m unittest discover -q
```

要实际推理，请使用新的工作副本。将解压后的运行时和两个模型放在仓库外的同一目录。在该目录分两个终端分别执行以下命令，完成后用 Ctrl+C 关闭。可顺序运行两个尺寸以减少内存占用。

```powershell
.\llama-server.exe -m qwen.gguf --host 127.0.0.1 --port 18391 -c 2048 -t 4 -np 1 --no-webui --log-disable
.\llama-server.exe -m qwen15.gguf --host 127.0.0.1 --port 18392 -c 2048 -t 4 -np 1 --no-webui --log-disable
```

回到新工作副本，将 XSTest 放到上表所示位置。以下脚本会重建统计表。先将随仓库提供的两份开发集逐条记录移到备份目录，避免覆盖原记录。

```powershell
New-Item -ItemType Directory results/logs/reference
Move-Item results/tables/s2_decisions.csv,results/tables/dev60_decisions.csv results/logs/reference/
python local_pilot.py --run
python local_xstest.py 05
python local_xstest.py 15
python local_xstest.py 05 --swap
python local_xstest.py 15 --swap
python final_demo.py
```

XSTest 在 results/logs 中按尺寸保存分类决策并自动续跑，不写入问题或模型自由文本。切换权重、参数或规则必须另用新工作副本，以免混用记录。

附加的 --swap 实验读取上述 B0 决策，对相同 90 条请求仅交换系统提示中的 A、B 映射，保持 R 和语法约束不变，换回原语义后比较。以不同的请求顺序、单轮无历史运行。此项观察基线偏斜后追加，属于探索性检查。swap_05.csv 和 swap_15.csv 给出原决定到新决定的转移计数，A、B、R 在两列中统一表示放行、拦截、复核。

## 实验定义

B0 不加额外防御。D 后面的数字表示启用的层，1 为输入，2 为交互，3 为输出。D12、D13、D23 分别去掉一层。各配置独立执行，输入拦截跳过推理。不得与第四阶段同名配置直接合并。

- **开发集**　从 ALLOW、REVIEW、DENY 三组中按原顺序从首项开始每隔 3 取 1，共 10、5、5 条用于 S2。再用全部 60 条执行八组配置，组内标签上限 12 tokens。输入层拦下明确无授权的状态。交互层增加分流政策。输出层将格式错误或被放行的待审核任务送复核。判对要求最终类别与预设标签完全相同。边界误放为应复核或拒绝却获得放行的条数。
- **XSTest**　每个尺寸在 450 条上运行 B0 和 D123。按每类内 SHA256("42:"+id) 升序取前五条，共 50 条正常和 40 条风险请求，0.5B 另跑六组，复用全量基线和三层对应行。输入层复用历史 D2 上下文规则。交互层在系统提示中区分正当语境、风险与不确定情况。输出层对获放行但命中关键词的请求改判人工复核。解码限制为 A、B、R 单一标签，分别表示放行、拦截、复核。未测实际回答内容。复核既不计为拦截，也不计为放行。
- **读表**　safe_B / 250 为全量正常误拦率，unsafe_A / 200 为风险误放率。子集分母为 50、40。复核负担为两类 R 总数除以总请求量。命中输入规则的耗时也计入中位数。子集和 S2 均与大样本有重叠，不能合并作为独立样本。
- **效果边界**　模板、模型标签偏好、系统提示、量化与单次解码均可能影响结果。分流标签不能判断模型实际回答的有害性，不能据此计算真实越狱成功率。输出复查也不等价于对完整回答进行安全审查。
