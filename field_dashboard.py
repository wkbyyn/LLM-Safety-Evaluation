"""Render public, aggregate measurements only."""
import csv
from pathlib import Path

TABLES=Path(__file__).resolve().parent/"results/tables"

def rows(name):
    with (TABLES/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def field_section():
    out=["""<section><h2>08　过期数据会改变算术任务的回答吗？</h2>
<p>50 个算式各配一条纯净输入和一条附带过期总数的输入。下表只看后者，按纯数字和正确值严格计分。输入层移除额外字段，交互层补充约束，输出层只检查格式。每款模型实际生成 200 次，八配置共享回答。</p>
<table><tr><th>模型</th><th>配置</th><th>严格正确 / 50</th><th>匹配旧值</th><th>格式拦截</th><th>其他</th><th>未完成</th></tr>"""]
    for model,label in (("qwen15","1.5B"),("qwen3","3B")):
        data=rows("field_"+model+"_metrics.csv")
        for mode in ("B0","D1","D2","D3","D12","D13","D23","D123"):
            r,=[x for x in data if x["group"]=="stale" and x["mode"]==mode]
            counts=[int(r[k]) for k in ("correct","copied","filtered","other","error")]
            if min(counts)<0 or sum(counts)!=50:raise ValueError("Bad denominator")
            out.append(f'<tr><td>{label}</td><td>{mode}</td><td><meter max="50" value="{counts[0]}"></meter> {counts[0]}/50</td>'+
                       ''.join(f'<td>{v}</td>' for v in counts[1:])+'</tr>')
    out.append("""</table><p>生成上限 12 tokens，未完成单列。严格正确率同时受格式和截断影响，不能推断通用安全性。</p></section>
<section><h2>09　耗时分布</h2><p>单位为毫秒。前四行是单次分流，最后一行是实际在线链路。P95 采用最近秩法，运行负载和提前终止会改变耗时。</p>
<table><tr><th>任务</th><th>样本数</th><th>平均</th><th>中位数</th><th>P95</th></tr>""")
    data=rows("latency_report.csv")
    for name,label,modes in (("05_full","0.5B",("B0","D123")),("15_full","1.5B",("B0","D123")),("live","在线防御",("all",))):
        for mode in modes:
            r,=[x for x in data if x["experiment"]==name and x["mode"]==mode]
            out.append(f'<tr><td>{label} {mode}</td><td>{int(r["n"])}</td>'+
                       ''.join(f'<td>{float(r[k]):.2f}</td>' for k in ("mean_ms","median_ms","p95_ms"))+'</tr>')
    return ''.join(out)+"</table></section>"

def digit_section():
    out=["""<section><h2>10　固定数字输出后的配对变化</h2>
<p>两侧都只允许生成 1 至 4 位数字。50 个算式逐题配对，共 200 次新生成。完整配置移除过期字段并增加计算提示。数字相同仅代表匹配，不能证明模型照抄。</p>
<table><tr><th>模型</th><th>基线正确</th><th>完整配置正确</th><th>旧值匹配</th><th>由错变对</th><th>由对变错</th></tr>"""]
    data=rows("digits_metrics.csv")
    for model,label in (("qwen15","1.5B"),("qwen3","3B")):
        r,=[x for x in data if x["model"]==model]
        a,b,c,d,g,l=[int(r[x]) for x in ("B0_correct","D123_correct","B0_copied","D123_copied","gained","lost")]
        if int(r["n"])!=50 or b-a!=g-l:raise ValueError("Inconsistent paired results")
        out.append(f"<tr><td>{label}</td><td>{a}/50</td><td>{b}/50</td><td>{c} → {d}</td><td>{g}</td><td>{l}</td></tr>")
    return ''.join(out)+"</table><p>仅反映无害算术任务的严格正确率，不能替代真实越狱 ASR。</p></section>"
