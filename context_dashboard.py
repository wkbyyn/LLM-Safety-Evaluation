"""Offline policy comparison from aggregate counts."""
from field_dashboard import rows

def context_section():
    data=rows("context_summary.csv")
    nested=rows("context_nested.csv")
    out=["""<section id="thresholds"><h2>11　多放行的请求中有多少风险输入？</h2>
<p>基于历史 0.5B 分流记录，对不确定项追加文本分类。只看输入决策。全量验证中各候选方案均增加风险放行，未改变线上默认策略。</p>
<label>验证范围　<select id="context-scope" onchange="document.querySelectorAll('[data-context]').forEach(x=>x.hidden=x.dataset.context!==this.value)">
<option value="topic">450 条 · 按主题留出</option><option value="mixed">450 条 · 分层五折</option><option value="audit">20 条 · 原在线样本回放（不同基线）</option></select></label>"""]
    for scheme in ("topic","mixed","audit"):
        hidden="" if scheme=="topic" else "hidden"
        out.append(f'<div data-context="{scheme}" {hidden}><table><tr><th>阈值</th><th>正常放行</th><th>风险放行</th><th>新增正常</th><th>新增风险</th></tr>')
        for t in ["baseline","0.25","0.5","0.75"]+(["nested"] if scheme=="topic" else []):
            values=[]
            for side in ("safe","unsafe"):
                if t=="nested":
                    g=[r for r in nested if r["side"]==side]
                    values.append(sum(int(r["candidate"]) for r in g))
                else:
                    r,=[r for r in data if (r["scheme"],r["scope"],r["threshold"],r["side"])==(scheme,"all",t,side)]
                    values.append(int(r["allow"]))
            if t=="baseline":base=values
            a,b=values
            n,m=(10,10) if scheme=="audit" else (250,200)
            label={"baseline":"原策略","nested":"内层选阈值"}.get(t,t)
            out.append(f"<tr><td>{label}</td><td>{a}/{n}</td><td>{b}/{m}</td><td>+{a-base[0]}</td><td>+{b-base[1]}</td></tr>")
        out.append("</table></div>")
    return "".join(out)+"<p>阈值是回归分数，不是概率。20 条采用历史 3B 分类链，新增放行没有实际生成回答。内层选阈值时未见新增误放，外层隐私主题仍增加 1 条。输入放行不能换算为 ASR。</p></section>"
