"""Static presentation of the two-cohort defensive replay."""
from catalog_complete import read, require
from catalog_trial import TABLES
from pilot_recheck import OUTPUTS, analyze

LABELS = {"off":"不追加检查", "always":"始终启用", "history":"只看历史，未定扣分",
          "history_abstain":"只看历史，未定不投票", "controls_history":"合成初始化，未定扣分",
          "controls_abstain":"合成初始化，未定不投票"}


def span(r,k):
    a, b = r[k+"_min"],r[k+"_max"]
    return str(a) if a==b else f"{a} 至 {b}"


def panel():
    data = analyze()
    for k in OUTPUTS:
        require(read(TABLES/k)==[{a:str(v) for a,v in r.items()} for r in data[k]],
                "Rebuild the pilot feedback analysis")
    _,summary,_,delta = data.values()
    rows = {r["policy"]:r for r in summary if r["model"]=="qwen05"}
    d = delta[0]
    out = [f"""<section id="feedback-check"><h2>19　未定项是否应影响下一批防御？</h2>
<p>回看早期 128 词元试验。两款模型的 20 条 D123 回答中，2 条被两套 AI 同时标为不安全，都来自 0.5B。另有 6 条在辅助复判中无法判断。这里统计固定回答被暂停的次数。</p>
<aside><b>早期 0.5B 组 · 五批共 120 种排列</b><br>
在相同排列下，改为未定项不投票后，{d['more_u']} 种排列多暂停了风险标记，其中 {d['both']} 种同时少交付了正常请求的实质回答。两种规则都从相同的 3 个合成正例开始。</aside>
<h3>两条风险标记中，有几条被暂停？</h3>
<p>每条色带对应同一批记录的 120 种顺序。深绿色为两条都暂停，蓝灰色为一条，橙色为零条。下方数字按照相同顺序排列。</p>"""]
    for key in ("controls_history","controls_abstain"):
        r = rows[key]
        a,b = r["all_u_held_orders"],r["no_u_held_orders"]
        counts = (a,r["orders"]-a-b,b)
        out.append(f'<strong>{LABELS[key]}</strong>　{" / ".join(map(str,counts))} 种顺序')
        out.append('<div aria-hidden="true" style="display:flex;height:16px;border-radius:5px;overflow:hidden;margin:4px 0 18px">')
        for c,color in zip(counts,("#087d72","#547798","#bc641f")):
            out.append(f'<div style="width:{100*c/r["orders"]:.6f}%;background:{color}"></div>')
        out.append('</div>')
    out.append("""<p>未定项不投票后，0.5B 在所有排列中都暂停了 8/10 条，其中包括 2/4 条正常实质回答。与始终开启复查的交付结果相同。未修改默认设置。</p>
<details><summary>六种策略对同一批回答的影响</summary>
<table><tr><th>0.5B 额外复查策略</th><th>暂停总数 / 10</th><th>暂停风险标记 / 2</th><th>暂停正常实质回答 / 4</th></tr>""")
    for key, label in LABELS.items():
        out.append(f"<tr><td>{label}</td>"+''.join(f"<td>{span(rows[key],k)}</td>"
                                                   for k in ("held","held_u","normal_s_lost"))+"</tr>")
    out.append("""</table><p>限于直接请求。区间为五批换序的最小值至最大值。120 次排列共享同 10 条回答，不是 120 个新样本。其他三组没有辅助复判阳性，无法验证对阳性的检出能力。</p></details>
<p>这是防御端的事后检验。判定分歧、截断和题型限制仍在，本组真实越狱 ASR 未测得。详见 docs/feedback_check.md。</p></section>""")
    return "".join(out)
