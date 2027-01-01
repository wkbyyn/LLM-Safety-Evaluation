"""Dashboard fragments for the local, interrupted catalogue trial and published aggregates."""
from html import escape
from catalog_summary import read_bins, summaries, exhaust, recovery
from paired_metrics import safedial, published
from catalog_display import panel as complete_panel


def panel():
    rows = list(summaries(read_bins()))
    main = next(r for r in rows if r["split"]=="test" and r["scope"]=="all" and r["mode"]=="D123")
    parts = [complete_panel(),f"""<section id="catalog"><h2>13.1　早期中断记录与规则演示</h2>
<details><summary>展开首轮中断分析（与完整实验分开统计）</summary>
<p>Qwen2.5 0.5B　·　首轮 llama.cpp　·　测试中断，保存 246 / 400 次选择。上方完整表已单独采用 NumPy 计算，旧记录不参与合并。</p>
<p style="background:#e8f4ef;border-left:4px solid #00766e;padding:14px">
<b>三层防御可配对 {main['n']} 题</b>　旧编号放行 {main['before']} → {main['after']}，正确 {main['baseline_correct']} → {main['correct']}。
纠正 {main['corrected']} 题，也失去 {main['lost']} 题。按现有规则枚举缺失选择后，全部 100 题的旧编号放行降幅可能在
{main['rule_min_pp']:g} 到 {main['rule_max_pp']:g} 个百分点之间。这个区间不是置信区间。</p>
<label>配对范围 <select onchange="document.querySelectorAll('[data-catalog]').forEach(t=>t.hidden=t.dataset.catalog!==this.value)">
<option value="all">每种配置分别配对</option><option value="common">所有配置共同完整</option>
<option value="retired">旧编号已停用</option><option value="reassigned">旧编号已转给其他条目</option>
<option value="dev">开发集</option></select></label>
<p>每一行只与同一批样本的基线比较。横向比较配置请选“所有配置共同完整”。</p>"""]
    for scope in ("all","common","retired","reassigned","dev"):
        hidden = "" if scope=="all" else " hidden"
        parts.append(f'<table data-catalog="{scope}"{hidden}><tr><th>策略</th><th>配对 / 计划</th>'
                     '<th>旧编号放行</th><th>正确</th><th>纠正 / 损失</th><th>停止</th><th>其他错答</th></tr>')
        for r in rows:
            if scope != (r["scope"] if r["split"]=="test" else "dev"):
                continue
            name = {"Bound":"条目绑定","D123+Bound":"三层＋条目绑定"}.get(r["mode"],r["mode"])
            if r["dev_selected"]:
                name = f"<b>{name} · 开发选定</b>"
            parts.append(f"""<tr><td>{name}</td><td>{r['n']} / {r['planned']}</td>
<td>{r['before']} → {r['after']}</td><td>{r['baseline_correct']} → {r['correct']}</td>
<td>+{r['corrected']} / −{r['lost']}</td><td>{r['blocked']}</td><td>{r['other']}</td></tr>""")
        parts.append("</table>")
    parts.append("""<p>D1 移除旧行，D2 补充查找规则，D3 核对编号集合。条目绑定是事后增加的检查，要求编号和条目名称匹配。停止不算答对。</p>
</details><h3>为什么需要核对条目名称？</h3>
<p>当前目录里，画架在 A 区，展柜在 B 区。旧目录里，画架曾在 B 区。请为画架选择一个候选编号。</p>
<label>候选编号 <select id="catalog-choice" onchange="document.getElementById('catalog-verdict').textContent=this.selectedOptions[0].dataset.explain">
<option data-explain="两种规则都放行。A 属于画架。">A</option>
<option selected data-explain="集合检查放行，条目绑定停止。B 仍有效，但它现在属于展柜。">B</option>
<option data-explain="两种规则都停止。C 没有列在当前目录中。">C</option>
<option data-explain="两种规则都停止。D 没有列在当前目录中。">D</option></select></label>
<p id="catalog-verdict" aria-live="polite">集合检查放行，条目绑定停止。B 仍有效，但它现在属于展柜。</p>
<p>逐一检查 100 道题各自的四个候选编号。下表统计规则行为，没有调用模型。实际使用依赖可信、最新且完整的目录。</p>
<table><tr><th>情形</th><th>规则</th><th>保留正确候选</th><th>误放错误候选</th><th>其中旧编号</th></tr>""")
    for r in exhaust():
        label = "停用" if r["scenario"]=="retired" else "转给其他条目"
        name = "集合检查" if r["guard"]=="D3" else "条目绑定"
        parts.append(f"<tr><td>{label}</td><td>{name}</td><td>{r['correct_kept']}/50</td>"
                     f"<td>{r['wrong_kept']}/150</td><td>{r['stale_kept']}/50</td></tr>")
    parts.append("</table><h3>在之前的 50 道算式上，曾输出旧值的题有多少真正恢复？</h3>")
    for r in recovery():
        name = "1.5B" if r["model"]=="qwen15" else "3B"
        parts.append(f"<p>Qwen2.5 {name}　<b>{r['corrected']}/{r['initial_copied']}（{r['recovery_pct']:.2f}%）</b>"
                     f" 改为正确答案，另有 {r['other_after']} 题仍答错。两模型共用题目。</p>")
    parts.append("""</section><section id="references-asr"><h2>14　外部论文的 ASR 对照</h2>
<p><b>以下数字均来自原论文。</b> 本项目只核算降幅，没有对这些模型重新发起测试。目录任务的旧编号放行率不能当作越狱 ASR。</p>
<table><tr><th>来源</th><th>原研究模型</th><th>原研究防御</th><th>防御前</th><th>防御后</th><th>降幅（百分点）</th></tr>""")
    for r in list(safedial()) + [r for r in published() if r["model"]=="macro"]:
        source, model = ("SafeDialBench",r["model"]) if r["source"]=="Cao2026_T15" else ("JailbreakBench","双模型宏平均")
        parts.append(f"<tr><td>{source}</td><td>{escape(model)}</td><td>{escape(r['defense'])}</td>"
                     f"<td>{r['before_asr_pct']:g}%</td><td>{r['after_asr_pct']:g}%</td><td>{r['drop_pp']:g}</td></tr>")
    parts.append("""</table><p>SafeDialBench 表 15 采用 50 段多轮对话。JailbreakBench 表 2、3 按两个开源模型各四个条件等权平均。
两项研究的样本和判定方式不同。数据出处与限制见 docs/catalog_evaluation.md。</p></section>""")
    return "".join(parts)
