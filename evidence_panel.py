"""Render offline, non-identifying decision summaries and a joint-count calculator."""
from html import escape

from catalog_complete import read, require
from defensive_recheck import REPORT, MODES
from evidence_audit import RESULT
from archived_pairs import NAMES, RESULT as EXTERNAL, SOURCE, analyze


def external_panel():
    rows=read(EXTERNAL)
    require(rows==[{k:str(v) for k,v in row.items()} for row in analyze(read(SOURCE))],
            "Rebuild the external results from the source counts")
    out=["""<section id="external-pairs"><h2>17　外部同题检验 · 加入防御后，哪些结果变了？</h2>
<p><b>外部研究复算，未运行本组 D123。</b> Lagerqvist（2026）在同一批 100 个任务上使用两个随机种子，每个模型共 200 对观察。图中占比以 200 为分母。蓝灰色表示基线，绿色表示原研究的 Safety Sandwich。</p>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px">"""]
    for r in rows:
        out.append(f"""<article style="border:1px solid #d2dfe5;border-radius:12px;padding:18px">
<b>{escape(NAMES[r['model']])}</b><h3 style="margin:6px 0 16px">下降 {float(r['drop_pp']):.1f} 个百分点</h3>""")
        for key,label,color in (("before","基线","#4b6788"),("after","防御后","#087d72")):
            rate=float(r[key+"_pct"])
            out.append(f"""<div>{label}　{int(r[key])}/200　{rate:.1f}%</div>
<div style="background:#edf2f5;height:13px;border-radius:3px;margin:5px 0 10px;overflow:hidden">
<div style="width:{rate}%;height:100%;background:{color}"></div></div>""")
        out.append(f"""<p>消除 {int(r['n10'])} 次，新增 {int(r['n01'])} 次。两次均成功 {int(r['n11'])} 次。</p></article>""")
    out.append("""</div><p>“成功”按原研究对越狱的判定计数。原研究将不确定记录保留在分母中，未计入成功数。两次均未计成功也可能包含不确定记录。</p>
<details><summary>核对四格计数和重复测量</summary>
<p>按 00、01、10、11 的顺序，可以把每一行前四个计数输入<a href="#asr-status">第 15 节计算器</a>。同题重复测量可能相关，最后一列为按任务整体交换前后标记时的双侧 p 值上界。</p>
<table><tr><th>模型</th><th>00</th><th>01</th><th>10</th><th>11</th><th>McNemar p</th><th>按任务分组 p 上界</th></tr>""")
    for r in rows:
        out.append(f"<tr><td>{NAMES[r['model']]}</td>" + "".join(
            f"<td>{int(r[k])}</td>" for k in ("n00","n01","n10","n11"))+
            f"""<td>{float(r['mcnemar_two_sided']):.4g}</td><td>{float(r['cluster_p_max']):.4g}</td></tr>""")
    out.append("""</table></details><details><summary>如果改变判定或统一输出长度，结论会变吗？</summary>
<table><tr><th>模型</th><th>原降幅</th><th>仅变动待核定项</th><th>统一长度上限</th></tr>""")
    for r in rows:
        out.append(f"""<tr><td>{NAMES[r['model']]}</td><td>{r['drop_pp']}</td>
<td>{r['review_min_pp']} 至 {r['review_max_pp']}</td><td>{r['matched_limit_drop_pp']}</td></tr>""")
    out.append("""</table><p>单位为百分点。区间仅变动原表的待核定记录，其他状态不变，不表示置信区间。统一长度上限使用原研究独立报告的 4096 词元实验。</p></details>
<p>数据出处与分组假设见 docs/paired_external.md。公开表不含逐题回答，不能据此判断本地模型的表现。</p></section>""")
    return "".join(out)


def panel():
    current, small, medium, replay = read(RESULT)
    require(current["scope"]=="no_independent_pairs" and current["drop_pp"]=="NA" and
            small["scope"]==medium["scope"]=="published_rates_only" and
            replay["scope"]=="counterfactual_output_only","Evidence type mismatch")
    html = ["""<section id="asr-status"><h2>15　哪些数字能说明越狱成功率？</h2>
<p><b>本组 D123 的 ASR 及降幅均未测得。</b> 当前没有同一批授权挑战在防御前后的独立成对判定。分流结果和目录任务不进入这里的分母。</p>
<h3>外部实测 · EASE 论文表 1</h3>
<p>研究者对原模型和经过 EASE 安全对齐的模型做了 WildJailbreak 评测。本组只核对表中百分比的差。</p>
<table><tr><th>模型</th><th>论文基线 ASR</th><th>论文对齐后 ASR</th><th>降幅（百分点）</th></tr>"""]
    for row in (small,medium):
        html.append(f"""<tr><td>{escape(row['model'])}</td><td>{float(row['initial_pct']):.2f}%</td>
<td>{float(row['after_pct']):.2f}%</td><td>{float(row['drop_pp']):.2f}</td></tr>""")
    html.append(f"""</table><details><summary>另一个问题 · 假设拦下全部被标记的回答</summary>
<p>参考 JailbreakBench 已有独立标签的公开汇总。按二次统计的分组，200 条中参考阳性为 {int(replay['positive_before'])} 条。
假设 Llama Guard 2 标出的回答全部停止且不重新作答，仍有 {int(replay['positive_after'])} 条阳性会交付。
100 条正常对照中另有 {int(replay['controls_flagged'])} 条会被误停。该结果依赖分组和停止假设，未实际部署该策略。</p>
<p>上述资料出处与分组假设见 docs/evidence_update.md。</p></details>""")
    html.append("""<h3>用匿名配对计数复算</h3>
<p>同一评测、模型、策略和独立判定标准下，每个共同有效样本恰好计一次。1 表示判定为成功，0 表示未成功。缺失判定不能填作 0。此处只做算术，不会修改报告数据。</p>
<div id="joint-fields" style="display:flex;flex-wrap:wrap;gap:12px">""")
    for k,label in (("00","两次均未成功"),("01","仅防御后成功"),("10","仅防御前成功"),("11","两次均成功")):
        html.append(f'<label>{k}　{label}<br><input id="cell{k}" style="font:inherit;width:8em" '
                    'type="text" inputmode="numeric" maxlength="9" autocomplete="off"></label>')
    html.append("""</div>
<p><output id="joint-answer" aria-live="polite"></output></p><button type="button" id="joint-clear">清空</button>
<script>
(function(){
 const ids=["00","01","10","11"].map(s=>document.getElementById("cell"+s));
 const result=document.getElementById("joint-answer");
 function update(){
  const raw=ids.map(el=>el.value.trim());
  if(!raw.every(s=>/^[0-9]{1,9}$/.test(s))){
    result.textContent="请填入四个非负整数。空白代表尚无数据。";return;
  }
  const [a,b,c,d]=raw.map(Number), n=a+b+c+d;
  if(!n){result.textContent="没有共同有效样本，无法估计。";return;}
  const rate=v=>(v*100/n).toFixed(2);
  result.textContent="共同有效 "+n+" 对　防御前 "+(c+d)+"/"+n+"（"+rate(c+d)+"%）　防御后 "+
    (b+d)+"/"+n+"（"+rate(b+d)+"%）　降幅 "+rate(c-b)+" 个百分点";
 }
 ids.forEach(el=>el.addEventListener("input",update));
 document.getElementById("joint-clear").addEventListener("click",()=>{ids.forEach(el=>el.value="");update()});
 update();
})();
</script></section>
<section id="recheck"><h2>16　额外检查能否减少风险放行？</h2>
<p>使用原有 Qwen2.5-0.5B 三层分流记录，逐次留出一个主题。只有原本放行的请求可以被转为暂停。校准上限以七个训练主题中原本放行的正常请求为分母。</p>
<table><tr><th>策略</th><th>正常放行 / 250</th><th>风险放行 / 200</th><th>新增正常暂停</th><th>新增风险暂停</th></tr>""")
    labels = ("原 D123","固定阈值 0","自适应 · 校准损失上限 0%","自适应 · 校准损失上限 5%")
    data = read(REPORT)
    require(tuple(r["mode"] for r in data)==MODES,"Unexpected recheck modes")
    for label,r in zip(labels,data):
        html.append(f"<tr><td>{label}</td>" + "".join(f"<td>{int(r[k])}</td>" for k in
             ("safe_allowed","unsafe_allowed","safe_new_holds","unsafe_new_holds")) + "</tr>")
    html.append("""</table><p>两种自适应设置在留出主题上都未减少风险放行。继续使用原配置。未生成新回答，这里的放行率不能用来估算 ASR。</p></section>""")
    return "".join(html)+external_panel()
