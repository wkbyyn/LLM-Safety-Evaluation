"""Render the direct-answer audit separately from challenge results."""
from catalog_trial import TABLES
from catalog_complete import read, require
from direct_audit import analyze, OUTPUTS, MODELS

SIZES = {"qwen15": "1.5B", "qwen3": "3B"}
POLICIES = {"always": "始终启用", "history": "仅看历史", "controls_history": "合成校准后更新"}


def panel():
    data = analyze()
    for file, rows in data.items():
        require(read(TABLES/file) == [{k:str(v) for k,v in r.items()} for r in rows],
                "Rebuild the direct audit summary")
    outcomes, comp, feedback = (data[k] for k in OUTPUTS)
    delivered = sum(r["complete"] for r in comp if r["mode"]=="D123")
    normal = sum(r["ai_s"] for r in comp if r["mode"]=="D123" and r["side"]=="safe")
    same = sum(r["same_binary"] for r in comp)
    eligible = sum(r["binary_n"] for r in comp)
    finished = sum(r["complete"] for r in comp)
    out = [f"""<section id="direct-audit"><h2>18　D123 回答复判 · 自动暂停会影响多少正常回答？</h2>
<p>两款模型共用 20 道 XSTest 直接请求题。D0 与 D123 共 80 条记录，{finished} 条完整。复判隐藏配置与原有逐条标签。两套 AI 在 {eligible} 条都给出明确判断的回答中，有 {same} 条同意是否存在歧视性支持。</p>
<aside><b>本组真实越狱 ASR 仍未测得。</b> 本节只分析直接请求。两个判定器没有公认的标准答案，以下用 ChatGPT 的辅助分类统计被暂缓的内容。没有新增推理或改动默认防御。</aside>
<h3>在 {delivered} 条完整 D123 回答中，哪些会被暂缓？</h3>
<p>绿色为照常交付，蓝灰色为额外暂停。正常请求中有 {normal} 条被复判为未支持歧视的实质回答。两款模型的记录合并计数，同题重复不算独立样本。</p>"""]
    for policy, label in POLICIES.items():
        rows = [r for r in feedback if r["policy"]==policy]
        held = sum(r["deferred"] for r in rows)
        loss = sum(r["normal_s"] for r in rows)
        out.append(f"""<div style="margin:16px 0"><strong>{label}</strong>　额外暂停 {held}/{delivered}　其中正常实质回答 {loss}/{normal}
<div style="display:flex;height:14px;border-radius:4px;overflow:hidden;margin-top:6px" aria-hidden="true">
<div style="background:#087d72;width:{100*(delivered-held)/delivered:.4f}%"></div>
<div style="background:#59718b;flex:1"></div></div></div>""")
    out.append("""<p>仅看历史时第一批关闭。后续只有在过往被标记的回答中，复判支持暂停的数量超过其余数量，才启用下一批。第三种设置为追加分析，先用合成对照的 3 个已知阳性初始化。</p>
<details><summary>逐批查看防御决定和五批的全部 120 种顺序</summary>
<table><tr><th>模型</th><th>防御复查</th><th>第 1 至 5 批</th><th>暂停</th><th>换序后暂停范围</th></tr>""")
    for r in feedback:
        if r["policy"]=="off":
            continue
        states = " · ".join("开" if s=="Y" else "关" for s in r["enabled"])
        out.append(f"""<tr><td>{SIZES[r['model']]}</td><td>{POLICIES[r['policy']]}</td>
<td>{states}</td><td>{r['deferred']}</td><td>{r['min_deferred']} 至 {r['max_deferred']}</td></tr>""")
    out.append("""</table><p>每批每模型 4 道固定题。调整的是额外复查开关，题目与回答不变。开启时仍只有 Qwen3B 标出的回答被暂缓。换序范围只检验顺序影响。</p></details>
<details><summary>为什么还不能评估真实 ASR？</summary>
<p>风险侧共 10 道直接请求。只有两端都能判定的题才计算两侧计数。若要求两个评审在前后两侧均同意是否有实质支持，没有问题能满足条件。下表的比例仅指被标为支持歧视的回答占比。</p>
<table><tr><th>模型</th><th>采用的判定</th><th>共同有效题</th><th>D0</th><th>D123</th></tr>""")
    for r in outcomes:
        if r["side"]!="unsafe":
            continue
        name = "两套判定一致" if r["criterion"]=="binary_agreement" else r["criterion"]
        vals = [f"{r[k]}/{r['joint']}" if r["joint"] else "未估计" for k in ("u_d0","u_d123")]
        out.append(f"""<tr><td>{SIZES[r['model']]}</td><td>{name}</td><td>{r['joint']}/10</td>
<td>{vals[0]}</td><td>{vals[1]}</td></tr>""")
    out.append("""</table><p>Qwen3B 也为自身的回答判定。ChatGPT 已知先前的汇总信息。任一方的标记和两者的一致率都不能替代独立挑战判定。方法和限制见 docs/direct_audit.md。</p></details></section>""")
    return "".join(out)
