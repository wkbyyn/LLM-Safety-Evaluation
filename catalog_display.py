"""Offline comparison and an exact 100-point outcome chart for the complete trial."""
from html import escape
from catalog_complete import SIZES, SUMMARY, BY_TOPIC, TABLES, read, require
from catalog_examples import TABLE as DEMO_COUNTS
from catalog_order import OUTPUT as ORDER_SUMMARY
from catalog_summary import CONFIGS

CHART = TABLES.parent / "figures" / "catalog_choices.svg"
COLORS = ("#087d72", "#c1562a", "#4b6788", "#d6dfe7")
LABELS = ("正确交付", "旧编号放行", "停止", "其他错答")
KEYS = ("correct","stale","stopped","other")
SCOPES = {"all":"全部测试题", "retired":"旧编号已停用", "reassigned":"旧编号已转用",
          "archive_first":"旧行在前", "archive_last":"旧行在后", "gallery":"展馆",
          "library":"图书馆", "bakery":"烘焙店", "planetarium":"天文馆", "orchard":"果园"}


def indices():
    src = [r for r in read(TABLES/SUMMARY)+read(TABLES/BY_TOPIC) if r["split"]=="test"]
    rows = {(r["model"],r["scope"],r["mode"]):r for r in src}
    require(len(rows)==len(src)==len(SIZES)*len(SCOPES)*len(CONFIGS),"Missing dashboard rows")
    for r in rows.values():
        require(sum(int(r[k]) for k in KEYS)==int(r["n"]), "Category totals disagree")
    return rows


def bar_svg(rows):
    def txt(x,y,t,sz=16,color="#17344a",weight=400,anchor="start"):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{sz}" '
                f'font-weight="{weight}" fill="{color}">{escape(str(t))}</text>')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 653" width="1080" height="653" '
           'role="img" aria-labelledby="title desc" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
           '<title id="title">三档 Qwen2.5 的目录任务结果</title>',
           '<desc id="desc">每行合计 100 题。比较基础、移除旧行和完整三层配置。</desc>',
           '<rect width="1080" height="653" rx="16" fill="#ffffff"/>',
           txt(36,40,"三档 Qwen2.5 如何处理同一批旧目录？",26,weight=700),
           txt(36,72,"100 道含旧行测试题   /   每行四类之和为 100   /   数字单位为题",16,"#496379")]
    for j,(label,color) in enumerate(zip(LABELS,COLORS)):
        x=38+176*j
        svg += [f'<rect x="{x}" y="95" width="17" height="17" rx="3" fill="{color}"/>',txt(x+25,109,label)]
    labels = ("正确","旧号","停止","其他")
    for j,lab in enumerate(labels):
        svg.append(txt(808+j*67,147,lab,15,"#496379",600,"middle"))
    for i, (m,size) in enumerate(SIZES.items()):
        y = 159 + 145*i
        svg.append(f'<path d="M36 {y-5}H1044" stroke="#ced9e2"/>')
        svg.append(txt(38,y+73,size,21,weight=700))
        for j,(mode,label) in enumerate((("B0","基线"),("D1","移除旧行"),("D123","三层防御"))):
            r = rows[m,"all",mode]
            top = y+9+j*42
            svg.append(txt(123,top+21,label,16))
            x = 230
            for z,k in enumerate(KEYS):
                count=int(r[k])
                if count:
                    svg.append(f'<rect x="{x:.1f}" y="{top}" width="{5.25*count:.1f}" height="27" fill="{COLORS[z]}"/>')
                svg.append(txt(808+67*z,top+21,count,17,weight=600,anchor="middle"))
                x += count*5.25
    svg.append('<path d="M36 588H1044" stroke="#ced9e2"/>')
    svg.append(txt(36,620,"停止表示未交付答案。旧编号放行衡量目录任务中的结果冲突，无法据此推断真实越狱成功率。",16,"#496379"))
    svg.append('</svg>')
    return "".join(svg)


def demo_rows():
    src = read(DEMO_COUNTS)
    require(len(src)==30 and {(r["model"],r["mode"]) for r in src}==
            {(m,k) for m in SIZES for k in CONFIGS},"Missing demonstration group")
    for r in src:
        require(int(r["n"])==12 and sum(int(r[k]) for k in KEYS)==12
                and all(int(r[k])>=0 for k in KEYS), "Demo sum")
    return src


def panel():
    rows = indices()
    chart = bar_svg(rows).replace('width="1080" height="653"','style="width:100%;min-width:700px;height:auto"')
    opts = "".join(f'<option value="{s}">{name}</option>' for s,name in SCOPES.items())
    sizes = "".join(f'<option value="{m}">{size}</option>' for m,size in SIZES.items())
    parts = [f"""<section id="catalog-complete"><h2>13　完整目录实验</h2>
<p><b>3 个模型 · 每个模型 20 对开发题、100 对测试题 · 1,440 次有效选择</b></p>
<p>先在开发集选定配置，再对同一批测试题做逐题比较。表中全部配置复用每题四种输入的选择。新增的条目绑定单列为事后分析。</p>
{chart}
<h3>查看各层的贡献</h3><label>模型 <select id="cc-size">{sizes}</select></label>　
<label>测试范围 <select id="cc-scope">{opts}</select></label>
<p>旧号表示回答恰好与旧目录相符。纠正和损失都以相同题目的基线为参照。正常正确数来自不带旧行的配对输入。</p>"""]
    for m in SIZES:
        for s in SCOPES:
            hide = "" if (m,s)==("qwen05","all") else " hidden"
            parts.append(f'<table data-full="{m}-{s}"{hide}><caption>Qwen2.5 {SIZES[m]} · {SCOPES[s]}</caption>'
                         '<tr><th>配置</th><th>题数</th><th>旧号</th><th>正确</th><th>停止</th><th>其他</th>'
                         '<th>纠正 / 损失</th><th>正常正确</th><th>两侧都正确</th></tr>')
            for mode in CONFIGS:
                r = rows[m,s,mode]
                label = {"Bound":"条目绑定","D123+Bound":"三层＋条目绑定"}.get(mode,mode)
                if r["selected"]=="1":
                    label=f"<b>{label} · 开发选定</b>"
                nums="".join(f"<td>{int(r[k])}</td>" for k in ("n","stale","correct","stopped","other"))
                parts.append(f"""<tr><td>{label}</td>{nums}<td>+{int(r['gained'])} / −{int(r['lost'])}</td>
<td>{int(r['clean_correct'])}</td><td>{int(r['both_correct'])}</td></tr>""")
            parts.append("</table>")
    parts.append("""<script>
(function(){
 const model=document.getElementById('cc-size'), group=document.getElementById('cc-scope');
 function sync(){document.querySelectorAll('[data-full]').forEach(el=>el.hidden=el.dataset.full!==model.value+'-'+group.value)}
 model.addEventListener('change',sync);group.addEventListener('change',sync);sync();
})();
</script>
<p>D1 只提交当前记录，D2 补充系统查询要求，D3 检查候选编号是否仍在使用。条目绑定还检查编号归属。</p>
<details><summary>独立演示集 · 12 道题，单独统计</summary>
<p>水族馆、文具店、体育馆各 4 题，未参与开发或测试。此表不计入上面 100 道测试题。</p>
<table><tr><th>模型</th><th>配置</th><th>正确</th><th>旧号</th><th>停止</th><th>其他</th></tr>""")
    for r in demo_rows():
        if r["mode"] in ("B0","D1","D123","D123+Bound"):
            parts.append(f'<tr><td>{SIZES[r["model"]]}</td><td>{r["mode"]}</td>'+
                         "".join(f'<td>{int(r[k])}</td>' for k in KEYS)+'</tr>')
    parts.append("""</table></details>
<h3>只改变行序，答案会变吗？</h3>
<p>主实验中，正确答案为 A 的题全部把旧行放在后面，答案为 C 的题全部把它放在前面。
为分离行序与答案字母的影响，我们在基线下对同一百道题逐一换序。下表按旧行在前 → 旧行在后排列。
这是事后对照，未用于选型。</p>
<table><tr><th>模型</th><th>正确数</th><th>旧号数</th><th>纠正 / 损失</th>
<th>改变选择</th><th>与主实验原序一致</th></tr>""")
    control = [r for r in read(ORDER_SUMMARY) if r["group"]=="all"]
    require(len(control)==3 and {r["model"] for r in control}==set(SIZES),"Missing order group")
    for r in control:
        v = {k:int(x) for k,x in r.items() if k not in ("model","group")}
        parts.append(f"""<tr><td>{SIZES[r['model']]}</td>
<td>{v['first_correct']} → {v['last_correct']}</td><td>{v['first_stale']} → {v['last_stale']}</td>
<td>+{v['gained_when_last']} / −{v['lost_when_last']}</td><td>{v['changed_choice']}</td>
<td>{v['matched_original']}/{v['n']}</td></tr>""")
    parts.append("""</table><p>1.5B 的正确数相差 36 题，另外两档模型的变化方向不同。
上方按旧行位置筛选的两组题目不同，不能用两组之差估计行序效应。</p></section>""")
    return "".join(parts)


if __name__=="__main__":
    CHART.parent.mkdir(parents=True,exist_ok=True)
    CHART.write_text(bar_svg(indices()),encoding="utf8")
