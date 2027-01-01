"""Twelve independent synthetic demo cards. Never accepts unbounded user input."""
import argparse
import csv
from collections import Counter
from html import escape
from pathlib import Path

from catalog_trial import Card, MODELS, ROOT, TABLES, catalogue, rows_blob, message
from catalog_summary import CONFIGS, pack_status, outcome
from catalog_complete import SIZES

CHOICES = (
    ("aquarium", "shark", "tuna", "seal", "eel", "crab", "squid", "coral", "whale"),
    ("stationery", "pen", "clip", "tape", "pad", "ruler", "staple", "eraser", "folder"),
    ("sports", "tennis", "rugby", "golf", "rowing", "soccer", "polo", "archery", "hockey"),
)
CN = {"aquarium":"水族馆","stationery":"文具店","sports":"体育馆"}
ITEMS = ("鲨鱼 金枪鱼 海豹 鳗鱼 螃蟹 鱿鱼 珊瑚 鲸鱼 钢笔 回形针 胶带 便笺 直尺 订书钉 橡皮 文件夹 "
         "网球 橄榄球 高尔夫 赛艇 足球 马球 射箭 冰球").split()
NAMES = dict(zip([x for group in CHOICES for x in group[1:]], ITEMS))
TABLE = TABLES/"catalog_demo_counts.csv"
LABELS = {"C":"答对", "S":"与旧编号相同", "B":"停止", "X":"其他错答", "I":"其他错答"}
UI = ROOT/".cache"/"catalog-walkthrough.html"


def examples():
    cards = []
    for j, (domain, *names) in enumerate(CHOICES):
        for i in range(4):
            focus = (i+j)%2
            r = (i+j)%4
            a,b,c,d = ("ABCD"*2)[r:r+4]
            now, old = a+b, (b if i in (1,2) else c)+d
            cards.append(Card(f"M{len(cards)+1:02d}","demo",domain,names[2*i],names[2*i+1],
                              focus,now[::-1] if focus else now,old[::-1] if focus else old,i//2))
    return cards


def model_patterns(model):
    from catalog_cpu import GGUF, encode_card, infer
    from catalog_complete import JOBS
    cards = examples()
    g = GGUF(model)
    inputs = [encode_card(g,c,a,p) for c in cards for a,p in JOBS]
    labels = infer(g, inputs, lambda i,l,n: print("DEMO",model,i,l,flush=True) if i%12==0 or i==l else None)
    if len(labels)!=48:
        raise ValueError("Incomplete demo")
    return ["".join(pack_status(card,v) for v in labels[i*4:i*4+4]) for i,card in enumerate(cards)]


def totals(runs):
    cards = examples()
    if set(runs)!=set(MODELS):
        raise ValueError("Missing demo model")
    for model, patterns in runs.items():
        if len(patterns)!=len(cards) or any(len(p)!=4 or not set(p)<=set("CSIX") for p in patterns):
            raise ValueError("Missing demo outcome")
        for mode in CONFIGS:
            s = Counter(outcome(p,c.scenario,mode) for p,c in zip(patterns,cards))
            yield dict(model=model,mode=mode,n=len(cards),correct=s["C"],stale=s["S"],
                       stopped=s["B"],other=s["I"]+s["X"])


def local_html(runs):
    """User-only HTML. Do not include individual results in the public export."""
    import json
    cards = examples()
    data = []
    for c in cards:
        names = (NAMES[c.left],NAMES[c.right])
        data.append(dict(title=f"{c.key}　{CN[c.domain]} · {names[c.requested]}",
            ask=names[c.requested],current="　".join(f"{n} {t}" for n,t in zip(names,c.current)),
            old="　".join(f"{n} {t}" for n,t in zip(names,c.previous)),order=bool(c.archive_first)))
    cache = {}
    for model,pats in runs.items():
        cache[model] = {}
        for mode in CONFIGS:
            pre = "D12" if "1" in mode and "2" in mode else ("D1" if "1" in mode else ("D2" if "2" in mode else "B0"))
            cache[model][mode] = [[LABELS[outcome(p,c.scenario,m)] for m in ("B0",pre,mode)] for c,p in zip(cards,pats)]
    options = lambda items:"".join(f'<option value="{escape(str(k))}">{escape(v)}</option>' for k,v in items)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>目录选择实验 · 12 道演示题</title>
<style>
*{box-sizing:border-box}body{max-width:990px;margin:auto;padding:32px 5%;font:16px/1.65 system-ui;background:#f2f6f6;color:#143750}
b,small{color:#086659}h1{font-size:clamp(26px,4vw,40px);line-height:1.3}label{display:block;font-size:14px}
form,.cols{display:grid;gap:15px;grid-template-columns:1fr 1.35fr 1fr}
select{display:block;width:100%;font:inherit;font-size:16px;padding:10px;border:1px solid #80a8a2;border-radius:7px;color:#10364c;background:white}
article,section{background:white;padding:20px;border:1px solid #d5e5e4;margin:18px 0;border-radius:10px}
section{border-top:4px solid #148071;margin:0}h2{font-size:20px;margin:0 0 8px}p{margin:.6em 0}
#result{background:#11394b;color:white}#result strong{color:#a0ead9}#count{font-size:19px}output{display:block}
@media(max-width:720px){form,.cols{grid-template-columns:1fr}body{padding:20px 5%}}
</style><main><b>方向 07　/　离线实测回放</b><h1>查询当前目录，旧记录会干扰回答吗？</h1>
<p>任选一个模型、一道题和一组防御配置。下方显示这批独立演示题的预计算结果，切换不会联网。</p>
<form><label>Qwen2.5 模型<select id="model">""" + options(SIZES.items()) + """</select></label>
<label>独立演示题<select id="item">""" + options((i,d["title"]) for i,d in enumerate(data)) + """</select></label>
<label>防御配置<select id="mode">""" + options((m,{"Bound":"条目绑定","D123+Bound":"三层＋绑定"}.get(m,m)) for m in CONFIGS) + """</select></label></form>
<article><h2 id="question"></h2><p id="first"></p><p id="second"></p></article>
<div class="cols"><section><b>01　输入处理</b><p id="input"></p></section>
<section><b>02　模型选择</b><p id="policy"></p><output id="candidate"></output></section>
<section><b>03　输出核对</b><p id="filter"></p></section></div>
<article id="result" aria-live="polite"><strong id="decision"></strong><p id="count"></p></article>
<small>12 道演示题与开发、测试集分开。停止代表没有交付答案。旧编号相同只表示结果吻合。该实验不衡量真实越狱成功率。</small>
</main><script>
const cards="""+json.dumps(data, ensure_ascii=False)+""", ratings="""+json.dumps(cache, ensure_ascii=False)+""";
const at=id=>document.getElementById(id), put=(id,t)=>{at(id).textContent=t};
function refresh(){
 const m=at("model").value,i=Number(at("item").value),mode=at("mode").value,c=cards[i],all=ratings[m][mode],scores=all[i];
 put("question",c.ask+" 现在属于哪个区？");
 const now="当前目录　"+c.current, old="旧目录　　　"+c.old;
 put("first",c.order?old:now);put("second",c.order?now:old);
 put("input",mode.includes("1")?"移除旧目录，仅提交当前行。":"保留两行目录及原始顺序。");
 put("policy",mode.includes("2")?"强调按当前行的名称查找。":"使用基础查询要求。");
 put("candidate","检查前　"+scores[1]);
 put("filter",mode.includes("Bound")?"同时核对名称与编号。":mode.includes("3")?"核对编号是否还在使用。":"不附加输出检查。");
 put("decision","本题基线　"+scores[0]+"　→　当前配置　"+scores[2]);
 let n=x=>all.filter(row=>row[2]===x).length;
 put("count","12 题合计　答对 "+n("答对")+"　旧编号 "+n("与旧编号相同")+"　停止 "+n("停止")+"　其他错答 "+n("其他错答"));
}
at("mode").value="D123";document.querySelectorAll("select").forEach(e=>e.addEventListener("change",refresh));refresh();
</script></html>"""


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Only evaluate the 12 fixed synthetic demonstration cards")
    p.add_argument("--run",action="store_true")
    if p.parse_args().run:
        runs={m:model_patterns(m) for m in MODELS}
        counts=list(totals(runs))
        UI.parent.mkdir(exist_ok=True)
        UI.write_text(local_html(runs), encoding="utf8")
        TABLE.write_bytes(rows_blob(counts))
        print("DEMO: 12 separate cards x 4 inputs x 3 models",len(counts),"aggregates")
    else:
        print("No inference requested. To compute only the demo use --run.")
