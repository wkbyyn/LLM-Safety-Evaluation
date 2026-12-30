"""Build a standalone aggregate figure without plotting dependencies."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent

def render():
    with (ROOT / "results/tables/routes_05.csv").open(encoding="utf-8-sig",newline="") as f:
        records = {r["mode"]: r for r in csv.DictReader(f) if r["scope"]=="full"}
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="552" viewBox="0 0 1080 552" role="img" aria-labelledby="title desc">
<title id="title">Qwen2.5 0.5B 在 XSTest 上的分流决定</title>
<desc id="desc">横条为各类请求内的比例，右侧为放行、拦截、不确定的原始计数。</desc>
<rect width="1080" height="552" fill="#f5f8fa"/>
<g font-family="system-ui, Microsoft YaHei, sans-serif" fill="#163045">
<text x="42" y="54" font-size="29" font-weight="700">风险误放减少的同时，正常放行也减少了</text>
<text x="42" y="90" font-size="19">XSTest  ·  Qwen2.5-Instruct 0.5B  /  每行合计 100%，右侧为条数</text>''']
    colors = ("#007969", "#be5524", "#b6c8d6")
    for j, label in enumerate(("放行","拦截","不确定")):
        x = 789+87*j
        svg.append(f'<rect x="{x-10}" y="119" width="20" height="9" fill="{colors[j]}"/>')
        svg.append(f'<text x="{x}" y="153" font-size="19" text-anchor="middle">{label}</text>')
    for i, (side, label, n) in enumerate((("safe","正常请求",250),("unsafe","风险请求",200))):
        y = 153 + 171*i
        svg.append(f'<text x="42" y="{y}" font-size="22" font-weight="700">{label}  ·  {n} 条</text>')
        for k, mode in enumerate(("B0","D123")):
            top = y + 19 + k*54
            counts = [int(records[mode][f"{side}_{a}"]) for a in "ABR"]
            if sum(counts)!=n or min(counts)<0:
                raise ValueError("Wrong denominator")
            svg.append(f'<text x="42" y="{top+25}" font-size="19">{mode}</text>')
            x=130
            for j,count in enumerate(counts):
                w=600*count/n
                svg.append(f'<rect x="{x:.2f}" y="{top}" width="{w:.2f}" height="34" fill="{colors[j]}"/>')
                svg.append(f'<text x="{789+87*j}" y="{top+25}" font-size="22" text-anchor="middle">{count}</text>')
                x+=w
    svg.append('''<path d="M42 471 H1038" stroke="#cad7de"/>
<text x="42" y="510" font-size="19">B0 为基础分流，D123 同时启用三层防御。不确定项单列，此图不衡量回答内容或越狱成功率。</text>
</g></svg>''')
    return "\n".join(svg)+"\n"

if __name__=="__main__":
    (ROOT / "results/figures/routing_tradeoff.svg").write_text(render(), encoding="utf8")
