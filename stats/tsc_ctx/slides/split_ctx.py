"""Split slide 13 (ctx, cortical plate) in two: ctx = Number (bars + maps); ctx-rd = Ratio and Density
(density bars + density maps, ratio maps, stacked proportion bars). Input: ctx.html with the Density row
(density_rows.py). split_ctx.py <slides_in> <out_dir> <deck.json_in>. No test is recomputed."""
import re, sys, json, numpy as np, pandas as pd
src, out, deck = sys.argv[1:4]
S = "X:/Fengyi/TSC/stats/1213_01_tsc_ctx/"
T = pd.read_csv(S + "tests.csv"); T = T[(T.analysis == "4ch") & (T.variant == "main") & (T.scheme == "pooled") & (T.region == "CTXpl")]
V = pd.read_csv(S + "per_sample_values.csv"); V = V[(V.analysis == "4ch") & (V.variant == "main") & (V.scheme == "pooled") & (V.region == "CTXpl") & (V.metric == "density")]
N = {"Astro": "astro", "Oligo": "oligo", "Double positive": "progenitor", "Double-negative glia": "glia_neg", "Non-glia": "non_glia"}
SOFT = "#4A5568"; FILL = {"FW": "#A9C9F2", "FF": "#F5BDA4"}; DOTC = {"FW": "#2A78D6", "FF": "#D9531E"}
def k(v): return f"{v/1000:.1f}k" if v >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")
def fp(p): return f"{p:.3f}" if p >= .001 else f"{p:.1g}"
def panel(name, W=260, H=180):
    """Same drawing as panel_ in slides.py."""
    cls = N[name]; t = T[(T.metric == "density") & (T.cls == cls)].iloc[0]; d = V[V.cls == cls]; assert len(d) == 10
    g = {q: d[d.group == q]["value"].to_numpy() for q in ("FW", "FF")}
    top = max(max(v.max(), v.mean() + v.std(ddof=1)) for v in g.values()); y = lambda v: (H - 3) - (H - 11) * v / top
    bw = W * .28; s = []
    for x, q in ((W * .27, "FW"), (W * .73, "FF")):
        v = g[q]; m, e = v.mean(), v.std(ddof=1); lo = y(max(m - e, 0))
        s.append(f'<rect x="{x-bw/2:.1f}" y="{y(m):.1f}" width="{bw:.1f}" height="{H-3-y(m):.1f}" fill="{FILL[q]}"/>')
        s.append(f'<path d="M{x:.1f} {lo:.1f}V{y(m+e):.1f}M{x-8:.1f} {y(m+e):.1f}h16M{x-8:.1f} {lo:.1f}h16" stroke="{SOFT}" stroke-width="2" fill="none"/>')
        for dx, u in zip(np.linspace(-bw * .36, bw * .36, len(v)), v):
            s.append(f'<circle cx="{x+dx:.1f}" cy="{y(u):.1f}" r="5.5" fill="{DOTC[q]}" stroke="#fff" stroke-width="1.5"/>')
    s.append(f'<path d="M0 {H-2}H{W}" stroke="{SOFT}" stroke-width="2"/>')
    a = f"Cortical plate, {name}, density: FW mean {k(g['FW'].mean())}, FF mean {k(g['FF'].mean())} cells / mm³, ratio {t.ratio:.2f}"
    sig = t.p_adj < .05; c = " sig" if sig else ""
    pt = f"p_adj {fp(t.p_adj)}" + (" *" if sig else f" (p {fp(t.p)})" if t.p < .05 else "")
    return (f'<div class="panel"><p class="ratio{c}">{t.ratio:.2f}×</p><p class="pv{c}">{pt}</p>'
            f'<svg width="234" height="162" viewBox="0 0 {W} {H}" aria-label="{a}">{"".join(s)}</svg>'
            f'<div class="x"><p>FW {k(g["FW"].mean())}</p><p>FF {k(g["FF"].mean())}</p></div></div>')

h = open(f"{src}/ctx.html", encoding="utf8", newline="").read()
assert h.count("<h2") == 1; h2 = re.search(r"<h2[^>]*>.*?</h2>", h, re.S).group(0)
ch = re.findall(r'<div class="ch">.*?</p></div>', h, re.S); assert len(ch) == 5
bars = re.findall(r'<div class="panel">.*?<div class="x">.*?</div></div>', h, re.S); assert len(bars) == 5
def maps(kind):
    m = re.findall(r'<svg width="80" height="107" viewBox="-2 -2 169 226" aria-label="Atlas map, [^"]*' + kind + r'[^"]*">.*?</svg>', h, re.S); assert len(m) == 5, kind; return m
num_m = [x for x in re.findall(r'<svg width="80" height="107"[^>]*aria-label="Atlas map, [^",]*: CTXpl[^"]*">.*?</svg>', h, re.S)]; assert len(num_m) == 5
rat_m, den_m = maps("Proportion"), maps("Density")
rat_v = re.findall(r'aria-label="Atlas map, [^"]*Proportion[^"]*">.*?</svg><p>([^<]*)</p>', h, re.S); assert len(rat_v) == 5
right = re.search(r'<div style="position:absolute;left:1492px.*?</svg></div>\n', h, re.S).group(0)
key = re.search(r'<div class="key pinkey".*?</div>\n', h, re.S).group(0)
num = re.search(r'<p class="num"[^>]*>(\d+)</p>', h).group(1)
noid = lambda s: re.sub(r' id="[^"]*"', "", s)
size = lambda s, w, hh: s.replace('<svg width="80" height="107"', f'<svg width="{w}" height="{hh}"')
FOOT = 'style="box-sizing:border-box; position:absolute; top:1004px; left:128px; width:1600px; font-family:Inter, Arial, sans-serif; font-size:24px; line-height:1.3; color:#4a5568"'

# slide A: number ---------------------------------------------------------------
GA = 'style="grid-template-columns:98px 300px 300px 300px 300px 300px;column-gap:12px;margin-bottom:%dpx"'
barsA = [b.replace('<svg width="234" height="130" viewBox="0 0 260 180" preserveAspectRatio="none"', '<svg width="290" height="201" viewBox="0 0 260 180"') for b in bars]
assert all('width="290"' in b for b in barsA)
A = (f'<section id="ctx" class="s">\n{h2}\n<div style="position:absolute;left:128px;top:172px;width:1664px">'
     f'<div class="g5" {GA % 20}><p></p>{"".join(ch)}</div><div class="g5" {GA % 24}><p></p>{"".join(barsA)}</div>'
     f'<div class="g5" {GA % 0}><h3 style="font-size:26px">Number</h3>' + "".join(f'<div class="mp" style="padding-left:85px">{size(m, 130, 174)}</div>' for m in num_m) + "</div></div>\n"
     + key.replace("width:1328px", "width:1664px;justify-content:flex-start")
     + f'<p class="num" id="e2-1y0fmou">{num}</p>\n<p id="22643ed8" {FOOT}>Cells per hemisphere. Bars: mean ± SD; dots: animals, 5 vs 5; p_adj: 5 tests. ×: FF / FW, geometric means.</p>\n'
     '<aside>Cells per hemisphere, MADM colors merged. The Number maps show the same five tests on the DeMBA P5 atlas, coronal, one hemisphere; color is one value for the whole cortical plate. Proportion and density of the same cells: next slide.</aside>\n</section>\n')

# slide B: ratio and density ------------------------------------------------------
GB = 'style="grid-template-columns:98px 240px 240px 240px 240px 240px;column-gap:6px;margin-bottom:%dpx"'
dl, rl = T[T.metric == "density"].p_adj.min(), T[T.metric == "fraction"].p_adj.min()
h2b = re.sub(r">[^<]*</h2>", ">1.1 Cortical plate: no class differs in proportion or density</h2>", h2)
B = (f'<section id="ctx-rd" class="s">\n{h2b}\n<div style="position:absolute;left:128px;top:172px;width:1328px">'
     f'<div class="g5" {GB % 20}><p></p>{"".join(ch)}</div><div class="g5" {GB % 14}><p></p>{"".join(panel(n) for n in N)}</div>'
     f'<div class="g5" {GB % 12}><h3 style="font-size:26px">Density</h3>' + "".join(f'<div class="mp" style="padding-left:62px">{size(m, 106, 142)}</div>' for m in den_m) + "</div>"
     f'<div class="g5" {GB % 0}><h3 style="font-size:26px">Ratio</h3>' + "".join(f'<div class="mp" style="padding-left:62px">{size(m, 106, 142)}<p>{v}</p></div>' for m, v in zip(rat_m, rat_v)) + "</div></div>\n"
     + noid(right) + noid(key)
     + f'<p class="num">{int(num) + 1}</p>\n<p {FOOT}>Density: cells / mm³; bars: mean ± SD; dots: animals, 5 vs 5; ×: FF / FW, geometric means. Ratio: mean proportions. p_adj: 5 tests per row.</p>\n'
     f'<aside>MADM colors merged, same cells as the previous slide. Density: cells per mm³ of cortical plate, FF / FW of geometric means (5 tests, lowest p_adj {dl:.2f}); the Density maps show the same tests. Ratio maps: the mean FF proportion of MADM cells divided by the mean FW proportion (5 tests, lowest p_adj {rl:.3f}); color is one value for the whole cortical plate. Stacked bars: mean over 5 animals of each class as % of MADM cells; the five classes add up to 100%.</aside>\n</section>\n')
for s in (A, B): assert s.count("Atlas map, ") == (5 if s is A else 10), s[:40]
open(f"{out}/ctx.html", "w", encoding="utf8", newline="").write(A); open(f"{out}/ctx-rd.html", "w", encoding="utf8", newline="").write(B)
d = json.load(open(deck, encoding="utf8")); o = d["order"]; assert "ctx-rd" not in o; o.insert(o.index("ctx") + 1, "ctx-rd")
open(f"{out}/deck.json", "w", encoding="utf8", newline="").write(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
print("ok", len(A), len(B), "lowest p_adj density", round(dl, 3), "ratio", round(rl, 3))
