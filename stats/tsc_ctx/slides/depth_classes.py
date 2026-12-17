"""Slides after depth-dist (pages 31-34): every class, MO + SS + PTLp pooled, superficial vs deep.

    depth_classes.py <out_dir>        writes project/slides/depth-heat.html and depth-bars-{count,density,fraction}.html

A heat map of FF / FW (colour scale and outline rule of the atlas maps), then bar charts for number, density and
% of MADM. Reads tests.csv and per_sample_values.csv of run 1216_03_depth_sup_deep; no test is recomputed."""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "Y:/Fengyi/Registration_ants")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import plot_style as ps
from depth_slides import RUN, POOLED, panel, k

CLASSES = [("astro", "Astro"), ("oligo", "Oligo"), ("progenitor", "Double positive"), ("glia_neg", "Double-negative glia"),
           ("non_glia", "Non-glia"), ("all_MADM", "All MADM")]
METRICS = [("count", "Number", "cells / hemisphere"), ("density", "Density", "cells / mm³"),
           ("fraction", "% of MADM", "of MADM cells in the layer group")]
KEY = ('<div class="key" style="justify-content:flex-start"><p>FF / FW&#160;&#160; ≤0.35×</p><div class="ramp" style="background:linear-gradient(90deg,#0d366b,#3c7dcd,#adcef6,#f0efec,#f7bcbb,#de5453,#8f1f1f)"></div><p>≥2.83×</p>'
       '<svg class="k1" width="60" height="12" viewBox="0 0 60 12" aria-label="solid outline"><path d="M0 6H60" stroke="#000" stroke-width="5"/></svg><p><b>p_adj &lt; 0.05</b></p>'
       '<svg class="k1" width="60" height="12" viewBox="0 0 60 12" aria-label="dashed outline"><path d="M0 6H60" stroke="#111" stroke-width="2.5" stroke-dasharray="8 5"/></svg><p>p &lt; 0.05 only before correction</p></div>')
CM = ps.diverging_cmap()


def hx(r):
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in CM(float(np.clip((np.log2(r) + 1.5) / 3, 0, 1)))[:3])


def main(out):
    T = pd.read_csv(f"{RUN}/tests.csv"); V = pd.read_csv(f"{RUN}/per_sample_values.csv")

    def t(cls, metric, depth):
        r = T[(T.cls == cls) & (T.metric == metric) & (T.area == POOLED) & (T.depth == depth)]
        return next(r.itertuples()) if len(r) else None

    def v(cls, metric, depth):
        d = V[(V.cls == cls) & (V.metric == metric) & (V.area == POOLED) & (V.depth == depth)]
        assert len(d) == 10
        s = 100 if metric == "fraction" else 1
        return {g: d[d.group == g].value.to_numpy(float) * s for g in ("FW", "FF")}

    files = {}
    # heat map: rows = classes, columns = sup (3 measures), gap, deep (3 measures)
    cells = ['<div></div>', '<p class="hg" style="grid-column:span 3">Superficial, L1–L4</p>', '<div></div>',
             '<p class="hg" style="grid-column:span 3">Deep, L5–L6</p>', '<div></div>']
    cells += [f'<p class="hh">{m}</p>' for _, m, _ in METRICS] + ['<div></div>'] + [f'<p class="hh">{m}</p>' for _, m, _ in METRICS]
    for c, name in CLASSES:
        cells.append(f'<p class="hr">{name}</p>')
        for j, depth in enumerate(("sup", "deep")):
            if j:
                cells.append("<div></div>")
            for m, mn, _ in METRICS:
                r = t(c, m, depth)
                if r is None:
                    cells.append('<div class="hc hn"></div>')
                    continue
                b = " hs" if r.significant else (" hd" if r.p < .05 else "")
                cells.append(f'<div class="hc{b}" style="background:{hx(r.ratio)}"></div>')
    files["depth-heat"] = f'''<section id="depth-heat" class="s">
<h2>4. Depth, all classes: astro number is the only rise in both layer groups</h2>
<p class="cap">MO + SS + PTLp pooled; color = FF / FW. Double-negative glia % of MADM falls in superficial layers; nothing else passes correction.</p>
<div class="hm">{"".join(cells)}</div>
{KEY}
<p class="foot">4-channel samples, 5 vs 5. Number and density: FF / FW of geometric means; %: mean proportions. p_adj: superficial and deep, 2 tests per class and measure. Grey: All MADM has no %.</p>
<p class="num">31</p>
<aside>Passing correction: astro number superficial 2.93× (p_adj 0.019) and deep 2.78× (p_adj 0.003); Double-negative glia % of MADM superficial 5.2% → 3.0% (0.59×, p_adj 0.025, largest leave-one-out p 0.039). Before correction only: Double positive density deep 0.70× (p 0.028), all MADM number superficial 2.43× (p 0.031). Bar charts on the next three slides. Source: X:/Fengyi/TSC/stats/1216_03_depth_sup_deep/tests.csv; made by stats/tsc_ctx/slides/depth_classes.py.</aside>
</section>'''

    unit = {"count": k, "density": k, "fraction": lambda x: f"{x:.1f}%"}
    caps = {"count": "Astro rises in both layer groups and passes correction; no other class does.",
            "density": "No class passes correction. Astro 1.79× superficial and 1.63× deep; Double positive deep 0.70× (p 0.028).",
            "fraction": "Double-negative glia superficial 5.2% → 3.0% passes correction; astro % rises only by trend."}
    for n, (m, mn, sub) in enumerate(METRICS):
        cl = [x for x in CLASSES if t(x[0], m, "sup") is not None]
        head = '<div></div>' + "".join(f'<div class="ch"><h3>{name}</h3></div>' for _, name in cl)
        rows = ""
        for depth, rl in (("sup", "Superficial<br>L1–L4"), ("deep", "Deep<br>L5–L6")):
            rows += f'<div class="rl"><h3>{rl}</h3></div>' + "".join(
                panel(v(c, m, depth), t(c, m, depth), 220, 150, f"{name} {mn.lower()}, {depth}", unit[m]) for c, name in cl)
        cols = "grid-template-columns:170px " + " ".join(["220px"] * len(cl))
        sid = f"depth-bars-{m}"
        ratio = "mean proportions" if m == "fraction" else "geometric means"
        files[sid] = f'''<section id="{sid}" class="s">
<h2>4. Depth, all classes: {mn if m == "fraction" else mn.lower()}</h2>
<p class="cap">MO + SS + PTLp pooled, {sub}. {caps[m]}</p>
<div class="db" style="{cols}">{head}{rows}</div>
<p class="foot">Bars: mean ± SD; dots: animals, 5 vs 5; below: group means. Scales differ between panels. ×: FF / FW, {ratio}. p_adj: superficial and deep, 2 tests.</p>
<p class="num">{32 + n}</p>
<aside>Same tests as the heat map on slide 31. Source: X:/Fengyi/TSC/stats/1216_03_depth_sup_deep; made by stats/tsc_ctx/slides/depth_classes.py.</aside>
</section>'''
    d = os.path.join(out, "project", "slides"); os.makedirs(d, exist_ok=True)
    for sid, h in files.items():
        open(os.path.join(d, f"{sid}.html"), "w", encoding="utf8", newline="").write(h + "\n")
        print(sid, len(h))


if __name__ == "__main__":
    main(sys.argv[1])
