"""Slide depth-heat (page 31): FF / FW of every class drawn on the atlas, MO + SS + PTLp, superficial vs deep.

    depth_map_slide.py <out_dir>        writes project/slides/depth-heat.html

One horizontal DeMBA P5 section (DV 105) cuts MO, SS and PTLp in both hemispheres. In each small map the
superficial layers (outer band) take the colour of the superficial FF / FW and the deep layers (inner band) that
of the deep FF / FW, pooled over the three areas. Colour scale and outline rule as on the isocortex map (slide 27):
solid p_adj < 0.05, dashed p < 0.05 before correction only. Rows: number, density, % of MADM; columns: classes.
Reads tests.csv of run 1216_03_depth_sup_deep; no test is recomputed."""
import os, sys
import numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import measure

sys.path.insert(0, "Y:/Fengyi/Registration_ants")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import plot_style as ps
from stats.ontology import Ontology
from depth_slides import RUN, POOLED
from depth_classes import CLASSES, METRICS, KEY, hx

DV = 105
W = 236                       # map width on the slide, px


def masks():
    ont = Ontology.from_json("Y:/Fengyi/Registration_ants/atlas/DeMBA/CCF_v3_ontology.json")
    ann = tifffile.imread("Y:/Fengyi/Registration_ants/atlas/DeMBA/DeMBA_P5_annotation.tif")[:, DV, :]   # [AP, ML]
    sub = lambda i: ont.ids[ont.descendants_of([i])]
    nm = lambda i: str(ont.names[ont.order_of_ids(np.array([i]))[0]]).lower()
    out = {"brain": ann > 0, "iso": np.isin(ann, sub(315))}
    for r, t in (("MO", 500), ("SS", 453), ("PTLp", 22)):
        ids = sub(t)
        out[(r, "sup")] = np.isin(ann, [i for i in ids if nm(i).endswith(("layer 1", "layer 2/3", "layer 4"))])
        out[(r, "deep")] = np.isin(ann, [i for i in ids if nm(i).endswith(("layer 5", "layer 6a", "layer 6b"))])
    roi = np.any([v for k_, v in out.items() if isinstance(k_, tuple)], axis=0)
    ys, xs = np.nonzero(roi)
    box = (max(ys.min() - 6, 0), ys.max() + 7, max(xs.min() - 6, 0), xs.max() + 7)
    return out, box


def path(mask, box, s):
    """Smoothed outline of a mask as an SVG path, in slide px (s px per voxel)."""
    r0, r1, c0, c1 = box
    q = np.pad(mask[r0:r1, c0:c1], 6)
    e = ndi.gaussian_filter(ndi.zoom(q.astype(float), 3, order=1), 1.6)
    f = (np.array(q.shape) - 1) / (np.array(e.shape) - 1)
    o = []
    for c in measure.find_contours(e, .5):
        c = measure.approximate_polygon(c, 1.0 / s)
        if len(c) < 4:
            continue
        c = (c * f - 6 + .5) * s
        o.append("M" + "L".join(f"{x:.1f} {y:.1f}" for y, x in c[:-1]) + "Z")
    return "".join(o)


def main(out):
    T = pd.read_csv(f"{RUN}/tests.csv")
    m, box = masks()
    s = W / (box[3] - box[2]); H = round((box[1] - box[0]) * s)
    P = {k_: path(v, box, s) for k_, v in m.items()}
    sup_all = np.any([m[(r, "sup")] for r in ("MO", "SS", "PTLp")], axis=0)
    deep_all = np.any([m[(r, "deep")] for r in ("MO", "SS", "PTLp")], axis=0)
    union = {"sup": path(sup_all, box, s), "deep": path(deep_all, box, s)}

    def t(cls, metric, depth):
        r = T[(T.cls == cls) & (T.metric == metric) & (T.area == POOLED) & (T.depth == depth)]
        return next(r.itertuples()) if len(r) else None

    def svg(cls, metric, label):
        o = [f'<path d="{P["brain"]}" fill="#E3E6EB"/>', f'<path d="{P["iso"]}" fill="#D3D8DF"/>']
        res = {d: t(cls, metric, d) for d in ("sup", "deep")}
        if res["sup"] is None:
            for r in ("MO", "SS", "PTLp"):
                for d in ("sup", "deep"):
                    o.append(f'<path d="{P[(r, d)]}" fill="#F4F6F9" stroke="#fff" stroke-width="1"/>')
            return f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="{label}: not applicable">{"".join(o)}</svg>'
        for r in ("MO", "SS", "PTLp"):
            for d in ("sup", "deep"):
                o.append(f'<path d="{P[(r, d)]}" fill="{hx(res[d].ratio)}" stroke="#fff" stroke-width="1"/>')
        for d in ("sup", "deep"):
            x = res[d]
            if x.significant:
                o.append(f'<path d="{union[d]}" fill="none" stroke="#000" stroke-width="3"/>')
            elif x.p < .05:
                o.append(f'<path d="{union[d]}" fill="none" stroke="#111" stroke-width="2" stroke-dasharray="5 3"/>')
        a = f"{label}: superficial {res['sup'].ratio:.2f}x (p_adj {res['sup'].p_adj:.3f}), deep {res['deep'].ratio:.2f}x (p_adj {res['deep'].p_adj:.3f})"
        return f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="Atlas map, {a}">{"".join(o)}</svg>'

    head = '<div></div>' + "".join(f'<p class="mh">{name}</p>' for _, name in CLASSES)
    rows = ""
    for mt, mn, _ in METRICS:
        rows += f'<div class="rl"><h3>{mn}</h3></div>' + "".join(f'<div class="mpc">{svg(c, mt, f"{name}, {mn}")}</div>' for c, name in CLASSES)
    h = f'''<section id="depth-heat" class="s">
<h2>4. Depth, all classes: astro number is the only rise in both layer groups</h2>
<p class="cap">Horizontal atlas section, anterior up. Outer band: superficial layers (L1–L4); inner band: deep layers (L5–L6) of MO, SS and PTLp, colored by FF / FW pooled over the three areas.</p>
<div class="dm" style="grid-template-columns:170px {' '.join([f'{W}px'] * len(CLASSES))}">{head}{rows}</div>
{KEY}
<p class="foot">4-channel samples, 5 vs 5. Number and density: FF / FW of geometric means; %: mean proportions. p_adj: superficial and deep, 2 tests per class and measure. All MADM has no % (pale).</p>
<p class="num">31</p>
<aside>Passing correction: astro number superficial 2.93× (p_adj 0.019) and deep 2.78× (p_adj 0.003); Double-negative glia % of MADM superficial 5.2% → 3.0% (0.59×, p_adj 0.025, largest leave-one-out p 0.039). Before correction only: Double positive density deep 0.70× (p 0.028), all MADM number superficial 2.43× (p 0.031). Section: DeMBA P5 horizontal DV 105 (voxel index). Bar charts on the next three slides. Source: X:/Fengyi/TSC/stats/1216_03_depth_sup_deep/tests.csv; made by stats/tsc_ctx/slides/depth_map_slide.py.</aside>
</section>
'''
    d = os.path.join(out, "project", "slides"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "depth-heat.html"), "w", encoding="utf8", newline="").write(h)
    print("depth-heat", len(h), "map", W, "x", H, "largest svg", max(len(x) for x in [svg("astro", "count", "x")]))


if __name__ == "__main__":
    main(sys.argv[1])
