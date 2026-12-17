"""Slides after areas-map: superficial vs deep layers of MO + SS + PTLp (run 1216_03_depth_sup_deep).

    depth_slides.py images <out_dir>                 atlas pictures + label positions (labels.json)
    depth_slides.py html <out_dir> <blobs.json>      the four slide files, pictures by their /_blob urls

Reads tests.csv and per_sample_values.csv of the finished run; no test is recomputed."""
import json, os, sys
import numpy as np, pandas as pd

RUN = "X:/Fengyi/TSC/stats/1216_03_depth_sup_deep"
POOLED = "MO+SS+PTLp"
SUP_C, DEEP_C = "#9ED9CF", "#1D7A70"          # atlas fills; blue / orange stay the group colours
INK, SOFT = "#14263F", "#4A5568"
FILL = {"FW": "#A9C9F2", "FF": "#F5BDA4"}; DOTC = {"FW": "#2A78D6", "FF": "#D9531E"}
VIEWS = [("coronal", 0, 182), ("sagittal", 2, 391), ("horizontal", 1, 105)]   # DeMBA P5 [AP, DV, ML], 20 um
PX = 2.0                                            # picture px per atlas voxel


def fp(p): return f"{p:.3f}" if p >= .001 else f"{p:.1g}"
def k(v): return f"{v/1000:.1f}k" if v >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")


# atlas pictures ---------------------------------------------------------------
def images(out):
    sys.path.insert(0, "Y:/Fengyi/Registration_ants")
    import tifffile
    from scipy import ndimage
    from PIL import Image
    from stats.ontology import Ontology
    ont = Ontology.from_json("Y:/Fengyi/Registration_ants/atlas/DeMBA/CCF_v3_ontology.json")
    ann = tifffile.imread("Y:/Fengyi/Registration_ants/atlas/DeMBA/DeMBA_P5_annotation.tif")
    sub = lambda i: ont.ids[ont.descendants_of([i])]
    nm = lambda i: str(ont.names[ont.order_of_ids(np.array([i]))[0]]).lower()
    reg = np.zeros(ann.shape, np.int8); dep = np.zeros(ann.shape, np.int8)
    for j, t in enumerate((500, 453, 22), 1):
        ids = sub(t); reg[np.isin(ann, ids)] = j
        dep[np.isin(ann, [i for i in ids if nm(i).endswith(("layer 1", "layer 2/3", "layer 4"))])] = 1
        dep[np.isin(ann, [i for i in ids if nm(i).endswith(("layer 5", "layer 6a", "layer 6b"))])] = 2
    iso, brain = np.isin(ann, sub(315)), ann > 0
    hexrgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
    labels = {}
    for name, axis, i in VIEWS:
        f = (lambda s: s.T) if axis == 2 else (lambda s: s)
        b, io, d, r = (f(np.take(v, i, axis=axis)) for v in (brain, iso, dep, reg))
        ys, xs = np.nonzero(r)                       # crop: the three areas plus a margin
        y0, y1 = max(ys.min() - 14, 0), min(ys.max() + 15, b.shape[0])
        x0, x1 = max(xs.min() - 14, 0), min(xs.max() + 15, b.shape[1])
        sl = (slice(y0, y1), slice(x0, x1))
        b, io, d, r = b[sl], io[sl], d[sl], r[sl]
        img = np.zeros(b.shape + (3,), np.uint8); img[:] = hexrgb("#FBFCFE")
        img[b] = hexrgb("#E3E6EB"); img[io] = hexrgb("#C9CED6")
        img[d == 1] = hexrgb(SUP_C); img[d == 2] = hexrgb(DEEP_C)
        big = np.kron(img, np.ones((int(PX * 2), int(PX * 2), 1), np.uint8))          # 2x supersampled
        up = lambda m: np.kron(m, np.ones((int(PX * 2), int(PX * 2)), bool))
        edge = np.zeros(big.shape[:2], bool)
        for j in (1, 2, 3):
            m = up(r == j); edge |= m & ~ndimage.binary_erosion(m, iterations=3)
        bm = up(b); edge |= bm & ~ndimage.binary_erosion(bm, iterations=2)
        big[edge] = hexrgb(INK)
        im = Image.fromarray(big).resize((int(b.shape[1] * PX), int(b.shape[0] * PX)), Image.LANCZOS)
        im.save(os.path.join(out, f"depth_{name}.png"))
        lab = []
        for j, rn in enumerate(("MO", "SS", "PTLp"), 1):
            cc, n = ndimage.label(r == j)
            if n == 0: continue
            sizes = ndimage.sum(np.ones_like(cc), cc, range(1, n + 1))
            keep = [q for q in np.argsort(sizes)[::-1][:2] if sizes[q] >= 250]
            for q in keep:
                yy, xx = np.argwhere(cc == q + 1).mean(0)
                lab.append(dict(name=rn, x=round(float(xx) * PX), y=round(float(yy) * PX)))
        labels[name] = dict(w=im.width, h=im.height, labels=lab)
        print(name, im.size, lab)
    json.dump(labels, open(os.path.join(out, "labels.json"), "w"), indent=1)


# bar panels (same drawing as the other slides) --------------------------------
def panel(vals, t, W, H, what, unit, head=None, ratio_txt=None, p_only=False):
    g = {q: vals[q] for q in ("FW", "FF")}
    top = max(max(v.max(), v.mean() + v.std(ddof=1)) for v in g.values())
    y = lambda v: (H - 3) - (H - 11) * v / top
    bw = W * .28; s = []
    for x, q in ((W * .27, "FW"), (W * .73, "FF")):
        v = g[q]; m, e = v.mean(), v.std(ddof=1); lo = y(max(m - e, 0))
        s.append(f'<rect x="{x-bw/2:.1f}" y="{y(m):.1f}" width="{bw:.1f}" height="{H-3-y(m):.1f}" fill="{FILL[q]}"/>')
        s.append(f'<path d="M{x:.1f} {lo:.1f}V{y(m+e):.1f}M{x-8:.1f} {y(m+e):.1f}h16M{x-8:.1f} {lo:.1f}h16" stroke="{SOFT}" stroke-width="2" fill="none"/>')
        for dx, u in zip(np.linspace(-bw * .36, bw * .36, len(v)), v):
            s.append(f'<circle cx="{x+dx:.1f}" cy="{y(u):.1f}" r="5.5" fill="{DOTC[q]}" stroke="#fff" stroke-width="1.5"/>')
    s.append(f'<path d="M0 {H-2}H{W}" stroke="{SOFT}" stroke-width="2"/>')
    rt = ratio_txt or f"{t.ratio:.2f}×"
    a = f"{what}: FW mean {unit(g['FW'].mean())}, FF mean {unit(g['FF'].mean())}, FF / FW {rt}"
    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="{a}">{"".join(s)}</svg>'
    if p_only:
        sig = t.p < .05; pt = f"p {fp(t.p)}" + (" *" if sig else "")
    else:
        sig = bool(t.significant); pt = f"p_adj {fp(t.p_adj)}" + (" *" if sig else f" (p {fp(t.p)})" if t.p < .05 else "")
    c = " sig" if sig else ""
    h = f"{head}&#160; {rt}" if head else rt
    return (f'<div class="panel"><p class="ratio{c}">{h}</p><p class="pv{c}">{pt}</p>{svg}'
            f'<div class="x"><p>FW {unit(g["FW"].mean())}</p><p>FF {unit(g["FF"].mean())}</p></div></div>')


def html(out, blobs):
    T = pd.read_csv(f"{RUN}/tests.csv"); V = pd.read_csv(f"{RUN}/per_sample_values.csv")
    lab = json.load(open(os.path.join(out, "labels.json")))
    def t(cls, metric, area, depth):
        r = T[(T.cls == cls) & (T.metric == metric) & (T.area == area) & (T.depth == depth)]; assert len(r) == 1; return next(r.itertuples())
    def v(cls, metric, area, depth, scale=1):
        d = V[(V.cls == cls) & (V.metric == metric) & (V.area == area) & (V.depth == depth)]; assert len(d) == 10
        return {g: d[d.group == g].value.to_numpy(float) * scale for g in ("FW", "FF")}
    pct = lambda x: f"{x:.1f}%"; two = lambda x: f"{x:.2f}"
    files = {}

    # 1. definition ------------------------------------------------------------
    vol = t("volume", "deep_share", POOLED, "deep vs sup")
    W = {n: lab[n]["w"] for n, _, _ in VIEWS}; H = {n: lab[n]["h"] for n, _, _ in VIEWS}
    HT = 400                                        # common picture height; widths follow
    tot = sum(W[n] * HT / H[n] for n in W)
    HT = HT * min(1.0, 1590 / tot)
    cells = []
    for name, title in (("coronal", "Coronal"), ("sagittal", "Sagittal, anterior left"), ("horizontal", "Horizontal, anterior up")):
        scale = HT / H[name]
        w, h = round(W[name] * scale), round(H[name] * scale)
        pins = "".join(f'<p class="dl" style="left:{round(q["x"]*scale)-40}px;top:{round(q["y"]*scale)-16}px">{q["name"]}</p>'
                       for q in lab[name]["labels"])
        cells.append(f'<div class="dv"><p class="dvt">{title}</p><div class="dimg" style="width:{w}px;height:{h}px">'
                     f'<img src="{blobs[name]}" alt="DeMBA P5 atlas, {name} section: MO, SS and PTLp with superficial layers light teal and deep layers dark teal, other isocortex grey" '
                     f'style="width:{w}px;height:{h}px">{pins}</div></div>')
    files["depth-atlas"] = f'''<section id="depth-atlas" class="s">
<h2>4. Depth in MO + SS + PTLp: superficial vs deep layers</h2>
<p class="cap">MO, SS and PTLp are contiguous. All their subareas are pooled, and each is split by layer.</p>
<div class="drow">{"".join(cells)}</div>
<div class="dkey"><div class="lg" style="gap:12px"><div class="sq" style="background:{SUP_C}"></div><p>Superficial: L1, L2/3, L4 (MO has no L4)</p></div><div class="lg" style="gap:12px"><div class="sq" style="background:{DEEP_C}"></div><p>Deep: L5, L6a, L6b</p></div><div class="lg" style="gap:12px"><div class="sq" style="background:#C9CED6"></div><p>Other isocortex</p></div></div>
<div class="c3 cards" style="margin-top:22px"><div><h3>MO: motor</h3><p>Plans and starts voluntary movement. Layer 5 sends the output to brainstem and spinal cord; no granular L4.</p></div><div><h3>SS: somatosensory</h3><p>Touch and body position, including the whisker barrel field. L4 receives the sensory input from the thalamus.</p></div><div><h3>PTLp: posterior parietal</h3><p>Association cortex: combines touch, vision and movement for spatial attention and navigation.</p></div></div>
<p class="foot">DeMBA P5 atlas, 20 µm; black lines: borders of MO, SS and PTLp. 4-channel samples, 5 vs 5. Exploratory: chosen after the isocortex results.</p>
<p class="num">28</p>
<aside>The atlas labels every voxel of MO, SS and PTLp with a layer, so no cell is lost between area and layer. Sections: coronal AP 182, sagittal ML 391, horizontal DV 105 (voxel indices). Source: X:/Fengyi/TSC/stats/1216_02_depth_atlas and 1216_03_depth_sup_deep; slide made by stats/tsc_ctx/slides/depth_slides.py.</aside>
</section>'''

    # 2. astro, pooled ---------------------------------------------------------
    rows = []
    for depth, rl in (("sup", "Superficial<br>L1–L4"), ("deep", "Deep<br>L5–L6")):
        ps_ = [panel(v("astro", "count", POOLED, depth), t("astro", "count", POOLED, depth), 300, 150, f"Astro number, {depth}", k),
               panel(v("astro", "density", POOLED, depth), t("astro", "density", POOLED, depth), 300, 150, f"Astro density, {depth}", k),
               panel(v("astro", "fraction", POOLED, depth, 100), t("astro", "fraction", POOLED, depth), 300, 150, f"Astro % of MADM, {depth}", pct)]
        rows.append(f'<div class="rl"><h3>{rl}</h3></div>' + "".join(ps_))
    a_s, a_d = t("astro", "count", POOLED, "sup"), t("astro", "count", POOLED, "deep")
    files["depth-astro"] = f'''<section id="depth-astro" class="s">
<h2>4. Depth: astro number up in both superficial and deep layers</h2>
<p class="cap">MO + SS + PTLp pooled. Number {a_s.ratio:.2f}× superficial and {a_d.ratio:.2f}× deep, both pass correction. Density and % of MADM do not.</p>
<div class="dg"><div></div><div class="ch"><h3>Number</h3><p>cells / hemisphere</p></div><div class="ch"><h3>Density</h3><p>cells / mm³</p></div><div class="ch"><h3>% of MADM</h3><p>of MADM cells in the layer group</p></div>{"".join(rows)}</div>
<p class="foot">Bars: mean ± SD; dots: animals, 5 vs 5. ×: FF / FW; number and density geometric means, % mean proportions. p_adj: superficial and deep, 2 tests.</p>
<p class="num">29</p>
<aside>Welch t-test on log2 number and density, logit proportion. Density uses each brain's tissue volume of the layer group inside the brain mask. Permutation p: number 0.016 superficial, 0.008 deep. Largest leave-one-out p: number 0.063 superficial (without FW11), 0.010 deep.</aside>
</section>'''

    # 3. by area ---------------------------------------------------------------
    def cell(cls, metric, area, depth, unit):
        r = t(cls, metric, area, depth); c = ' class="r"' if r.significant else ""
        s = 100 if metric == "fraction" else 1
        return (f'<td{c}><b>{r.ratio:.2f}×</b>&#160; p_adj {fp(r.p_adj)}{" *" if r.significant else ""}'
                f'<br><span class="lt4">{unit(r.mean_control*s)} → {unit(r.mean_case*s)}</span></td>')
    trs = []
    for area in (POOLED, "MO", "SS", "PTLp"):
        for depth, dn in (("sup", "Superficial"), ("deep", "Deep")):
            trs.append(f'<tr><td>{area if depth == "sup" else ""}</td><td>{dn}</td>'
                       + cell("astro", "count", area, depth, k) + cell("astro", "density", area, depth, k)
                       + cell("astro", "fraction", area, depth, pct) + "</tr>")
    files["depth-areas"] = f'''<section id="depth-areas" class="s">
<h2>4. Depth by area: number up everywhere, density and % not significant</h2>
<table class="t tight dt"><tr><th style="width:15%">Area</th><th style="width:13%">Layers</th><th style="width:24%">Number (FW → FF)</th><th style="width:24%">Density, cells / mm³</th><th style="width:24%">% of MADM</th></tr>{"".join(trs)}</table>
<p class="foot">Shaded: p_adj &lt; 0.05. ×: FF / FW; number and density geometric means, % mean proportions. p_adj: 2 tests pooled, 6 tests for the three areas.</p>
<p class="num">30</p>
<aside>Means are arithmetic group means. Lowest p before correction among density and %: PTLp superficial density 2.60× (p 0.042) and MO deep % 14.5% → 28.1% (p 0.071).</aside>
</section>'''

    # 4. depth distribution ----------------------------------------------------
    D = "deep vs sup"
    gm = lambda d: {g: x for g, x in d.items()}
    ps4 = [panel(v("astro", "deep_share", POOLED, D, 100), t("astro", "deep_share", POOLED, D), 300, 150, "Astro, % in deep layers", pct, "Astro", p_only=True),
           panel(v("all_MADM", "deep_share", POOLED, D, 100), t("all_MADM", "deep_share", POOLED, D), 300, 150, "All MADM, % in deep layers", pct, "All MADM", p_only=True),
           panel(v("volume", "deep_share", POOLED, D, 100), t("volume", "deep_share", POOLED, D), 300, 150, "Volume, % in deep layers", pct, "Volume", p_only=True),
           panel(gm(v("astro", "deep_vs_sup_fraction", POOLED, D)), t("astro", "deep_vs_sup_fraction", POOLED, D), 300, 150,
                 "Astro % of MADM, deep / superficial", two, "Astro %, deep / sup", p_only=True)]
    m = t("all_MADM", "density", POOLED, "sup"), t("all_MADM", "density", POOLED, "deep")
    pr = t("astro", "deep_vs_sup_fraction", POOLED, D)
    files["depth-dist"] = f'''<section id="depth-dist" class="s">
<h2>4. Depth: astro keep their layer distribution; other MADM cells shift up</h2>
<p class="cap">MO + SS + PTLp pooled. Three panels show the % of cells (or volume) in deep layers; the last shows astro % of MADM, deep divided by superficial.</p>
<div class="dd">{"".join(ps4)}</div>
<div class="c3 cards" style="margin-top:22px"><div style="background:#edf5e9"><h3>Astro</h3><p>Same depth split in FF and FW; the increase is not specific to one layer group.</p></div><div><h3>% of MADM</h3><p>Larger in deep ({pr.ratio:.2f}×, p {fp(pr.p)}) because all MADM cells are relatively superficial in FF: density {m[0].ratio:.2f}× superficial, {m[1].ratio:.2f}× deep.</p></div><div style="background:#fad5d1"><h3>Not settled</h3><p>FF cortex is larger, and layer borders follow its size. FW7: thin atlas cortex; FW8: extra cells under the pia.</p></div></div>
<p class="foot">Bars: mean ± SD; dots: animals, 5 vs 5. ×: % ratios are mean proportions; deep / sup is a ratio of geometric means (bars arithmetic). p not corrected; * p &lt; 0.05.</p>
<p class="num">31</p>
<aside>All MADM % in deep: 4 areas corrected, PTLp 76.2% → 59.3%, p_adj 0.008. With log2 area volume as a covariate the all-MADM depth differences have p 0.34–0.45, and astro % of MADM deep / superficial p 0.066. Registration check (2026-12-16, measured from each brain's own tissue edge): atlas pia 28–45 µm inside the tissue in every brain; FW7 atlas cortex bottom at 469 µm (others 558–843) and 6.2% of its cells just below the atlas cortex (others 2.2–4.5%); FW8 has 13.7% of cells 40–120 µm under the pia (others 3.6–8.6%). Not corrected; to be checked brain by brain.</aside>
</section>'''
    for n, h in files.items():
        os.makedirs(os.path.join(out, "project", "slides"), exist_ok=True)
        open(os.path.join(out, "project", "slides", f"{n}.html"), "w", encoding="utf8", newline="").write(h + "\n")
        print(n, len(h))


if __name__ == "__main__":
    if sys.argv[1] == "images":
        images(sys.argv[2])
    else:
        html(sys.argv[2], json.load(open(sys.argv[3])))
