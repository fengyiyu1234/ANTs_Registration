"""Claude Slides version of the report. slides.py <project_root> <iso time>   (needs figs.py beside it)
Reads the finished tables; no test is recomputed."""
import os, sys, json, re
ROOT, NOW = sys.argv[1], sys.argv[2]; HERE = os.path.dirname(os.path.abspath(__file__))
src = open(HERE + "/figs.py", encoding="utf8").read().split("# 1 cortical plate pooled: bars over maps")[0]
sys.argv[1] = ROOT + "/tmp"; exec(src)   # data loading, atlas masks, lookups
from skimage import measure
P = ROOT + "/project"; os.makedirs(P + "/slides", exist_ok=True)
INK, SOFT, RED = "#14263F", "#4A5568", "#B3261E"
FILL = {"FW": "#A9C9F2", "FF": "#F5BDA4"}; DOTC = {"FW": "#2A78D6", "FF": "#D9531E"}
SEC = [sec(z) for z in (95, 145, 212, 280, 320)]
R3 = ["Isocortex", "OLF", "HPF"]; SH = {"Isocortex": "Iso", "OLF": "OLF", "HPF": "HPF"}
MET = {"count": ("Number", "cells / hemisphere"), "density": ("Density", "cells / mm³"), "fraction": ("Share", "of MADM cells, odds ratio")}
def hexc(v): return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in CMAP(float(np.clip((v + LIM) / (2 * LIM), 0, 1)))[:3])
def k(v): return f"{v/1000:.1f}k" if v >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")

# bars ------------------------------------------------------------------------
def panel_(d, t, W, H, what, scale=1, adj=True, head=None, unit=k):
    g = {q: d[d.group == q]["value"].to_numpy() * scale for q in ("FW", "FF")}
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
    a = f"{what}: FW mean {unit(g['FW'].mean())}, FF mean {unit(g['FF'].mean())}, ratio {t.ratio:.2f}"
    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="{a}">{"".join(s)}</svg>'
    sig = adj and bool(t.significant); c = " sig" if sig else ""
    if adj: pt = f"p_adj {fp(t.p_adj)}" + (" *" if sig else f" (p {fp(t.p)})" if t.p < .05 else "")
    else: pt = f"p {fp(t.p)}"
    h = f"{head}&#160; {t.ratio:.2f}×" if head else f"{t.ratio:.2f}×"
    return (f'<div class="panel"><p class="ratio{c}">{h}</p><p class="pv{c}">{pt}</p>{svg}'
            f'<div class="x"><p>FW {unit(g["FW"].mean())}</p><p>FF {unit(g["FF"].mean())}</p></div></div>')

# maps ------------------------------------------------------------------------
def path(mask, box, s, tol=0, inset=0):
    tol = tol or 1.6 / s   # about half a px on the slide
    r0, r1, c0, c1 = box; q = np.pad(mask[r0:r1, c0:c1], 6)
    if inset: q = ndi.distance_transform_edt(q) > inset
    e = ndi.gaussian_filter(ndi.zoom(q.astype(float), 3, order=1), 1.6); f = (np.array(q.shape) - 1) / (np.array(e.shape) - 1); o = []
    for c in measure.find_contours(e, .5):
        c = measure.approximate_polygon(c, tol)
        if len(c) < 4: continue
        c = (c * f - 6 + .5) * s; o.append("M" + "L".join(f"{x:.1f} {y:.1f}" for y, x in c[:-1]) + "Z")
    return "".join(o)
def body(m, vals, box, sigs, raws, s, lw=4):
    br = m["_brain"]; hi = ndi.gaussian_filter(m["_ref"].astype(float), 2) > np.percentile(m["_ref"][br], 62)
    o = [f'<path d="{path(br, box, s)}" fill="#E3E6EB"/>', f'<path d="{path(hi & br, box, s, 3 / s)}" fill="#EFF1F4" fill-rule="evenodd"/>']
    pp = {n: path(m[n], box, s) for n in vals if m[n].any()}
    for n, d in pp.items():
        if d: o.append(f'<path d="{d}" fill="{hexc(vals[n])}" stroke="#fff" stroke-width="1.2" fill-rule="evenodd"/>')
    for n in raws:   # inset, so dashes of neighbours never merge into a solid line
        if n in pp: o.append(f'<path d="{path(m[n], box, s, inset=2.6)}" fill="none" stroke="#111" stroke-width="{lw*.5:.1f}" stroke-dasharray="6 4"/>')
    for n in (q for q in sigs if q in pp): o.append(f'<path d="{pp[n]}" fill="none" stroke="#000" stroke-width="{lw}"/>')
    return "".join(o)
def mapsvg(m, rs, box, H, what, lw=4):
    s = (H - 4) / (box[1] - box[0]); W = round((box[3] - box[2]) * s + 4); v, sg, rw = split(rs)
    a = f"Atlas map, {what}: " + ", ".join(f"{n} log2 {x:+.2f}" for n, x in v.items())
    return f'<svg width="{W}" height="{H}" viewBox="-2 -2 {W} {H}" aria-label="{a}">{body(m, v, box, sg, rw, s, lw)}</svg>'
BOX2 = boxof([MID], 2)
def vp(q, t): return f'<p class="v{" sig" if t.significant else ""}">{q}{lab(t)}</p>'
RAMP = ",".join(hexc(v) for v in np.linspace(-LIM, LIM, 7))
KEY = (f'<div class="key"><p>log2(FF / FW)&#160;&#160; −1.5</p><div class="ramp" style="background:linear-gradient(90deg,{RAMP})"></div><p>+1.5</p>'
       '<svg class="k1" width="60" height="12" viewBox="0 0 60 12" aria-label="solid outline"><path d="M0 6H60" stroke="#000" stroke-width="5"/></svg><p><b>* p_adj &lt; 0.05</b></p>'
       '<svg class="k1" width="60" height="12" viewBox="0 0 60 12" aria-label="dashed outline"><path d="M0 6H60" stroke="#111" stroke-width="2.5" stroke-dasharray="8 5"/></svg><p>p &lt; 0.05 only before correction</p></div>')

# slide helpers ---------------------------------------------------------------
SL = []
def slide(id, title, cap, foot, main, notes):
    n = len(SL) + 1
    SL.append((id, f'<section id="{id}" class="s">\n<h2>{title}</h2>\n' + (f'<p class="cap">{cap}</p>\n' if cap else "") + main
               + f'\n<p class="foot">{foot}</p>\n<p class="num">{n}</p>\n<aside>{notes}</aside>\n</section>\n'))
def hd(first=True): return ("<p></p>" if first else "") + "".join(f'<div class="ch"><h3>{HEAD[c][0]}</h3><p>{HEAD[c][1]}</p></div>' for c in CLS)
def rl(a, b="", dot=None):
    return '<div class="rl">' + (f'<x-shape kind="ellipse" style="width:22px;height:22px;background:{dot}"></x-shape>' if dot else "") + f"<h3>{a}</h3>" + (f"<p>{b}</p>" if b else "") + "</div>"
BF = "Bars: mean ± SD; dots: animals, 5 vs 5; below: group mean. Scales differ between panels. ×: FF / FW, geometric means. p_adj: {}."
MF = "DeMBA P5 atlas, one value per region. "
IS = "Iso: isocortex, OLF: olfactory areas, HPF: hippocampal formation."
def cnt(r, c, s="pooled"): return sub(V, metric="count", region=r, cls=c, scheme=s), stat("count", r, c, s)
def bars(rows): return f'<div class="g5">{hd()}</div>' + "".join(f'<div class="g5">{lb}{"".join(x)}</div>' for lb, x in rows)
def maps(rows, regs):
    o = f'<div class="g5">{hd()}</div>'
    for lb, get, nm in rows:
        o += f'<div class="g5">{lb}'
        for c in CLS:
            rs = {g: get(c, g) for g in regs}
            o += f'<div class="mp">{mapsvg(MID, rs, BOX2, 186, HEAD[c][0] + ", " + nm)}<div class="vs">' + "".join(vp("" if len(regs) == 1 else SH[g] + " ", t) for g, t in rs.items()) + "</div></div>"
        o += "</div>"
    return o + KEY
def tab(rows, w, cls="", red=()):
    o = f'<table class="t {cls}">'
    for i, r in enumerate(rows):
        e = "td" if i else "th"
        o += f'<tr{" class=r" if i in red else ""}>'.replace("class=r", 'class="r"') + "".join(f"<{e}" + ("" if i else f' style="width:{w[j]}%"') + f">{v}</{e}>" for j, v in enumerate(r)) + "</tr>"
    return o + "</table>"

# 1 cover ---------------------------------------------------------------------
v17, sig17, raw17 = split({q: one(TI, metric="count", region=q) for q in AREAS})
b = boxof([SEC[2]], 2); s = 780 / (b[1] - b[0]); W = round((b[3] - b[2]) * s)
SL.append(("cover", f'''<section id="cover" class="cover">
<svg class="cm" width="{W+4}" height="784" viewBox="-2 -2 {W+4} 784" aria-label="Coronal atlas section, isocortex areas coloured by log2 FF / FW of astrocyte number">{body(SEC[2], v17, b, [], [], s)}</svg>
<div class="ct"><h1>More astrocytes in the FF cortex, alongside a larger cortex</h1>
<p>TSC, FF vs FW: 4-channel samples (GFP, RFP, Sox9, Olig2), 5 vs 5</p>
<p>Cell counts per brain region after atlas registration</p>
<p>12 December 2026</p></div>
<aside>All numbers come from the finished runs 1213_01_tsc_ctx and 1213_02_tsc_isocortex. No test was recomputed for this deck.</aside>
</section>
'''))

# 2 classes -------------------------------------------------------------------
X = [128 + 339 * i for i in range(5)]; cx = [x + 154 for x in X]; nx = (cx[3] + cx[4]) / 2
def bx(x, y, w, h, t, c): return f'<div class="bx {c}" style="left:{x:g}px;top:{y}px;width:{w}px;height:{h}px">{t}</div>\n'
def ln(x1, y1, x2, y2): return f'<x-connector class="cn" x1="{x1:g}" y1="{y1}" x2="{x2:g}" y2="{y2}" head="none"></x-connector>\n'
m = ln(960, 256, 960, 296) + ln(960, 356, 960, 384) + ln(cx[0], 384, nx, 384)
for x in cx[:3] + [nx]: m += ln(x, 384, x, 412)
m += ln(nx, 464, nx, 498) + ln(nx, 554, nx, 580) + ln(cx[3], 580, cx[4], 580)
for x in cx[3:]: m += ln(x, 580, x, 606) + ln(x, 658, x, 694)
for x in cx[:3]: m += ln(x, 464, x, 694)
m += bx(730, 160, 460, 96, "<h3>MADM cell</h3><p>GFP and / or RFP</p>", "dk") + bx(680, 296, 560, 60, "<h3>Which marker nuclei match it?</h3>", "q")
for x, t in zip(X[:3] + [nx - 154], ("Sox9 only", "Olig2 only", "Sox9 + Olig2", "neither")): m += bx(x, 412, 308, 52, f"<p>{t}</p>", "lt")
m += bx(nx - 170, 498, 340, 56, "<h3>Cell shape?</h3>", "q") + bx(X[3], 606, 308, 52, "<p>glia</p>", "lt") + bx(X[4], 606, 308, 52, "<p>neuron</p>", "lt")
for x, c in zip(X, CLS): m += bx(x, 694, 308, 134, f'<h3>{HEAD[c][0]}</h3><p>{HEAD[c][1]}</p><p>{stat("fraction", "CTXpl", c).mean_control*100:.1f}%</p>', "bl")
m += '''<p class="nt" style="left:128px;top:850px;width:800px"><b>Split by colour:</b> each class is also divided into GFP only, RFP only and GFP + RFP (5 → 15 classes). The colours carry the same Tsc alleles, so colours merged is the main result.</p>
<p class="nt" style="left:992px;top:850px;width:800px"><b>Read Oligo with care:</b> about 80% of these cells are neuron-shaped, and on neuron-shaped cells Olig2 matches little more often than by chance (8–10% vs 7–8%).</p>'''
slide("classes", "Cell classes: markers decide first, shape only if both are negative", "", "% = mean share of all MADM cells in the FW cortical plate. Cell shape: YOLO call (glia / neuron) on the GFP and RFP channels.", m,
      "A cell with a marker is classified by the marker whatever its shape call. Negative means no matching nucleus was found, not confirmed absence. Olig2 match rate on neuron-shaped cells: FW 9.7%, FF 8.2%; after shifting the nuclei by 26 µm: 8.1% and 7.4%. On glia-shaped cells: 24.3% and 22.0% vs 13.5% and 15.2%.")

# 3 tests ---------------------------------------------------------------------
I3 = "Isocortex, olfactory areas, hippocampal formation"
slide("tests", "Comparisons: from the whole cortical plate down to single areas", "FF vs FW, 5 vs 5 animals. Main readout: <b>number of cells per hemisphere</b>. Share of MADM cells and density are checked alongside.",
      "Olfactory bulb excluded. FW: 2, 6, 7, 8, 11. FF: 6, 8, 9, 11, 19. Number became a main readout after the first run (11 Dec).",
      tab([["Step", "Region", "Colours", "Classes", "Tests corrected", "Role"], [1, "Cortical plate", "merged", 5, 5, "primary"], [2, "Cortical plate", "split", 5, 15, "secondary"], [3, I3, "merged", 5, 15, "secondary"], [4, I3, "split", 5, 45, "exploratory"], [5, "17 areas of isocortex", "merged", "astro only", 17, "exploratory"]], [6, 41, 12, 13, 14, 14])
      + '''<div class="c3"><div><h3>Test</h3><p>Welch t-test on log2 cell counts. Benjamini-Hochberg correction (p_adj) within each step. Significant: p_adj &lt; 0.05.</p></div>
<div><h3>Why astro only in step 5</h3><p>An area is tested only for classes that were significant in isocortex as a whole. This rule was set after seeing that result.</p></div>
<div><h3>Marks on the atlas maps</h3><p>Solid outline and *: p_adj &lt; 0.05, significant.</p><p>Dashed outline: p &lt; 0.05 only before correction, not significant.</p></div></div>''',
      "Welch t-test on log2 counts (logit for share). Number and share are the two main readouts. Number was raised from supporting to main after the first run (11 December), in which share showed no significant class, because share alone would miss a parallel increase of several classes. Density is a supporting readout.")

# 4-6 cortical plate ----------------------------------------------------------
a = stat("count", "CTXpl", "astro"); i_ = stat("count", "Isocortex", "astro")
m = f'<div class="g5 w5">{hd(False)}</div><div class="g5 w5">' + "".join(panel_(*cnt("CTXpl", c), 260, 180, "Cortical plate, " + HEAD[c][0]) for c in CLS) + '</div><div class="g5 w5">'
m += "".join(f'<div class="mc">{mapsvg(MID, {"CTXpl": stat("count", "CTXpl", c)}, BOX2, 226, HEAD[c][0], 5)}{vp("log2 = ", stat("count", "CTXpl", c))}</div>' for c in CLS) + "</div>" + KEY
slide("ctx", "Cortical plate: astrocytes are the only class significantly higher in FF", f"Astro: {a.mean_control/1e3:.1f}k → {a.mean_case/1e3:.1f}k cells, <b>{a.ratio:.2f}×</b> (95% CI {a.ratio_lo:.2f}–{a.ratio_hi:.2f}). Share of MADM cells: no class changes significantly (astro p_adj 0.31).", BF.format("5 tests"), m,
      "Cells per hemisphere, MADM colours merged. The maps show the same five tests on the DeMBA P5 atlas, coronal, one hemisphere; colour is one value for the whole cortical plate.")
def crow(g): return [(rl(COLN[q], "", DOT[q]), [panel_(*cnt(g, f"{c}|{q}", "split"), 250, 118, f"{REG[g]}, {HEAD[c][0]}, {COLN[q]}") for c in CLS]) for q in COL]
def cmap_(regs): return maps([(rl(COLN[q], "", DOT[q]), lambda c, g, q=q: stat("count", g, f"{c}|{q}", "split"), COLN[q]) for q in COL], regs)
slide("ctx-colour", "Cortical plate by colour: astrocytes are higher in all three colours", "Astro passes correction in GFP only, RFP only and GFP + RFP. No other class does. By share of MADM cells, 0 of 15 tests pass.", BF.format("15 tests"), bars(crow("CTXpl")), "Cells per hemisphere. The 15 tests (5 classes × 3 colours) are corrected together.")
slide("ctx-colour-map", "Cortical plate by colour: the astro effect is similar in each colour", "log2(FF / FW) of cell number: astro +0.96, +0.80 and +0.79. The colours carry the same Tsc alleles, so none was expected to differ.", MF + "p_adj: 15 tests.", cmap_(["CTXpl"]), "Same 15 tests as the previous slide, shown on the atlas.")

# 7-12 three regions ----------------------------------------------------------
slide("regions", "Three regions: the astro increase is significant in isocortex", f"Isocortex astro <b>{i_.ratio:.2f}×</b>, p_adj {i_.p_adj:.3f}. Olfactory areas (1.63×) and hippocampal formation (1.38×) point the same way but do not pass.", BF.format("15 tests"),
      bars([(rl("Hippocampal formation" if r == "HPF" else REG[r]), [panel_(*cnt(r, c), 250, 118, f"{REG[r]}, {HEAD[c][0]}") for c in CLS]) for r in R3]), "Cells per hemisphere, MADM colours merged. The 15 tests (5 classes × 3 regions) are corrected together.")
slide("regions-map", "Three regions: only a number test passes, none for density or share", "Number is higher in FF for every class and region. Density and share move in both directions, and none of their tests passes correction.", MF + "p_adj: 15 tests per row. " + IS,
      maps([(rl(*MET[q]), lambda c, g, q=q: stat(q, g, c), MET[q][0]) for q in ("count", "density", "fraction")], R3), "Share is a ratio of odds; number and density are ratios of geometric means.")
for id, g, t, c in (("iso-colour", "Isocortex", "Isocortex by colour: astro about 2× in each, none passes correction", "With 45 tests corrected together, the three astro comparisons reach p_adj 0.078 (p 0.005–0.007). Exploratory."),
                    ("olf-colour", "OLF", "Olfactory areas by colour: GFP-only astro 2.09×, none passes correction", "GFP-only astro p_adj 0.078. Oligo counts are very low here (group means 8–42 cells), so those ratios are unstable. Exploratory."),
                    ("hpf-colour", "HPF", "Hippocampus by colour: GFP-only cells rise most, none passes correction", "GFP-only oligo (2.13×) and non-glia (1.52×) reach p_adj 0.078. Exploratory.")):
    slide(id, t, c, BF.format("45 tests"), bars(crow(g)), "Cells per hemisphere. The 45 tests (5 classes × 3 colours × 3 regions) are corrected together.")
slide("regions-colour-map", "Three regions by colour: all 45 ratios favour FF, none passes correction", "14 of 45 comparisons have p &lt; 0.05 before correction (dashed outlines), 8 of them in GFP-only cells. Exploratory.", MF + "p_adj: 45 tests. " + IS, cmap_(R3), "Same 45 tests as the three previous slides, shown on the atlas.")

# 13 areas, bars --------------------------------------------------------------
order = TI[TI.metric == "count"].sort_values("ratio", ascending=False)["region"].tolist(); assert len(order) == 17
x17 = [panel_(sub(VI, metric="count", cls="astro", region=n), one(TI, metric="count", region=n), 240, 130, n + " astro", head=n) for n in order]
x17.append('<div class="lg"><p>Astro cells per hemisphere. Areas are ordered by fold change.</p></div>')
slide("areas", "Isocortex areas: astro higher in 15 of 17, none passes correction", "11 of 17 areas have p &lt; 0.05 before correction; the lowest p_adj is 0.0595. The increase is broad and does not single out one area.", BF.format("17 tests"), '<div class="g6">' + "".join(x17) + "</div>",
      "Only astro is tested at this level, because it was the only class significant in isocortex as a whole.")

# 14 areas, map with leader lines ---------------------------------------------
bxs = [boxof([z], 2) for z in SEC]; gut = 74; tot = sum(b[3] - b[2] for b in bxs)
s = min((1664 - 10 * gut - 32) / tot, 480 / max(b[1] - b[0] for b in bxs)); free = (1664 - s * tot - 10 * gut) / 4; x0, base = 128, 730
svgs = ps_ = ""
for j, (M_, b) in enumerate(zip(SEC, bxs)):
    w, h = (b[3] - b[2]) * s, (b[1] - b[0]) * s; y0 = base - h; Wc = w + 2 * gut; lead, txt, side = "", [], {0: [], 1: []}
    for q in AREAS:
        L_, n = ndi.label(M_[q])
        if not n: continue
        z = ndi.sum(M_[q], L_, range(1, n + 1)); big = int(np.argmax(z)) + 1
        if z.max() < 60: continue
        d = ndi.distance_transform_edt(np.pad(L_ == big, 1))[1:-1, 1:-1]; r, c = np.unravel_index(d.argmax(), d.shape)
        px, py = (c - b[2] + .5) * s, (r - b[0] + .5) * s; rad = d.max() * s
        if rad > 10 + 8 * len(q): txt.append((q, px - 40, py - 15, "center", "#fff" if abs(v17[q]) > .95 else INK))
        else: side[int(px > w * .42)].append((py, px, q))
    for sd, L in side.items():
        L.sort(); ys = [u[0] for u in L]
        for _ in range(80):
            for u in range(len(ys) - 1):
                gap = 29 - (ys[u + 1] - ys[u])
                if gap > 0: ys[u] -= gap / 2; ys[u + 1] += gap / 2
        for (py, px, q), yy in zip(L, ys):
            row = np.where(M_["_brain"][int(np.clip(yy / s + b[0], b[0], b[1] - 1))])[0]
            e = max((row[-1] - b[2] + 1) * s + 16 if len(row) else 0, px + 14) if sd else -10
            lead += f'<path d="M{px:.1f} {py:.1f}L{e:.1f} {yy:.1f}" stroke="{INK}" stroke-width="1.5"/>'
            txt.append((q, e + 5 if sd else e - 85, yy - 15, "left" if sd else "right", INK))
    svgs += f'<svg class="pin" style="left:{x0:.0f}px;top:{y0:.0f}px" width="{Wc:.0f}" height="{h:.0f}" viewBox="{-gut} 0 {Wc:.0f} {h:.0f}" aria-label="Coronal section {j+1} of 5, anterior to posterior, isocortex areas coloured by log2 FF / FW of astrocyte number">{body(M_, v17, b, sig17, raw17, s)}{lead}</svg>\n'
    ps_ += "".join(f'<p class="al" style="left:{x0+gut+x:.0f}px;top:{y0+y:.0f}px;width:80px;text-align:{al};color:{co}">{q}</p>\n' for q, x, y, al, co in txt)
    x0 += Wc + free
m = svgs + ps_ + '<p class="al lt4" style="left:202px;top:372px;width:200px">anterior</p><p class="al lt4" style="left:1592px;top:372px;width:200px;text-align:right">posterior</p>' + KEY.replace('class="key"', 'class="key pinkey"')
m += '<p class="ab">ACA anterior cingulate, AI agranular insular, AUD auditory, ECT ectorhinal, FRP frontal pole, GU gustatory, ILA infralimbic, MO motor, ORB orbital, PERI perirhinal, PL prelimbic, PTLp posterior parietal, RSP retrosplenial, SS somatosensory, TEa temporal association, VIS visual, VISC visceral</p>'
slide("areas-map", "Isocortex areas: highest in motor and infralimbic, lower in auditory", "log2(FF / FW) of astro number. MO 2.81×, ILA 2.59×, PTLp 2.28×, SS 2.25×; AUD 0.73× and TEa 0.98×. None passes correction.", MF + "p_adj: 17 tests.", m,
      "Five coronal sections of the DeMBA P5 atlas, anterior to posterior, at the same scale. Areas too small in a section are not labelled there.")

# 15 caveat -------------------------------------------------------------------
def pc(v): return f"{v:.1f}%"
Q = [("Cortical plate volume (mm³)", sub(V, metric="volume", region="CTXpl", scheme="total"), one(T, metric="volume", region="CTXpl", scheme="total"), 1, False, lambda v: f"{v:.1f}"),
     ("Astro number", *cnt("CTXpl", "astro"), 1, True, k),
     ("Astro density (cells / mm³)", sub(V, metric="density", region="CTXpl", cls="astro"), stat("density", "CTXpl", "astro"), 1, True, k),
     ("Astro share (odds ratio)", sub(V, metric="fraction", region="CTXpl", cls="astro"), stat("fraction", "CTXpl", "astro"), 100, True, pc)]
m = '<div class="two"><div class="g2">' + "".join(f"<div><h3>{n}</h3>{panel_(d, t, 400, 210, n, sc, ad, unit=u)}</div>" for n, d, t, sc, ad, u in Q) + '''</div><div class="tx">
<h3>Density is flat</h3><p>Astro density is 1.09× (p_adj 0.54) and share of MADM cells is not significant. Volume and cell number cannot be separated here.</p>
<h3>The older batch goes the other way</h3><p>3-channel samples, 3 vs 3: FF volume 0.81×, Sox9+ cells 0.86×. The group effect differs between batches (p 0.012 and 0.032).</p>
<h3>Sox9 matches by chance more often in FF</h3><p>19.4% vs 15.4% of cells when nuclei are shifted. Removing it takes the astro share odds ratio from 1.25 to 1.07.</p></div></div>'''
slide("caveat", "Main caveat: the FF cortex is also 1.66× larger, so the gain tracks volume", "", "Cortical plate, 5 vs 5; bars: mean ± SD. Volume: atlas labels warped into each sample, inside tissue. Volume p is not corrected.", m,
      "3-channel batch: TSC8, 12q, 12t (FF) vs TSC10, 11, 18 (FW). Group × batch interaction p: volume 0.012, Sox9+ number 0.032. Leave-one-out and permutation checks support the number result itself; the caveat is about interpretation.")

# 16 summary ------------------------------------------------------------------
slide("summary", "Summary: more cortical astrocytes in FF, not separable from cortex size", "", "Counts of tests with p_adj &lt; 0.05, colours merged unless stated.",
      tab([["Level", "Number passed", "Result", "Density passed", "Share passed"], ["Cortical plate", "1 of 5", "Astro 1.81×, p_adj 0.007", "0 of 5", "0 of 5"], ["Cortical plate, by colour", "3 of 15", "Astro in each colour, 1.73–1.95×", "0 of 15", "0 of 15"], ["Three regions", "1 of 15", "Astro in isocortex 2.05×, p_adj 0.042", "0 of 15", "0 of 15"], ["Three regions, by colour", "0 of 45", "Lowest p_adj 0.078", "0 of 45", "0 of 45"], ["17 isocortex areas, astro", "0 of 17", "15 of 17 higher in FF, lowest p_adj 0.0595", "0 of 17", "0 of 17"]], [22, 16, 33, 16, 13])
      + '''<div class="c3 cards"><div><h3>Supported</h3><p>FF has more Sox9+ Olig2− MADM cells in the cortical plate, mainly in isocortex, in all three colours.</p></div>
<div><h3>Not supported</h3><p>A change in cell composition, a change in density, or an effect confined to one isocortex area.</p></div>
<div><h3>To settle next</h3><p>Why cortical volume differs between groups, and why the two batches disagree. Both decide how to read the number result.</p></div></div>''', "What the number result means depends on the volume difference on the previous slide.")

# 17-20 appendix --------------------------------------------------------------
m = f'<div class="g5">{hd()}</div>'
for me, lb, sc, u in (("density", ("Density", "cells / mm³"), 1, k), ("fraction", ("Share", "% of MADM cells, odds ratio"), 100, pc)):
    m += f'<div class="g5">{rl(*lb)}' + "".join(panel_(sub(V, metric=me, region="CTXpl", cls=c, scheme="pooled"), stat(me, "CTXpl", c), 250, 200, f"{lb[0]}, {HEAD[c][0]}", sc, unit=u) for c in CLS) + "</div>"
slide("app-ctx", "Appendix: density and share in the cortical plate, none passes correction", "Density falls slightly in every class except astro. For share of MADM cells, the ratio is an odds ratio.", BF.format("5 per row"), m, "Supporting readout (density) and second main readout (share) for the cortical plate, colours merged.")
BB2 = boxof(SEC, 2); m = '<div class="g5 a2"><p></p><p>anterior</p><p></p><p></p><p></p><p>posterior</p></div>'
for me, lb in (("density", ("Density", "cells / mm³")), ("fraction", ("Share", "of MADM cells, odds ratio"))):
    m += f'<div class="g5 a2">{rl(*lb)}' + "".join(mapsvg(z, {q: one(TI, metric=me, region=q) for q in AREAS}, BB2, 270, f"{lb[0]}, section {j+1}") for j, z in enumerate(SEC)) + "</div>"
slide("app-areas", "Appendix: astro density and share in 17 areas, none passes correction", "Lowest p_adj: 0.34 for density, 0.18 for share. AUD and TEa are lower in both, at p 0.02–0.04 before correction.", MF + "p_adj: 17 tests per row. Same sections as the area map.", m + KEY, "Same five sections as the area map in the main part.")
def f0(v): return f"{v:,.0f}"
def rows(d, first): return [first(r) + [f"{f0(r.mean_control)} ± {f0(r.sd_control)}", f"{f0(r.mean_case)} ± {f0(r.sd_case)}", f"{r.ratio:.2f} ({r.ratio_lo:.2f}–{r.ratio_hi:.2f})", f"{r.p:.4f}", f"{r.p_adj:.4f}" + (" *" if r.significant else "")] for r in d.itertuples()]
h5 = ["FW", "FF", "FF / FW (95% CI)", "p", "p_adj"]
d = pd.concat([T[(T.metric == "count") & (T.scheme == "pooled") & (T.region == r)] for r in ["CTXpl"] + R3]); assert len(d) == 20
slide("app-table-regions", "Appendix: cell numbers, cortical plate and three regions", "", "Colours merged. Cells per hemisphere, mean ± SD, 5 vs 5. * p_adj &lt; 0.05. p_adj: 5 tests in the cortical plate, 15 in the three regions.",
      tab([["Region", "Class"] + h5] + rows(d, lambda r: ["Hippocampal formation" if r.region == "HPF" else REG[r.region], HEAD[r.cls][0]]), [18, 15, 17, 17, 15, 8, 10], "tight", [n + 1 for n, z in enumerate(d.significant) if z]), "Source: tests.csv of run 1213_01_tsc_ctx, 4-channel analysis.")
d = TI[TI.metric == "count"].sort_values("ratio", ascending=False); assert len(d) == 17
slide("app-table-areas", "Appendix: astro numbers in the 17 isocortex areas", "", "Cells per hemisphere, mean ± SD, 5 vs 5. p_adj: 17 tests. Exploratory.", tab([["Area"] + h5] + rows(d, lambda r: [r.region]), [12, 21, 21, 22, 12, 12], "tight"), "Source: tests.csv of run 1213_02_tsc_isocortex.")

# write -----------------------------------------------------------------------
CSS = open(HERE + "/slides.css", encoding="utf8").read()
open(P + "/deck.css", "w", encoding="utf8", newline="\n").write(CSS)
for id, h in SL: open(f"{P}/slides/{id}.html", "w", encoding="utf8", newline="\n").write(h)
G = "https://fonts.googleapis.com/css2?family="
json.dump({"v": 5, "createdOnFiles": {"v": 1, "at": NOW}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]}, "title": "TSC FF vs FW: 4-channel cell statistics", "cover": "cover", "order": [i for i, _ in SL],
 "sections": {"s1": {"description": "How cells are classed and how the groups are compared.", "start": "cover"}, "s2": {"description": "Cortical plate, colours merged and by colour.", "start": "ctx"}, "s3": {"description": "Three regions, colours merged and by colour.", "start": "regions"},
              "s4": {"description": "17 isocortex areas, astro only.", "start": "areas"}, "s5": {"description": "Main caveat and summary.", "start": "caveat"}, "s6": {"description": "Appendix: density, share and number tables.", "start": "app-ctx"}},
 "faces": {"space-grotesk": {"family": "Space Grotesk", "href": G + "Space+Grotesk:wght@300..700&display=swap"}, "inter": {"family": "Inter", "href": G + "Inter:wght@400;600;700&display=swap"}}, "designSystems": []},
 open(P + "/deck.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
# local preview: four slides a page, connectors drawn as svg lines
def con(mm):
    g = dict(re.findall(r'(\w+)="([^"]*)"', mm.group(0)))
    return f'<svg style="position:absolute;left:0;top:0" width="1920" height="1080"><path d="M{g["x1"]} {g["y1"]}L{g["x2"]} {g["y2"]}" stroke="#6B7789" stroke-width="2"/></svg>'
PRE = "*{margin:0}body>section{width:1920px;height:1080px;overflow:hidden;box-sizing:border-box;position:relative}aside{display:none}table{width:100%;border-collapse:separate;border-spacing:0;border:solid #0003;border-width:2px 0 0 2px}th,td{padding:.35em .6em;text-align:left;border:solid #0003;border-width:0 2px 2px 0}x-shape{display:block;border-radius:50%}"
os.makedirs(ROOT + "/prev", exist_ok=True)
for n in range(0, 20, 4):
    open(f"{ROOT}/prev/p{n//4}.html", "w", encoding="utf8").write(f'<!DOCTYPE html><meta charset="utf8"><link rel="stylesheet" href="{G}Space+Grotesk:wght@300..700&family=Inter:wght@400;600;700&display=swap"><style>{PRE}{CSS}</style>' + re.sub(r"<x-connector.*?</x-connector>", con, "".join(h for _, h in SL[n:n + 4])))
for id, h in SL: print(id, len(h) // 1024, "KB, elements", len(re.findall(r"<(?:p|h\d|div|svg|x-\w+|table)\b", h)), ", largest svg KB", max([len(z) for z in re.findall(r"<svg.*?</svg>", h, re.S)] or [0]) // 1024)
