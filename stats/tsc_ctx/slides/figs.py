"""Figures for the 4-channel FF vs FW report. Reads finished results only; no test is recomputed.
   F:/miniconda3/envs/antsreg/python.exe figs.py <out_dir>"""
import os, sys
sys.path.insert(0, "Y:/Fengyi/Registration_ants")
import numpy as np, pandas as pd, tifffile
from stats import plot_style as ps
from stats.ontology import Ontology
ps.apply_rcparams()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage as ndi
plt.rcParams.update({"font.family": "Arial", "savefig.bbox": None, "axes.linewidth": .7})

S = "X:/Fengyi/TSC/stats/"
ATLAS = "Y:/Fengyi/Registration_ants/atlas/DeMBA/"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
T = pd.read_csv(S + "1213_01_tsc_ctx/tests.csv")
T = T[(T.analysis == "4ch") & (T.variant == "main")]
V = pd.read_csv(S + "1213_01_tsc_ctx/per_sample_values.csv")
V = V[(V.analysis == "4ch") & (V.variant == "main")]
TI = pd.read_csv(S + "1213_02_tsc_isocortex/tests.csv")
VI = pd.read_csv(S + "1213_02_tsc_isocortex/per_sample_values.csv")

CLS = ["astro", "oligo", "progenitor", "glia_neg", "non_glia"]
HEAD = {"astro": ("Astro", "Sox9+ Olig2\u2212"), "oligo": ("Oligo", "Sox9\u2212 Olig2+"),
        "progenitor": ("Progenitor", "Sox9+ Olig2+"), "glia_neg": ("Glia, marker-neg.", "Sox9\u2212 Olig2\u2212"),
        "non_glia": ("Non-glia", "Sox9\u2212 Olig2\u2212")}
COL = ["GFP", "RFP", "GFP_RFP"]
COLN = {"GFP": "GFP only", "RFP": "RFP only", "GFP_RFP": "GFP + RFP"}
DOT = {"GFP": "#2e9e4f", "RFP": "#d2343a", "GFP_RFP": "#e0b400"}
REG = {"CTXpl": "Cortical plate", "Isocortex": "Isocortex", "OLF": "Olfactory areas", "HPF": "Hippocampal fm."}
AREAS = dict(FRP=184, MO=500, SS=453, GU=1057, VISC=677, AUD=247, VIS=669, ACA=31, PL=972, ILA=44, ORB=714,
             AI=95, RSP=254, PTLp=22, TEa=541, PERI=922, ECT=895)
ACC = "#b3261e"
LIM = 1.5
CMAP = ps.diverging_cmap()


def one(df, **k):
    for c, v in k.items(): df = df[df[c] == v]
    assert len(df) == 1, (k, len(df))
    return df.iloc[0]

def sub(df, **k):
    for c, v in k.items(): df = df[df[c] == v]
    assert len(df) == 10, (k, len(df))
    return df

def fp(p): return f"{p:.3f}" if p >= .001 else f"{p:.1g}"

def panel(ax, d, t, scale=1, small=False, adj=True):
    for x, (g, k) in enumerate((("FW", "a"), ("FF", "b"))):
        v = d[d.group == g]["value"].to_numpy() * scale
        ax.bar(x, v.mean(), .6, color=ps.GROUP_FILL[k], zorder=1)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color=ps.INK_SOFT, lw=1.1, capsize=3, zorder=2)
        ax.plot(x + np.linspace(-.19, .19, len(v)), v, "o", ms=4.2 if small else 5.5, mfc=ps.GROUP_COLORS[k], mec="white", mew=.6, zorder=3)
    top = max(d["value"].max() * scale, max((d[d.group == g]["value"].mean() + d[d.group == g]["value"].std(ddof=1)) * scale for g in ("FW", "FF")))
    ax.set_ylim(0, top * 1.36)
    ax.set_xlim(-.6, 1.6)
    if adj:
        sig = bool(t.significant)
        s = f"$p_{{adj}}$ = {fp(t.p_adj)}" + (" *" if sig else "")
        s = f"p_adj {fp(t.p_adj)}" + (" *" if sig else (f"  (p {fp(t.p)})" if t.p < .05 else ""))
    else:
        sig = False; s = f"p {fp(t.p)}"
    ax.text(.5, top * 1.33, f"{t.ratio:.2f}\u00d7", ha="center", va="top", fontsize=9 if small else 11, color=ACC if sig else ps.INK, fontweight="bold")
    ax.text(.5, top * 1.33, ("\n" if 1 else "") + s, ha="center", va="top", fontsize=8 if small else 9.5, color=ACC if sig else ps.INK_SOFT,
            fontweight="bold" if sig else "normal", linespacing=1.25)
    ax.set_xticks([0, 1], ["FW", "FF"]); ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3 if small else 4))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:g}k" if abs(v) >= 1000 else f"{v:g}"))
    ax.tick_params(labelsize=8.5 if small else 9.5)

def colhead(fig, axes, size=11):
    for ax, c in zip(axes, CLS):
        b = ax.get_position(); x = (b.x0 + b.x1) / 2; h = fig.get_figheight()
        fig.text(x, b.y1 + .28 / h, HEAD[c][0], ha="center", fontsize=size, fontweight="bold")
        fig.text(x, b.y1 + .08 / h, HEAD[c][1], ha="center", fontsize=size - 1.5, color=ps.INK_SOFT)

def rowlab(fig, ax, text, sub_="", dot=None, x=.0):
    b = ax.get_position(); y = (b.y0 + b.y1) / 2; h, w = fig.get_figheight(), fig.get_figwidth()
    if dot:
        fig.add_artist(Line2D([x + .08 / w], [y + .08 / h], marker="o", ms=9, color=dot, ls=""))
    fig.text(x + (.22 / w if dot else 0), y + .08 / h, text, fontsize=11, fontweight="bold", va="center")
    fig.text(x + (.22 / w if dot else 0), y - .13 / h, sub_, fontsize=9, color=ps.INK_SOFT, va="center")

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=220); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig); print(name)

def axgrid(fig, nr, nc, l, r, t, b, gw, gh):
    """inches -> axes"""
    W, H = fig.get_size_inches()
    w = (W - l - r - gw * (nc - 1)) / nc; h = (H - t - b - gh * (nr - 1)) / nr
    return np.array([[fig.add_axes([(l + j * (w + gw)) / W, (b + (nr - 1 - i) * (h + gh)) / H, w / W, h / H]) for j in range(nc)] for i in range(nr)])

# ---- atlas -----------------------------------------------------------------
ont = Ontology.from_json(ATLAS + "CCF_v3_ontology.json")
ann = tifffile.imread(ATLAS + "DeMBA_P5_annotation.tif")[:, :, 285:]      # right hemisphere, (AP, DV, ML), 20 um
ref = tifffile.imread(ATLAS + "DeMBA_P5_reference.tif")[:, :, 285:]
ids = lambda i: ont.ids[ont.descendants_of([i])]
EXCL = np.concatenate([ids(i) for i in (507, 151, 1016)])

def sec(k):
    a = ann[k]; m = {"_brain": a > 0, "_ref": ref[k]}
    ok = ~np.isin(a, EXCL)
    for n, i in (("CTXpl", 695), ("Isocortex", 315), ("OLF", 698), ("HPF", 1089), *AREAS.items()):
        m[n] = np.isin(a, ids(i)) & ok
    return m

def edges(m):  # smooth region outline
    return ndi.gaussian_filter(ndi.zoom(m.astype(float), 3, order=1), 1.6)

def draw(ax, m, vals, box, sigs, raws, lw=2.0):
    r0, r1, c0, c1 = box
    b = m["_brain"][r0:r1, c0:c1]
    g = m["_ref"][r0:r1, c0:c1].astype(float) / 255
    img = np.ones(b.shape + (4,)); img[..., 3] = b
    img[b, :3] = (.80 + .18 * np.clip(g, 0, 1))[b][:, None]
    ext = (c0 - .5, c1 - .5, r1 - .5, r0 - .5)
    ax.imshow(img, extent=ext, interpolation="nearest")
    for n, v in vals.items():
        mm = m[n][r0:r1, c0:c1]
        if not mm.any(): continue
        rgba = np.zeros(b.shape + (4,)); rgba[..., :3] = CMAP((v + LIM) / (2 * LIM))[:3]; rgba[..., 3] = mm
        ax.imshow(rgba, extent=ext, interpolation="nearest")
    X = np.linspace(c0 - .5 + 1/6, c1 - .5 - 1/6, (c1 - c0) * 3); Y = np.linspace(r0 - .5 + 1/6, r1 - .5 - 1/6, (r1 - r0) * 3)
    def out(n, **k):
        e = edges(m[n][r0:r1, c0:c1])
        if e.max() > .5: ax.contour(X, Y, e, [.5], **k)
    for n in vals: out(n, colors="white", linewidths=.7)
    for n in raws:   # inset, so the dashes of two neighbours never merge into a solid line
        q = np.pad(m[n][r0:r1, c0:c1], 6); e = edges(ndi.distance_transform_edt(q) > 3.2)[18:-18, 18:-18]
        if e.max() > .5: ax.contour(X, Y, e, [.5], colors="#111111", linewidths=lw * .6, linestyles=[(0, (2.2, 1.6))])
    for n in sigs: out(n, colors="black", linewidths=lw)
    ax.set_aspect("equal"); ax.set_xlim(c0 - .5, c1 - .5); ax.set_ylim(r1 - .5, r0 - .5); ax.axis("off")

def boxof(ms, pad=5):
    b = np.any([m["_brain"] for m in ms], 0); r = np.where(b.any(1))[0]; c = np.where(b.any(0))[0]
    return max(r[0] - pad, 0), min(r[-1] + pad, b.shape[0]), 0, min(c[-1] + pad, b.shape[1])

def mapkey(fig, y=.0, x0=.0, raw=True):
    """colour bar + outline key along the bottom; y in inches"""
    W, H = fig.get_size_inches()
    cax = fig.add_axes([(x0 + 2.35) / W, (y + .2) / H, 2.6 / W, .13 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-LIM, LIM), CMAP), cax=cax, orientation="horizontal", ticks=[-1.5, -1, -.5, 0, .5, 1, 1.5])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5, length=2, pad=1.5)
    fig.text((x0 + 2.25) / W, (y + .265) / H, "log2(FF / FW)   FF lower", ha="right", va="center", fontsize=9)
    fig.text((x0 + 5.05) / W, (y + .265) / H, "FF higher", ha="left", va="center", fontsize=9)
    xx = x0 + 6.2
    fig.add_artist(Line2D([xx / W, (xx + .35) / W], [(y + .265) / H] * 2, color="black", lw=2.2))
    fig.text((xx + .45) / W, (y + .265) / H, "* p_adj < 0.05", va="center", fontsize=9, fontweight="bold")
    fig.add_artist(Line2D([(xx + 1.65) / W, (xx + 2.0) / W], [(y + .265) / H] * 2, color="#222222", lw=1.3, ls=(0, (2.2, 1.6))))
    fig.text((xx + 2.1) / W, (y + .265) / H, "p < 0.05 before correction only (not significant)", va="center", fontsize=9)

def stat(metric, region, cls, scheme="pooled"): return one(T, metric=metric, region=region, cls=cls, scheme=scheme)

def split(rs):
    """{region: row} -> vals, sigs, raws"""
    return ({n: np.log2(t.ratio) for n, t in rs.items()}, [n for n, t in rs.items() if t.significant],
            [n for n, t in rs.items() if not t.significant and t.p < .05])

MID = sec(292); BOX = boxof([MID])
def lab(t): return f"{np.log2(t.ratio):+.2f}".replace("-", "\u2212") + (" *" if t.significant else "")

# 1 cortical plate pooled: bars over maps ------------------------------------
fig = plt.figure(figsize=(12.3, 5.05)); ax = axgrid(fig, 1, 5, .75, .05, .55, 2.62, .5, 0)[0]
for a, c in zip(ax, CLS): panel(a, sub(V, metric="count", region="CTXpl", cls=c, scheme="pooled"), stat("count", "CTXpl", c))
ax[0].set_ylabel("Cells per hemisphere"); colhead(fig, ax)
H = 5.05
for a, c in zip(ax, CLS):
    b = a.get_position(); m = fig.add_axes([b.x0, .62 / H, b.width, 1.62 / H]); t = stat("count", "CTXpl", c)
    draw(m, MID, *(lambda q: (q[0], BOX, q[1], q[2]))(split({"CTXpl": t})))
    fig.text((b.x0 + b.x1) / 2, .47 / H, "log2 = " + lab(t), ha="center", va="center", fontsize=10.5, fontweight="bold" if t.significant else "normal", color=ACC if t.significant else ps.INK)
mapkey(fig, y=.02); save(fig, "01_ctx_pooled")

# 2 cortical plate by colour --------------------------------------------------
def bars3(name, rows, get):
    fig = plt.figure(figsize=(12.3, 5.05)); ax = axgrid(fig, 3, 5, 1.95, .05, .5, .25, .5, .3)
    for i, r in enumerate(rows):
        for j, c in enumerate(CLS): panel(ax[i, j], *get(r, c), small=True)
        rowlab(fig, ax[i, 0], *((COLN[r], "cells / hemisphere", DOT[r]) if r in COL else (REG[r], "cells / hemisphere")))
    colhead(fig, ax[0]); save(fig, name)
def maps3(name, rows, regions, get, cap):
    fig = plt.figure(figsize=(12.3, 5.05)); ax = axgrid(fig, 3, 5, 1.55, .05, .5, .5, .1, .2)
    for i, r in enumerate(rows):
        for j, c in enumerate(CLS):
            rs = {g: get(r, c, g) for g in regions}; v, s, w = split(rs)
            b = ax[i, j].get_position(); W = 12.3
            ax[i, j].set_position([b.x0, b.y0, b.width * .56, b.height]); ax[i, j].set_anchor("E")
            draw(ax[i, j], MID, v, BOX, s, w, 1.8)
            for k, (g, t) in enumerate(rs.items()):
                y = (b.y0 + b.height * ((.5,) if len(rs) == 1 else (.76, .5, .24))[k])
                q = "" if len(rs) == 1 else {"Isocortex": "Iso ", "OLF": "OLF ", "HPF": "HPF "}[g]
                fig.text(b.x0 + b.width * .59, y, q + lab(t), fontsize=9.5, va="center", fontweight="bold" if t.significant else "normal", color=ACC if t.significant else ps.INK)
        rowlab(fig, ax[i, 0], *(cap(r)))
    for j, c in enumerate(CLS):
        x = (1.55 + j * ((12.3 - 1.6 - .4) / 5 + .1) + (12.3 - 2.0) / 10) / 12.3
        fig.text(x, 1 - .2 / 5.05, HEAD[c][0], ha="center", fontsize=11, fontweight="bold"); fig.text(x, 1 - .4 / 5.05, HEAD[c][1], ha="center", fontsize=9.5, color=ps.INK_SOFT)
    mapkey(fig, y=.02); save(fig, name)
ccap = lambda r: (COLN[r], "", DOT[r])
bars3("02_ctx_color_bars", COL, lambda r, c: (sub(V, metric="count", region="CTXpl", cls=f"{c}|{r}", scheme="split"), stat("count", "CTXpl", f"{c}|{r}", "split")))
maps3("03_ctx_color_maps", COL, ["CTXpl"], lambda r, c, g: stat("count", g, f"{c}|{r}", "split"), ccap)
# 3 three regions pooled -------------------------------------------------------
R3 = ["Isocortex", "OLF", "HPF"]
bars3("04_sub_pooled_bars", R3, lambda r, c: (sub(V, metric="count", region=r, cls=c, scheme="pooled"), stat("count", r, c)))
MET = {"count": ("Number", "cells / hemisphere"), "density": ("Density", "cells / mm\u00b3"), "fraction": ("Share", "of MADM cells, odds ratio")}
fig = None
maps3("05_sub_pooled_maps", ["count", "density", "fraction"], R3, lambda r, c, g: stat(r, g, c), lambda r: MET[r])
# 4 three regions by colour ----------------------------------------------------
for k, g in enumerate(R3):
    bars3(f"06{'abc'[k]}_{g}_color_bars", COL, lambda r, c, g=g: (sub(V, metric="count", region=g, cls=f"{c}|{r}", scheme="split"), stat("count", g, f"{c}|{r}", "split")))
maps3("07_sub_color_maps", COL, R3, lambda r, c, g: stat("count", g, f"{c}|{r}", "split"), ccap)

# 5 isocortex areas -----------------------------------------------------------
order = one_ = TI[TI.metric == "count"].sort_values("ratio", ascending=False)["region"].tolist()
fig = plt.figure(figsize=(12.3, 5.05)); ax = axgrid(fig, 3, 6, .5, .05, .25, .25, .42, .42)
for a, n in zip(ax.flat, order):
    panel(a, sub(VI, metric="count", cls="astro", region=n), one(TI, metric="count", region=n), small=True); a.set_title(n, fontsize=10.5, fontweight="bold", pad=3)
a = ax.flat[17]; a.axis("off")
a.legend(handles=[Patch(color=ps.GROUP_FILL["a"], label="FW, mean \u00b1 SD"), Patch(color=ps.GROUP_FILL["b"], label="FF, mean \u00b1 SD"),
                  Line2D([], [], ls="", marker="o", color=ps.INK_SOFT, label="one animal"), Line2D([], [], ls="", label="y: number of astro cells")], loc="center left", bbox_to_anchor=(-.1, .5), fontsize=9)
save(fig, "08_iso_areas_bars")

APS = [95, 145, 212, 280, 320]; SEC = [sec(k) for k in APS]; BB = boxof(SEC)
def isomap(name, metrics, df=TI, cls=None, labels=True, rowh=None):
    n = len(metrics); H = 4.6 if n == 1 else 5.05
    fig = plt.figure(figsize=(12.3, H)); L = .4 if n == 1 else 1.4
    ax = axgrid(fig, n, 5, L, .42 if n == 1 else .05, .28, .62, .52 if n == 1 else .08, .12)
    for i, me in enumerate(metrics):
        rs = {a: one(df, metric=me, region=a) if cls is None else one(df, metric=me, region=a, cls=cls) for a in AREAS}
        v, s, w = split(rs)
        for j, m in enumerate(SEC):
            draw(ax[i, j], m, v, BB, s, w, 2); 
            if labels:
                for q in AREAS:
                    L_, k = ndi.label(m[q]); 
                    if not k: continue
                    z = ndi.sum(m[q], L_, range(1, k + 1)); big = int(np.argmax(z)) + 1
                    if z.max() < 60: continue
                    d = ndi.distance_transform_edt(np.pad(L_ == big, 1))[1:-1, 1:-1]; r, c = np.unravel_index(d.argmax(), d.shape)
                    dark = abs(v[q]) > 1.0
                    inside = d.max() > 15
                    if inside: ax[i, j].text(c, r, q, ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if dark else ps.INK)
                    else:
                        med = c < 70
                        LEFT.setdefault((i, j), []).append((q, r, c, med))
                for side in (True, False):
                    last = -99
                    for q, r, c, med in sorted((z for z in LEFT.get((i, j), []) if z[3] == side), key=lambda z: z[1]):
                        row = np.where(m["_brain"][int(r)])[0]; y = max(r, last + 17); last = y
                        xt = row[0] - 10 if med else row[-1] + 12
                        ax[i, j].annotate(q, (c, r), (xt, y), fontsize=8.5, fontweight="bold", ha="right" if med else "left", va="center", annotation_clip=False,
                                          arrowprops=dict(arrowstyle="-", lw=.6, color=ps.INK_SOFT, shrinkA=1, shrinkB=0))
        if n > 1: rowlab(fig, ax[i, 0], *MET[me])
    if n == 1:
        for j in range(5): ax[0, j].set_title(["anterior", "", "", "", "posterior"][j], fontsize=9.5, color=ps.INK_SOFT)
    mapkey(fig, y=.02); save(fig, name)
LEFT = {}; isomap("09_iso_areas_map", ["count"])
LEFT = {}; isomap("A3_iso_areas_density_share", ["density", "fraction"], labels=False)

# 6 number vs volume ----------------------------------------------------------
fig = plt.figure(figsize=(7.6, 4.6)); ax = axgrid(fig, 2, 2, .75, .05, .3, .3, .75, .6)
P = [("Cortical plate volume (mm\u00b3)", sub(V, metric="volume", region="CTXpl", scheme="total"), one(T, metric="volume", region="CTXpl", scheme="total"), 1, False),
     ("Astro number", sub(V, metric="count", region="CTXpl", cls="astro"), stat("count", "CTXpl", "astro"), 1, True),
     ("Astro density (cells / mm\u00b3)", sub(V, metric="density", region="CTXpl", cls="astro"), stat("density", "CTXpl", "astro"), 1, True),
     ("Astro share (% of MADM cells; odds ratio)", sub(V, metric="fraction", region="CTXpl", cls="astro"), stat("fraction", "CTXpl", "astro"), 100, True)]
for a, (ti, d, t, s, adj) in zip(ax.flat, P): panel(a, d, t, s, adj=adj); a.set_title(ti, fontsize=10.5, fontweight="bold", loc="left")
save(fig, "10_volume")

# appendix: density and share in cortical plate --------------------------------
fig = plt.figure(figsize=(12.3, 5.05)); ax = axgrid(fig, 2, 5, 1.95, .05, .55, .3, .5, .4)
for i, (me, s) in enumerate((("density", 1), ("fraction", 100))):
    for j, c in enumerate(CLS): panel(ax[i, j], sub(V, metric=me, region="CTXpl", cls=c, scheme="pooled"), stat(me, "CTXpl", c), s)
    rowlab(fig, ax[i, 0], *(MET[me] if i == 0 else ("Share", "% of MADM cells;\nodds ratio on top")))
colhead(fig, ax[0]); save(fig, "A1_ctx_density_share")

# cover: astro number, one section, transparent
fig = plt.figure(figsize=(5.2, 6.2)); a = fig.add_axes([.02, .02, .96, .96]); fig.patch.set_alpha(0); a.patch.set_alpha(0)
rs = {q: one(TI, metric="count", region=q) for q in AREAS}; draw(a, SEC[2], split(rs)[0], boxof([SEC[2]]), [], [])
fig.savefig(f"{OUT}/00_cover.png", dpi=220, transparent=True)
