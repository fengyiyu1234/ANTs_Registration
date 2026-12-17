"""Slides 13 (ctx) and 16 (regions-map): add a Density row (4-channel, 5 vs 5, colours merged).
density_rows.py <slides_in> <slides_out> [map_scale]
Each Density map is a copy of the Number map of the same class, refilled with the density FF / FW
(ratio of geometric means, tests.csv of run 1213_01_tsc_ctx). No test is recomputed."""
import re, sys, numpy as np, pandas as pd
sys.path.insert(0, "Y:/Fengyi/Registration_ants")
from stats import plot_style as ps
src, out = sys.argv[1:3]
T = pd.read_csv("X:/Fengyi/TSC/stats/1213_01_tsc_ctx/tests.csv")
T = T[(T.analysis == "4ch") & (T.variant == "main") & (T.scheme == "pooled")]
D = T[T.metric == "density"].set_index(["region", "cls"]); C = T[T.metric == "count"].set_index(["region", "cls"])
CM = ps.diverging_cmap()
hx = lambda r: "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in CM(float(np.clip((np.log2(r) + 1.5) / 3, 0, 1)))[:3])
N = {"Astro": "astro", "Oligo": "oligo", "Double positive": "progenitor", "Double-negative glia": "glia_neg", "Non-glia": "non_glia"}
SH = {"Isocortex": "Iso", "OLF": "OLF", "HPF": "HPF"}
rd = lambda p: open(p, encoding="utf8", newline="").read()
def rep(h, a, b): assert h.count(a) == 1, (a[:80], h.count(a)); return h.replace(a, b)

def outline(r):
    """Same outline rule as the Number maps: solid p_adj < 0.05, dashed p < 0.05 only before correction."""
    if r.p_adj < .05: return ' stroke="#111" stroke-width="2.0"'
    if r.p < .05: return ' stroke="#111" stroke-width="2.0" stroke-dasharray="6 4"'
    return None

def dens_svg(svg, name, regs):
    """Copy of a Number map: region fills -> density colours, significance outlines redrawn for density."""
    cls = N[name]; fills = re.findall(r'fill="(#[0-9a-f]{6})" stroke="#fff"', svg); assert len(fills) == len(regs), (name, fills)
    for f, g in zip(fills, regs): assert f == hx(C.loc[(g, cls)].ratio), (name, g, f)   # region paths are in label order
    paths = re.findall(r'<path d="[^"]*" fill="#[0-9a-f]{6}" stroke="#fff"[^>]*/>', svg)
    svg, k = re.subn(r'<path d="[^"]*" fill="none" stroke="#(?:111|000)"[^>]*/>', "", svg)   # count outlines out
    assert svg.count('fill="none"') == 0, name
    for p, g in zip(paths, regs):
        r = D.loc[(g, cls)]; q = p.replace(f'fill="{hx(C.loc[(g, cls)].ratio)}"', f'fill="{hx(r.ratio)}"'); o = outline(r)
        if o: q += '<path d="' + re.search(r'd="([^"]*)"', p).group(1) + '" fill="none"' + o + "/>"
        svg = svg.replace(p, q, 1)
    lab = ", ".join(f"{g} {D.loc[(g, cls)].ratio:.2f}×" for g in regs)
    return re.sub(r'aria-label="[^"]*"', f'aria-label="Atlas map, {name}, Density: {lab}"', svg, count=1)

def star(r): return " *" if r.p_adj < .05 else ""

# slide 13: cortical plate -----------------------------------------------------
h = rd(f"{src}/ctx.html")
row = re.search(r'<div class="g5" style="[^"]*margin-bottom:16px"><h3 style="font-size:26px">Number</h3>.*?</div></div>(?=<div class="g5")', h, re.S).group(0)
cells = re.findall(r'<div class="mp" style="padding-left:62px">(<svg.*?</svg>)</div>', row, re.S); assert len(cells) == 5
dcells = "".join(f'<div class="mp" style="padding-left:62px">{dens_svg(s, n, ["CTXpl"])}<p>{D.loc[("CTXpl", N[n])].ratio:.2f}×{star(D.loc[("CTXpl", N[n])])}</p></div>' for s, n in zip(cells, N))
G = re.search(r'grid-template-columns:[^;]*;column-gap:6px;', row).group(0)
new = f'<div class="g5" style="{G}margin-bottom:0px"><h3 style="font-size:26px">Density</h3>{dcells}</div>'
# make room: smaller maps in all three map rows, tighter gaps, flatter bars
h = h.replace('<svg width="106" height="142" viewBox="-2 -2 169 226"', '<svg width="80" height="107" viewBox="-2 -2 169 226"')
new = new.replace('<svg width="106" height="142" viewBox="-2 -2 169 226"', '<svg width="80" height="107" viewBox="-2 -2 169 226"')
h = h.replace('class="mp" style="padding-left:62px"', 'class="mp" style="padding-left:75px"'); new = new.replace('class="mp" style="padding-left:62px"', 'class="mp" style="padding-left:75px"')
h = h.replace('<svg width="234" height="162" viewBox="0 0 260 180"', '<svg width="234" height="130" viewBox="0 0 260 180" preserveAspectRatio="none"')
h = rep(h, "column-gap:6px;margin-bottom:22px", "column-gap:6px;margin-bottom:14px")
h = rep(h, "column-gap:6px;margin-bottom:16px", "column-gap:6px;margin-bottom:6px")
i = h.index('<h3 style="font-size:26px">Ratio</h3>'); i = h.rindex('<div class="g5"', 0, i); j = h.index("</div></div>\n", i)
assert "margin-bottom:0px" in h[i:i + 200]; h = h[:i] + h[i:j + 6].replace("margin-bottom:0px", "margin-bottom:6px", 1) + new + h[j + 6:]
h = rep(h, "Ratio: mean proportions.</p>", "Ratio: mean proportions. Density: cells / mm³.</p>")
lo = D.loc["CTXpl"].p_adj.min()
h = rep(h, "color is one value for the whole cortical plate.", f"the Density maps show FF / FW of cells per mm³ of cortical plate, geometric means (5 tests, lowest p_adj {lo:.2f}); color is one value for the whole cortical plate.")
assert h.count("Atlas map, ") == 15
open(f"{out}/ctx.html", "w", encoding="utf8", newline="").write(h)

# slide 16: three regions --------------------------------------------------------
R3 = ["Isocortex", "OLF", "HPF"]
h = rd(f"{src}/regions-map.html")
row = re.search(r'<div class="g5" style="[^"]*"><div class="rl"><h3>Number</h3>.*?(?=<div class="g5" style="[^"]*"><div class="rl"><h3>Ratio)', h, re.S).group(0)
cells = re.findall(r'<div class="mp" style="gap:4px">(<svg.*?</svg>)<div class="vs"', row, re.S); assert len(cells) == 5
def vs(n): return '<div class="vs" style="gap:8px">' + "".join(f'<p class="v{" sig" if D.loc[(g, N[n])].p_adj < .05 else ""}">{SH[g]} {D.loc[(g, N[n])].ratio:.2f}×{star(D.loc[(g, N[n])])}</p>' for g in R3) + "</div>"
G = re.match(r'<div class="g5" style="([^"]*)margin-bottom:\d+px">', row).group(1)
new = f'<div class="g5" style="{G}margin-bottom:40px"><div class="rl"><h3>Density</h3><p>cells / mm³</p></div>' + "".join(f'<div class="mp" style="gap:4px">{dens_svg(s, n, R3)}{vs(n)}</div>' for s, n in zip(cells, N)) + "</div>"
h = rep(h, "column-gap:0px;margin-bottom:48px", "column-gap:0px;margin-bottom:28px")
h = rep(h, "column-gap:0px;margin-bottom:70px", "column-gap:0px;margin-bottom:40px")
h = rep(h, "column-gap:0px;margin-bottom:64px", "column-gap:0px;margin-bottom:40px")
h = rep(h, '<div class="key" style="justify-content:flex-start">', new + '<div class="key" style="justify-content:flex-start">')
h = rep(h, "Number: FF / FW, geometric means.", "Number and density: FF / FW, geometric means.")
lo = D.loc[R3].p_adj.min()
h = rep(h, "number is a ratio of geometric means.", f"number and density (cells per mm³ of each region) are ratios of geometric means. Density: 15 tests, lowest p_adj {lo:.2f}.")
assert h.count("Atlas map, ") == 15
open(f"{out}/regions-map.html", "w", encoding="utf8", newline="").write(h)
for (g, c), r in D.loc[["CTXpl"] + R3].iterrows(): print(g, c, f"{r.ratio:.2f}x p={r.p:.3f} p_adj={r.p_adj:.3f}")
