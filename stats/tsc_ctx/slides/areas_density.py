"""Slide 23 (areas-map): add a row of astro density maps for the 17 isocortex areas.
areas_density.py <areas-map.html in> <out.html> [scale]
Each density section is a copy of the number section above it. Area paths carry no names; they are drawn in
the area order of tests.csv (1213_02_tsc_isocortex), so each path is matched to an area by that order, its number
colour and its outline, and the match must be unique. No test is recomputed."""
import re, sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "Y:/Fengyi/Registration_ants")
from stats import plot_style as ps
src, out = sys.argv[1:3]; SC = float(sys.argv[3]) if len(sys.argv) > 3 else .72
T = pd.read_csv("X:/Fengyi/TSC/stats/1213_02_tsc_isocortex/tests.csv"); T = T[T.cls == "astro"]
C = T[T.metric == "count"].set_index("region"); D = T[T.metric == "density"].set_index("region")
AREAS = list(C.index); assert len(AREAS) == 17 and list(D.index) == AREAS
CM = ps.diverging_cmap()
hx = lambda r: "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in CM(float(np.clip((np.log2(r) + 1.5) / 3, 0, 1)))[:3])
def mark(r): return "solid" if r.p_adj < .05 else "dash" if r.p < .05 else None
h = open(src, encoding="utf8", newline="").read()
UP = 40   # number row moves up to make room

def match(paths, solid, ndash):
    """All ways to read the region paths as an ordered subsequence of AREAS with the right colour and outlines."""
    fills = [re.search(r'fill="(#[0-9a-f]{6})"', p).group(1) for p in paths]; res = []
    def go(i, j, acc):
        if i == len(paths):
            if {AREAS[a] for a, p in zip(acc, paths) if p in solid} == {AREAS[a] for a in acc if mark(C.loc[AREAS[a]]) == "solid"} \
               and sum(mark(C.loc[AREAS[a]]) == "dash" for a in acc) == ndash: res.append([AREAS[a] for a in acc])
            return
        for a in range(j, 17):
            if hx(C.loc[AREAS[a]].ratio) == fills[i]: go(i + 1, a + 1, acc + [a])
    go(0, 0, []); return res

secs = list(re.finditer(r'<svg xmlns="http://www.w3.org/2000/svg" viewBox="([^"]*)" aria-label="Coronal section (\d) of 5[^"]*" class="pin" style="([^"]*)">(.*?)</svg>', h, re.S))
assert len(secs) == 5
new = []; seen = set()
for m in secs:
    vb, n, st, body = m.groups()
    reg = re.findall(r'<path d="[^"]*" fill="#[0-9a-f]{6}" stroke="#fff"[^>]*/>', body)
    solid_d = set(re.findall(r'<path d="([^"]*)" fill="none" stroke="#000"', body)); ndash = len(re.findall(r'stroke-dasharray', body))
    solid = {p for p in reg if re.search(r'd="([^"]*)"', p).group(1) in solid_d}
    mm = match(reg, solid, ndash); assert len(mm) == 1, (n, mm); names = mm[0]; seen |= set(names); print("section", n, names)
    parts = [re.search(r'<path d="[^"]*" fill="#E3E6EB"/>', body).group(0), re.search(r'<path d="[^"]*" fill="#EFF1F4"[^>]*/>', body).group(0)]
    for p, a in zip(reg, names):
        r = D.loc[a]; parts.append(re.sub(r'fill="#[0-9a-f]{6}"', f'fill="{hx(r.ratio)}"', p, count=1))
    for p, a in zip(reg, names):   # density outlines: same rule as the number maps
        r = D.loc[a]; d = re.search(r'd="([^"]*)"', p).group(1)
        if mark(r) == "solid": parts.append(f'<path d="{d}" fill="none" stroke="#000" stroke-width="4"/>')
        if mark(r) == "dash": parts.append(f'<path d="{d}" fill="none" stroke="#111" stroke-width="2.0" stroke-dasharray="6 4"/>')
    left, top, w, hh = (float(re.search(k + r":([\d.]+)px", st).group(1)) for k in ("left", "top", "width", "height"))
    cx, bot = left + w / 2, top + hh - UP
    W, H = w * SC, hh * SC; y0 = bot + 16 + 281 * SC - H   # bottom-aligned, under the number row
    lab = ", ".join(f"{a} {D.loc[a].ratio:.2f}×" for a in names)
    nst = re.sub(r"left:[\d.]+px", f"left:{cx-W/2:.0f}px", st); nst = re.sub(r"width:[\d.]+px", f"width:{W:.0f}px", nst)
    nst = re.sub(r"height:[\d.]+px", f"height:{H:.0f}px", nst); nst = re.sub(r"top:[\d.]+px", f"top:{y0:.0f}px", nst)
    new.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" aria-label="Coronal section {n} of 5, isocortex areas colored by FF / FW of astrocyte density: {lab}" class="pin" style="{nst}">{"".join(parts)}</svg>')
assert seen == set(AREAS), set(AREAS) - seen
DB = y0 + H   # bottom of density row (all bottom-aligned)

# move the number row, its labels and anterior / posterior up; key and abbreviations down
def shift(m, dy): return m.group(0).replace(f"top:{m.group(1)}px", f"top:{int(m.group(1)) + dy}px")
h = re.sub(r'<svg xmlns[^>]*class="pin" style="[^"]*top:(\d+)px"', lambda m: shift(m, -UP), h)
h = re.sub(r'<p class="al" style="[^"]*top:(\d+)px"', lambda m: shift(m, -UP), h)
h = re.sub(r'<p class="al lt4" style="[^"]*top:(\d+)px"', lambda m: shift(m, -24), h)   # anterior / posterior: room for a 2-line caption
KT, AT = int(DB + 22), int(DB + 84)
h, k = re.subn(r'(<div class="key pinkey" style="[^"]*)top:681px', rf"\1top:{KT}px", h); assert k == 1
h, k = re.subn(r'(<p class="ab" style="[^"]*)top:753px', rf"\1top:{AT}px", h); assert k == 1
H3 = 'style="box-sizing:border-box;position:absolute;left:128px;width:240px;font-family:Inter, Arial, sans-serif;font-size:26px;font-weight:700;line-height:1.25;color:#14263f;margin:0;top:%dpx"'
rows = f'<h3 {H3 % (296)}>Number</h3>\n<h3 {H3 % (int(DB - 156 * SC - 60))}>Density</h3>\n'
i = h.index("</svg>", h.index('Coronal section 5 of 5')) + 6   # after the last number section
h = h[:i] + "\n" + "\n".join(new) + "\n" + rows + h[i:]
lo = D.p_adj.min(); raw = ", ".join(f"{a} {D.loc[a].ratio:.2f}×" for a in AREAS if D.loc[a].p < .05)
h = h.replace(" 6 pass correction.</p>", f" 6 pass correction. Density: none passes; {raw} at p &lt; 0.05 before correction.</p>", 1)
assert "Density: none passes" in h
h = h.replace("p_adj: 17 tests. ×: FF / FW, geometric means.</p>", "p_adj: 17 tests per row. ×: FF / FW, geometric means. Density: cells / mm³.</p>", 1); assert "17 tests per row" in h
h = h.replace("at the same scale.", f"at the same scale. Bottom row: astro density (cells / mm³ of each area), same sections at {SC:.0%} size, lowest p_adj {lo:.2f}.", 1)
open(out, "w", encoding="utf8", newline="").write(h)
for a in AREAS: r = D.loc[a]; print(a, f"{r.ratio:.2f}x p={r.p:.3f} p_adj={r.p_adj:.3f}")
