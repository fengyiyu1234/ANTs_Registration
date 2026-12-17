"""Horizontal section of the DeMBA P5 atlas for the comparisons flow slide, one panel per region level:
  ctx    : cortical plate (steps 1-2)
  three  : isocortex, olfactory areas, hippocampal formation (steps 3-4)
  areas  : the 17 isocortex areas, keyed on the slide (step 5)
Olfactory bulb excluded as in the stats. Anterior left.
flow_atlas.py <out_dir> [dv]   dv = DV voxel of the section (20 um), default 220: the level that cuts OLF, HPF
                               and the most isocortex areas together (10 of 17; no level has all)."""
import sys, os; sys.path.insert(0, "Y:/Fengyi/Registration_ants")
import numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy import ndimage as ndi
from stats.ontology import Ontology
out = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 220
A = "Y:/Fengyi/Registration_ants/atlas/DeMBA/"
ont = Ontology.from_json(A + "CCF_v3_ontology.json"); ids = lambda i: ont.ids[ont.descendants_of([i])]
cut = lambda v: v[:, K, :].T                                          # (AP, DV, ML) -> rows ML, cols AP
an = cut(tifffile.imread(A + "DeMBA_P5_annotation.tif")); rf = cut(tifffile.imread(A + "DeMBA_P5_reference.tif")).astype(float)
OB = np.isin(an, np.concatenate([ids(i) for i in (507, 151, 1016)]))
reg = lambda i: np.isin(an, ids(i)) & ~OB
AREAS = dict(FRP=184, MO=500, SS=453, GU=1057, VISC=677, AUD=247, VIS=669, ACA=31, PL=972, ILA=44, ORB=714,
             AI=95, RSP=254, PTLp=22, TEa=541, PERI=922, ECT=895)
PAL = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F",
       "#BAB0AC", "#86BCB6", "#F1CE63", "#D37295", "#A0CBE8", "#FFBE7D", "#8CD17D", "#D4A6C8"]
PANELS = {
    "ctx":   [("Cortical plate", reg(695), "#5F97DB")],
    "three": [("Isocortex", reg(315), "#4E79A7"), ("OLF", reg(698), "#F28E2B"), ("HPF", reg(1089), "#59A14F")],
    "areas": [(n, reg(i), PAL[j]) for j, (n, i) in enumerate(AREAS.items())],
}
brain = ndi.binary_fill_holes(ndi.binary_closing(rf > 18, iterations=3)) | (an > 0)
brain = ndi.binary_opening(brain, iterations=2) | (an > 0)
r, c = np.where(brain); r0, r1, c0, c1 = max(r.min() - 8, 0), r.max() + 8, max(c.min() - 8, 0), c.max() + 8
Z = 4
crop = lambda x: x[r0:r1, c0:c1]
g = ndi.zoom(crop(rf), Z, order=3); g = np.clip((g - 5) / (np.percentile(g, 99.7) - 5), 0, 1) ** .85
H, W = g.shape; os.makedirs(out, exist_ok=True)
for name, items in PANELS.items():
    img = np.repeat(g[..., None], 3, 2) * .8; shown = []
    for lab, m, col in items:
        if m.sum() < 30: continue
        sm = ndi.gaussian_filter(ndi.zoom(crop(m).astype(float), Z, order=1), Z * .45)
        a = np.clip((sm - .35) / .3, 0, 1)[..., None] * .8; img = img * (1 - a) + np.array(to_rgb(col)) * a
        shown.append((lab, sm, m))
    fig = plt.figure(figsize=(W / 200, H / 200), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="bilinear")
    for lab, sm, m in shown:
        ax.contour(sm, [.5], colors="#F4F7FB", linewidths=1.2, alpha=.8)
    ax.axis("off"); fig.savefig(f"{out}/flow_{name}.png", dpi=100, facecolor="black"); plt.close(fig)
    print(name, W, H, [s[0] for s in shown])
