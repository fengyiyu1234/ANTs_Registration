"""Sections of the DeMBA P5 standard atlas (reference image) for the caveat slide:
cortical plate, corpus callosum and the excluded olfactory bulb drawn over it. Anterior left.
sagittal_atlas.py <out.png> [plane] [index]
  plane sagittal   (default): index = ML voxel, 285 = midline, 20 um; default 300 = 0.3 mm lateral
  plane horizontal          : index = DV voxel; default 140, through the genu of the corpus callosum"""
import sys; sys.path.insert(0, "Y:/Fengyi/Registration_ants")
import numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy import ndimage as ndi
from stats.ontology import Ontology
out = sys.argv[1]; PLANE = sys.argv[2] if len(sys.argv) > 2 else "sagittal"
K = int(sys.argv[3]) if len(sys.argv) > 3 else {"sagittal": 300, "horizontal": 140}[PLANE]
A = "Y:/Fengyi/Registration_ants/atlas/DeMBA/"
ont = Ontology.from_json(A + "CCF_v3_ontology.json"); ids = lambda i: ont.ids[ont.descendants_of([i])]
cut = {"sagittal": lambda v: v[:, :, K].T, "horizontal": lambda v: v[:, K, :].T}[PLANE]   # volume is (AP, DV, ML) -> rows DV or ML, cols AP
an = cut(tifffile.imread(A + "DeMBA_P5_annotation.tif")); rf = cut(tifffile.imread(A + "DeMBA_P5_reference.tif")).astype(float)
OB = np.concatenate([ids(i) for i in (507, 151, 1016)])             # same exclusion as the stats
M = {"ob": np.isin(an, OB), "ctx": np.isin(an, ids(695)) & ~np.isin(an, OB), "cc": np.isin(an, ids(776))}
COL = {"ctx": ("#B9A6DB", .55), "cc": ("#4B2C83", .85), "ob": ("#EEF1F5", .45)}
brain = ndi.binary_fill_holes(ndi.binary_closing(rf > 18, iterations=3)) | (an > 0)
brain = ndi.binary_opening(brain, iterations=2) | (an > 0)
r, c = np.where(brain); r0, r1, c0, c1 = max(r.min() - 8, 0), r.max() + 8, max(c.min() - 8, 0), c.max() + 8
Z = 4   # smooth upsampling, so the outlines are not pixel stairs
crop = lambda x: x[r0:r1, c0:c1]
g = ndi.zoom(crop(rf), Z, order=3); g = np.clip((g - 5) / (np.percentile(g, 99.7) - 5), 0, 1) ** .85
sm = {k: ndi.gaussian_filter(ndi.zoom(crop(v).astype(float), Z, order=1), Z * .45) for k, v in M.items()}
img = np.repeat(g[..., None], 3, 2)
for k in ("ob", "ctx", "cc"):
    a = np.clip((sm[k] - .35) / .3, 0, 1)[..., None] * COL[k][1]; img = img * (1 - a) + np.array(to_rgb(COL[k][0])) * a
H, W = g.shape; fig = plt.figure(figsize=(W / 200, H / 200), dpi=200); ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img, interpolation="bilinear")
ax.contour(sm["ctx"], [.5], colors="#D9CCF0", linewidths=1.6)
ax.contour(sm["cc"], [.5], colors="#FFFFFF", linewidths=1.0)
if sm["ob"].max() > .5: ax.contour(sm["ob"], [.5], colors="#C9D0DB", linewidths=1.2, linestyles=[(0, (3, 2))])
ax.axis("off"); fig.savefig(out, dpi=200, facecolor="black"); print(out, W, H, PLANE, K)
