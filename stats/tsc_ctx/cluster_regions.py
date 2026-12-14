"""Do the cell clusters of FF and FW brains sit in different areas?

    python -m stats.tsc_ctx.cluster_regions --config stats/configs/density_map_1214.yaml
    python -m stats.tsc_ctx.cluster_regions --config ... --reuse-values

Run density_map.py for every sample first. A cluster is a connected piece of cortical plate
where the local density (its maps, taken in the real image) is above a cut; areas are named
afterwards by the atlas labels warped onto that image. Cuts, all set within each brain:
  top5                the densest 5% of its plate (main: every brain gets the same extent,
                      so only the PLACE of the clusters can differ)
  x1.75 / x2 / x2.5   that many times its own plate mean (check)
Each brain becomes one profile over areas; n = brains.
  cell_share   % of the brain's cluster cells that lie in the area; adds up to 100 (tested)
  enrichment   % of cluster volume in the area / % of plate volume in the area
  n_clusters   clusters whose largest part is the area
  all_share    % of all the brain's cells in the area, clustered or not (reference)

Fixed before looking at the 2026-12-14 results:
  overall  one exact permutation test per class and cut on sqrt(cell_share) over all areas.
  areas    Welch test on sqrt(cell_share), BH over the areas holding clusters in at least
           MIN_BRAINS of the brains (either group).
  A cut that leaves any brain without clusters is not tested.
  main     sigma = sigma_um[0], top5. Other sigmas and cuts only show whether it holds.

Writes <output_dir>/cluster_regions/: values.csv, overall.csv, areas.csv, figures/.
"""
import argparse
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from stats import plot_style as ps
from stats.tsc_ctx import common as C
from stats.tsc_ctx import density_map as D
from stats.tsc_ctx import models
from stats.tsc_ctx.density_groups import pattern_test

plt = D.plt
MIN_BRAINS = 3
CUTS = ("top5", "x1.75", "x2", "x2.5")


def cut_value(d, n_cells, mm3, cut, top):
    return np.quantile(d, 1 - top) if cut.startswith("top") else float(cut[1:]) * n_cells / mm3


def profile(s, counts, density, cut, top, min_mm3):
    """One row per area: where this brain's clusters are."""
    plate, names = s.plate, s.areas.names
    level = cut_value(density[plate], counts[plate].sum(), plate.sum() * s.voxel_mm3, cut, top)
    lab, n = ndimage.label(plate & (density >= level))
    size = np.bincount(lab.ravel(), minlength=n + 1) * s.voxel_mm3
    keep = size >= min_mm3
    keep[0] = False
    hot = keep[lab]
    k = len(names)
    in_hot = np.bincount(s.area[hot], minlength=k)
    in_plate = np.bincount(s.area[plate], minlength=k)
    cells_hot = np.bincount(s.area[hot], weights=counts[hot], minlength=k)
    cells_all = np.bincount(s.area[plate], weights=counts[plate], minlength=k)
    main = np.zeros(k, int)
    if keep.any():
        overlap = np.zeros((n + 1, k))
        np.add.at(overlap, (lab[hot], s.area[hot]), 1)
        main = np.bincount(overlap[keep].argmax(1), minlength=k)
    t = pd.DataFrame(dict(area=names, cluster_cells=cells_hot, n_clusters=main, cluster_mm3=in_hot * s.voxel_mm3,
                          plate_mm3=in_plate * s.voxel_mm3, all_cells=cells_all))
    t = t[t.plate_mm3 > 0]
    t["cell_share"] = 100 * t.cluster_cells / max(cells_hot.sum(), 1)
    t["all_share"] = 100 * t.all_cells / cells_all.sum()
    t["enrichment"] = (t.cluster_mm3 / max(t.cluster_mm3.sum(), 1e-12)) / (t.plate_mm3 / t.plate_mm3.sum())
    return t.assign(cut=cut, cut_density=level, total_clusters=int(keep.sum()))


def measure(cfg, name):
    s = D.Sample(cfg, name)
    out = []
    for cls in cfg["classes"]:
        counts = s.counts(cls)
        for sg in cfg["sigma_um"]:
            path = os.path.join(cfg["output_dir"], name, "maps", f"{name}_{cls}_s{sg}_density.nii.gz")
            density = np.asarray(nib.load(path).dataobj, dtype=np.float32)
            if density.shape != s.shape:
                raise ValueError(f"{path}: not on the grid of {name}")
            for cut in CUTS:
                t = profile(s, counts, density, cut, cfg["hotspot_top"], cfg["hotspot_min_mm3"])
                out.append(t.assign(sample=name, group=cfg["samples"][name]["group"], cls=cls, sigma=sg))
    return pd.concat(out, ignore_index=True)


def run_tests(cfg, v):
    """-> (overall, areas). An area missing from a brain holds none of its clusters."""
    samples = list(cfg["samples"])
    g = np.array([cfg["samples"][x]["group"] == cfg["groups"]["case"] for x in samples]).astype(int)
    overall, areas = [], []
    for (cls, sigma, cut), d in v.groupby(["cls", "sigma", "cut"], sort=False):
        wide = lambda c: d.pivot(index="sample", columns="area", values=c).reindex(samples).fillna(0)
        share, enrich, allc, num = (wide(c) for c in ("cell_share", "enrichment", "all_share", "n_clusters"))
        empty = int((share.sum(axis=1) == 0).sum())
        if empty:                                  # no cluster = no place to compare
            overall.append(dict(cls=cls, sigma=sigma, cut=cut, brains_without_clusters=empty))
            continue
        stat, p = pattern_test(np.sqrt(share.to_numpy()), g)
        _, p_all = pattern_test(np.sqrt(allc.to_numpy()), g)
        overall.append(dict(cls=cls, sigma=sigma, cut=cut, brains_without_clusters=0, statistic_vs_null_median=stat, p_perm=p, p_perm_all_cells=p_all))
        rows = []
        for a in share.columns:
            x = share[a].to_numpy()
            if (x > 0).sum() < MIN_BRAINS:
                continue
            y = np.sqrt(x)
            loo = models.leave_one_out(y, g)
            rows.append(dict(cls=cls, sigma=sigma, cut=cut, area=a, share_FW=x[g == 0].mean(), share_FF=x[g == 1].mean(),
                             brains_FW=int((x[g == 0] > 0).sum()), brains_FF=int((x[g == 1] > 0).sum()),
                             enrichment_FW=enrich[a][g == 0].mean(), enrichment_FF=enrich[a][g == 1].mean(),
                             clusters_FW=num[a][g == 0].mean(), clusters_FF=num[a][g == 1].mean(),
                             all_share_FW=allc[a][g == 0].mean(), all_share_FF=allc[a][g == 1].mean(),
                             p=models.fit(y, g)["p"], p_perm=models.permutation_p(y, g), loo_p_max=loo["loo_p_max"],
                             loo_worst_sample=samples[loo["loo_worst"]]))
        t = pd.DataFrame(rows)
        t["p_adj"], t["m_family"] = models.benjamini_hochberg(t.p), len(t)
        areas.append(t)
    return pd.DataFrame(overall), pd.concat(areas, ignore_index=True)


def figure(cfg, v, areas, overall, cls, sigma, cut, path):
    """Left: one dot per brain. Right: heatmap of the same numbers."""
    t = areas[(areas.cls == cls) & (areas.sigma == sigma) & (areas.cut == cut)]
    t = t.assign(m=t.share_FW + t.share_FF).sort_values("m")
    d = v[(v.cls == cls) & (v.sigma == sigma) & (v.cut == cut)]
    w = d.pivot(index="area", columns="sample", values="cell_share").reindex(columns=list(cfg["samples"])).fillna(0)
    colors = {cfg["groups"]["control"]: "#2A78D6", cfg["groups"]["case"]: "#D9531E"}
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(11, 0.42 * len(t) + 1.8), sharey=True, layout="constrained")
    for y, a in enumerate(t.area):
        for k, (grp, c) in enumerate(colors.items()):
            x = w.loc[a, [n for n in w.columns if cfg["samples"][n]["group"] == grp]].to_numpy()
            yy = y + (0.17 if k == 0 else -0.17)
            ax.plot(x, np.full(len(x), yy), "o", ms=5, mfc=c, mec="white", mew=0.6, label=grp if y == 0 else None)
            ax.plot([x.mean()] * 2, [yy - 0.15, yy + 0.15], color=c, lw=2.5)
    ax.set_yticks(range(len(t)), [f"{a} *" if p < cfg.get("alpha", 0.05) else a for a, p in zip(t.area, t.p_adj)])
    ax.set_xlabel("% of the brain's cluster cells"); ax.legend(loc="lower right"); ax.grid(axis="x")
    m = w.loc[t.area].to_numpy()
    hx.imshow(m, cmap=ps.sequential_cmap(), vmin=0, vmax=40, aspect="auto", origin="lower")
    for (i, j), x in np.ndenumerate(m):
        if x >= 0.5:
            hx.text(j, i, f"{x:.0f}", ha="center", va="center", fontsize=8, color="white" if x > 20 else ps.INK)
    hx.axvline(sum(c["group"] == cfg["groups"]["control"] for c in cfg["samples"].values()) - 0.5, color="white", lw=4)
    hx.set_xticks(range(w.shape[1]), [n.replace("TSC_", "") for n in w.columns]); hx.tick_params(length=0)
    o = overall[(overall.cls == cls) & (overall.sigma == sigma) & (overall.cut == cut)].iloc[0]
    fig.suptitle(f"{D.TITLES[cls]}: where the clusters are ({cut}, sigma {sigma} um). Overall permutation p = {o.p_perm:.3f}", fontsize=11)
    ps.savefig(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--reuse-values", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    ps.apply_rcparams()
    out = os.path.join(cfg["output_dir"], "cluster_regions")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    path = os.path.join(out, "values.csv")
    if not args.reuse_values:
        pd.concat([measure(cfg, n) for n in cfg["samples"]], ignore_index=True).to_csv(path, index=False)
    v = pd.read_csv(path)
    overall, areas = run_tests(cfg, v)
    overall.to_csv(os.path.join(out, "overall.csv"), index=False)
    areas.to_csv(os.path.join(out, "areas.csv"), index=False)
    for cls in cfg["classes"]:
        for cut in ("top5", "x2"):
            sg = cfg["sigma_um"][0]
            figure(cfg, v, areas, overall, cls, sg, cut, os.path.join(out, "figures", f"cluster_areas_{cls}_{cut}_s{sg}.png"))


if __name__ == "__main__":
    main()
