"""Do the same places come up in every brain, and do FF and FW differ?

    python -m stats.tsc_ctx.density_groups --config stats/configs/density_map.yaml
    python -m stats.tsc_ctx.density_groups --config ... --reuse-values    # tests and figures only

Follows density_map.py. The local density is measured in each brain's own image; what is
compared between brains is a few numbers per area (or Isocortex layer), named by the atlas
labels warped onto that image. Nothing is sampled in atlas space. n = brains.

Per brain, cell class and area:
  p90           90th percentile of the local density: how dense the dense parts are
  p90_relative  p90 / mean density of that brain's cortical plate: whether the dense parts
                sit somewhere else, whatever the brain's overall density
  hotspot_share share of the area inside that brain's densest 5% (descriptive: many zeros)
p90 and p90_relative are tested on log2 (Welch, 5 vs 5), BH within metric x class x level.
pattern: one exact permutation test per class over all areas together. Statistic = summed
squared difference between the group mean profiles of log2 p90_relative.

`sigma` = scaled: sigma_um[0] x (plate volume / mean plate volume)^(1/3), so the unit volume
covers the same fraction of a large and a small brain. A result that needs one particular
sigma is not a result.

Writes <output_dir>/groups/: values.csv, tests.csv, pattern.csv, recurrence.csv, figures/.
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from stats import plot_style as ps
from stats.tsc_ctx import common as C
from stats.tsc_ctx import density_map as D
from stats.tsc_ctx import models

plt = D.plt
MIN_MM3 = 0.1            # an area smaller than this in any brain holds only a couple of unit volumes
METRICS = [("p90", "Local density, 90th percentile"), ("p90_relative", "Same, relative to the plate mean")]


def sample_values(s, sigma_um, sigma_name, top):
    """One row per class x area / layer / whole plate."""
    layer = s.areas.layer[s.leaf_index[s.plate]]
    area = np.array(s.areas.names, dtype=object)[s.area[s.plate]]
    units = [("plate", "plate", np.ones(len(area), bool))]
    units += [("area", a, area == a) for a in sorted(set(area))]
    units += [("layer", k, layer == k) for k in sorted(set(layer) - {""})]
    rows = []
    for cls in s.cfg["classes"]:
        counts = s.counts(cls)
        d, n = D.local_density(s, counts, sigma_um)[s.plate], counts[s.plate]
        cut = np.quantile(d, 1 - top)
        plate_mean = n.sum() / (len(n) * s.voxel_mm3)
        for level, unit, m in units:
            p90 = np.quantile(d[m], 0.9)
            rows.append(dict(sample=s.name, group=s.cfg["samples"][s.name]["group"], cls=cls, sigma=sigma_name,
                             sigma_um=sigma_um, level=level, unit=unit, volume_mm3=m.sum() * s.voxel_mm3,
                             n_cells=int(n[m].sum()), mean=n[m].sum() / (m.sum() * s.voxel_mm3), p90=p90,
                             p90_relative=p90 / plate_mean, hotspot_share=(d[m] >= cut).mean(),
                             cells_in_hotspot=n[m & (d >= cut)].sum() / max(n[m].sum(), 1)))
    return rows


def measure(cfg):
    volume = {}
    for name in cfg["samples"]:      # plate volume from the per-sample run, for the scaled sigma
        a = pd.read_csv(os.path.join(cfg.get("volume_from", cfg["output_dir"]), name, "areas.csv"))
        a = a[(a.cls == a.cls.iloc[0]) & (a.sigma_um == a.sigma_um.iloc[0])]
        volume[name] = a.volume_mm3.sum()
    mean = np.mean(list(volume.values()))
    rows = []
    for name in cfg["samples"]:
        s = D.Sample(cfg, name)
        sigmas = [(str(sg), sg) for sg in cfg["sigma_um"]]
        sigmas.append(("scaled", cfg["sigma_um"][0] * (volume[name] / mean) ** (1 / 3)))
        for label, sg in sigmas:
            rows += sample_values(s, sg, label, cfg["hotspot_top"])
    return pd.DataFrame(rows)


def usable(v):
    """Areas large enough, and with cells, in every brain; decided without looking at the groups."""
    n = v["sample"].nunique()
    g = v[(v.volume_mm3 >= MIN_MM3) & (v.n_cells > 0)].groupby(["level", "unit", "cls", "sigma"])["sample"].nunique()
    bad = set(g.reset_index().query("sample < @n")[["level", "unit"]].itertuples(index=False, name=None))
    good = set(g.reset_index()[["level", "unit"]].itertuples(index=False, name=None)) - bad
    key = list(zip(v.level, v.unit))
    return v[[k in good for k in key]]


def run_tests(cfg, v):
    rows = []
    for (sigma, cls, level, unit), d in v.groupby(["sigma", "cls", "level", "unit"], sort=False):
        g = (d.group == cfg["groups"]["case"]).to_numpy().astype(int)
        for metric in ("p90", "p90_relative", "mean") + (("cells_in_hotspot",) if level == "plate" else ()):
            raw = d[metric].to_numpy(float)
            y = np.log2(raw)
            f, loo = models.fit(y, g), models.leave_one_out(y, g)
            rows.append(dict(sigma=sigma, cls=cls, level=level, unit=unit, metric=metric,
                             role="reference" if metric == "mean" else "tested",
                             mean_control=raw[g == 0].mean(), mean_case=raw[g == 1].mean(),
                             ratio=2 ** f["effect"], ratio_lo=2 ** f["ci_lo"], ratio_hi=2 ** f["ci_hi"],
                             hedges_g=f["hedges_g"], p=f["p"], p_perm=models.permutation_p(y, g),
                             loo_p_max=loo["loo_p_max"], loo_worst_sample=d["sample"].iloc[loo["loo_worst"]],
                             min_cells=int(d.n_cells.min())))
    res = pd.DataFrame(rows)
    for idx in res.groupby(["sigma", "cls", "level", "metric"]).groups.values():
        res.loc[idx, "p_adj"] = models.benjamini_hochberg(res.loc[idx, "p"])
        res.loc[idx, "m_family"] = len(idx)
    return res


def pattern_test(y, g):
    """y: brains x areas. Exact p over every split with the same group sizes."""
    k, n = int(g.sum()), len(g)

    def stat(case):
        m = np.zeros(n, bool)
        m[list(case)] = True
        return ((y[m].mean(0) - y[~m].mean(0)) ** 2).sum()

    null = np.array([stat(c) for c in combinations(range(n), k)])
    obs = stat(np.flatnonzero(g))
    return obs / np.median(null), float((null >= obs - 1e-12).mean())


def patterns(cfg, v):
    rows = []
    for (sigma, cls, level), d in v[v.level != "plate"].groupby(["sigma", "cls", "level"], sort=False):
        y = np.log2(d.pivot(index="sample", columns="unit", values="p90_relative"))
        case = np.array([cfg["samples"][s]["group"] == cfg["groups"]["case"] for s in y.index])
        ratio, p = pattern_test(y.to_numpy(), case)
        r = np.corrcoef(y.rank(axis=1))
        same = case[:, None] == case[None, :]
        upper = np.triu(np.ones(r.shape, bool), 1)
        rows.append(dict(sigma=sigma, cls=cls, level=level, n_units=y.shape[1], statistic_vs_null_median=ratio, p_perm=p,
                         rank_r_within_group=r[upper & same].mean(), rank_r_between_groups=r[upper & ~same].mean(),
                         rank_r_min=r[upper].min()))
    return pd.DataFrame(rows)


def recurrence(cfg, v):
    """Areas that are hotspots again and again: share above the plate-wide 5% = over-represented."""
    d = v[v.level != "plate"]
    d = d.assign(over=d.hotspot_share > cfg["hotspot_top"], enrichment=d.hotspot_share / cfg["hotspot_top"])
    g = d.groupby(["sigma", "cls", "level", "unit"], sort=False)
    out = g.agg(n_brains_over=("over", "sum"), enrichment_mean=("enrichment", "mean"),
                enrichment_min=("enrichment", "min"), enrichment_max=("enrichment", "max"))
    for group in cfg["groups"].values():
        out[f"n_over_{group}"] = d[d.group == group].groupby(["sigma", "cls", "level", "unit"])["over"].sum()
    return out.reset_index().sort_values(["sigma", "cls", "level", "enrichment_mean"],
                                         ascending=[True, True, True, False])


# ---- figures ---------------------------------------------------------------

def heatmap(cfg, v, rec, sigma, cls, path):
    """Share of each area that is hotspot, one column per brain."""
    rec = rec[(rec.sigma == sigma) & (rec.cls == cls)]
    samples = list(cfg["samples"])
    parts = [(lv, rec[rec.level == lv]["unit"].tolist()) for lv in ("area", "layer")]
    rows = sum(len(u) for _, u in parts)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 0.29 * rows + 2.2), layout="constrained",
                             height_ratios=[len(u) for _, u in parts])
    split = sum(v_["group"] == cfg["groups"]["control"] for v_ in cfg["samples"].values())
    for ax, (level, units) in zip(axes, parts):
        d = v[(v.sigma == sigma) & (v.cls == cls) & (v.level == level)]
        m = d.pivot(index="unit", columns="sample", values="hotspot_share").loc[units, samples] * 100
        im = ax.imshow(m, cmap=ps.sequential_cmap(), vmin=0, vmax=25, aspect="auto")
        for (i, j), x in np.ndenumerate(m.to_numpy()):
            if x >= 0.5:
                ax.text(j, i, f"{x:.0f}", ha="center", va="center", fontsize=7.5, color="white" if x > 12 else ps.INK)
        over = rec[rec.level == level].set_index("unit").loc[units, "n_brains_over"]
        for i, n in enumerate(over):
            ax.text(len(samples) - 0.3, i, f"{n}/{len(samples)}", va="center", fontsize=8, color=ps.INK_SOFT)
        ax.axvline(split - 0.5, color="white", lw=4)
        ax.set_yticks(range(len(units)), units)
        ax.set_xticks(range(len(samples)), [s.replace("TSC_", "") for s in samples])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Cortical areas" if level == "area" else "Isocortex layers", loc="left", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.5, extend="max", label="% of the area inside that brain's densest 5%")
    fig.suptitle(f"{D.TITLES[cls]}, sigma {sigma} um\nright: brains where the area is over-represented (> 5%)", fontsize=11)
    ps.savefig(fig, path)


def forest(cfg, res, sigma, cls, path):
    d = res[(res.sigma == sigma) & (res.cls == cls)]
    parts = [(lv, d[(d.level == lv) & (d.metric == "p90_relative")].sort_values("ratio")["unit"].tolist())
             for lv in ("area", "layer")]
    c = ps.GROUP_COLORS["a"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 0.27 * sum(len(u) for _, u in parts) + 2.4), sharex=True, sharey="row",
                             layout="constrained", height_ratios=[len(u) for _, u in parts])
    for row, (level, units) in zip(axes, parts):
        for ax, (metric, title) in zip(row, METRICS):
            t = d[(d.level == level) & (d.metric == metric)].set_index("unit")
            ax.axvline(1, color=ps.INK_SOFT, lw=0.8)
            for y, u in enumerate(units):
                r = t.loc[u]
                ax.plot([r.ratio_lo, r.ratio_hi], [y, y], color=c, lw=1.6)
                ax.plot(r.ratio, y, "o", ms=6.5, mec=c, mew=1.4, mfc=c if r.p_adj < cfg.get("alpha", 0.05) else "white")
            ax.set_yticks(range(len(units)), units)
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
            ax.grid(axis="x")
            ax.set_title(title if level == "area" else "Isocortex layers", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel(f"Fold change, {cfg['groups']['case']} / {cfg['groups']['control']}")
    fig.suptitle(f"{D.TITLES[cls]}, sigma {sigma} um, 5 vs 5 brains", fontsize=11)
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ms=6.5, mfc=c, label="p_adj < 0.05 (BH)"),
                        Line2D([], [], color=c, marker="o", ms=6.5, mfc="white", label="not significant"),
                        Line2D([], [], color=c, lw=1.6, label="95% CI, not corrected")],
               loc="outside lower center", ncol=3)
    ps.savefig(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--reuse-values", action="store_true", help="read values.csv instead of measuring again")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    ps.apply_rcparams()
    out = os.path.join(cfg["output_dir"], "groups")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "values.csv")
    if not args.reuse_values:
        measure(cfg).to_csv(path, index=False)
    v = usable(pd.read_csv(path, dtype=dict(sigma=str)))
    res, pat, rec = run_tests(cfg, v), patterns(cfg, v), recurrence(cfg, v)
    for name, t in (("tests", res), ("pattern", pat), ("recurrence", rec)):
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    for sigma in v.sigma.unique():
        for cls in cfg["classes"]:
            heatmap(cfg, v, rec, sigma, cls, os.path.join(out, "figures", f"hotspot_share_{cls}_s{sigma}.png"))
            forest(cfg, res, sigma, cls, os.path.join(out, "figures", f"FF_vs_FW_{cls}_s{sigma}.png"))


if __name__ == "__main__":
    main()
