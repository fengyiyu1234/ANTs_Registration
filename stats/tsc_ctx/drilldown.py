"""One level below a region of the main analysis, e.g. the 17 areas of Isocortex.

    python -m stats.tsc_ctx.drilldown --config stats/configs/tsc_isocortex.yaml

Top-down: a class is tested in the child areas only if its cell COUNT was significant
(p_adj < alpha) in the parent region of the finished main analysis. Benjamini-Hochberg
then runs over the child areas, per class. Fraction and density of the same classes are
listed for reference, each adjusted over the areas in the same way.

4-channel samples, MADM colours merged, Welch t-test, as in run_stats.py. The cells of
every sample are checked against the main analysis' cache, so both use the same data.
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

from stats import plot_style as ps
from stats.tsc_ctx import common as C
from stats.tsc_ctx import extract, figures, models, tables

plt, Line2D = figures.plt, figures.Line2D
METRICS = [("count", "Number of cells", "fold change"), ("density", "Cells per mm3", "fold change"),
           ("fraction", "% of MADM cells", "proportion ratio")]


def gated_classes(cfg, parent):
    t = pd.read_csv(os.path.join(cfg["parent_output"], "tests.csv"))
    t = t[(t.analysis == "4ch") & (t.variant == "main") & (t.scheme == "pooled") & (t.region == parent)]
    passed = t[(t.metric == "count") & (t.p_adj < cfg["alpha"])]["cls"].tolist()
    return passed, t


def sample_values(cfg, sample, regions, parent):
    """-> count / density / fraction rows of one sample, all classes and areas."""
    reg_cfg = C.registration_config(cfg, sample)
    centroids = C.to_local(reg_cfg["cells"]["cell_centroids_dir"])
    cells = extract.load_madm_cells(cfg, sample, regions, centroids)
    cells = cells[cells["code"] > 0]
    cells = cells.assign(region=np.array([""] + regions.names, dtype=object)[cells["code"]],
                         cls=[C.type_4ch(a, b, c) for a, b, c in zip(cells.soma, cells.sox9, cells.olig2)])
    vols = extract.region_volume_table(extract.LabelGrid(cfg, sample, regions, reg_cfg), regions)

    # Same cells and volume as the main analysis?
    cache = os.path.join(cfg["parent_output"], "cache", sample)
    old = pd.read_csv(cache + "_cells.csv")
    old = old[old.region == parent]
    old["cls"] = [C.type_4ch(a, b, c) for a, b, c in zip(old.soma, old.sox9, old.olig2)]
    if not cells.groupby("cls").size().equals(old.groupby("cls")["n"].sum().rename(None)):
        raise ValueError(f"{sample}: {parent} cell counts differ from {cache}_cells.csv")
    old_vol = pd.read_csv(cache + "_volumes.csv").set_index("region").loc[parent, "covered_mm3"]
    if not np.isclose(vols["covered_mm3"].sum(), old_vol):
        raise ValueError(f"{sample}: {parent} volume differs from the main analysis")

    unassigned = int((cells.region == f"{parent}_other").sum())
    extract.log(f"{sample}: {len(cells)} cells in {parent}, {unassigned} in none of its areas; matches the main analysis")
    rows = []
    for v in vols[vols.region.isin(regions.sub)].itertuples():
        d = cells[cells.region == v.region]
        for cls in C.TYPES_4CH:
            n = int((d.cls == cls).sum())
            base = dict(sample=sample, region=v.region, cls=cls, n=n, coverage=v.covered_mm3 / v.volume_mm3)
            rows += [dict(base, metric="count", value=n, denom=np.nan),
                     dict(base, metric="density", value=n / v.covered_mm3, denom=v.covered_mm3),
                     dict(base, metric="fraction", value=n / len(d), denom=len(d))]
    return rows


def run_tests(cfg, values):
    rows = []
    for (metric, cls, region), d in values.groupby(["metric", "cls", "region"], sort=False):
        g = (d["group"] == cfg["groups"]["case"]).to_numpy().astype(int)
        y, raw = d["y"].to_numpy(), d["value"].to_numpy()
        f = models.fit(y, g)
        loo = models.leave_one_out(y, g)
        ratio, lo, hi = models.fold_change(metric, f, raw[g == 0].mean(), raw[g == 1].mean())
        rows.append(dict(role="tested" if metric == "count" else "reference", metric=metric, cls=cls, region=region,
                         mean_control=raw[g == 0].mean(), sd_control=raw[g == 0].std(ddof=1),
                         mean_case=raw[g == 1].mean(), sd_case=raw[g == 1].std(ddof=1),
                         ratio=ratio, ratio_lo=lo, ratio_hi=hi,
                         hedges_g=f["hedges_g"], df=f["df"], p=f["p"], p_perm=models.permutation_p(y, g),
                         loo_p_max=loo["loo_p_max"], loo_worst_sample=d["sample"].iloc[loo["loo_worst"]],
                         min_cells=int(d["n"].min()), min_coverage=d["coverage"].min()))
    res = pd.DataFrame(rows)
    for _, i in res.groupby(["metric", "cls"]).groups.items():
        res.loc[i, "p_adj"] = models.benjamini_hochberg(res.loc[i, "p"])
        res.loc[i, "m_family"] = len(i)
    res["significant"] = res["p_adj"] < cfg["alpha"]
    return res


def forest(cfg, res, cls, parent, path):
    """Effect per area, areas in the same order in the three panels (by count effect)."""
    d = res[res.cls == cls]
    order = d[d.metric == "count"].sort_values("ratio")["region"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.3 * len(order) + 1.7), sharey=True, sharex=True)
    for ax, (metric, title, ratio) in zip(axes, METRICS):
        ax.axvline(1, color=ps.INK_SOFT, lw=0.8)
        t = d[d.metric == metric].set_index("region")
        for y, region in enumerate(order):
            r = t.loc[region]
            ax.plot([r.ratio_lo, r.ratio_hi], [y, y], color=ps.GROUP_COLORS["a"], lw=1.6)
            ax.plot(r.ratio, y, "o", ms=7, mec=ps.GROUP_COLORS["a"], mew=1.4,
                    mfc=ps.GROUP_COLORS["a"] if r.significant else "white")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_title(title)
        ax.set_xlabel(f"{ratio}, {cfg['groups']['case']} / {cfg['groups']['control']}")
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(order)), order)
    fig.suptitle(f"{C.TYPE_LABELS[cls]}, areas of {parent}, 5 vs 5", x=0.01, ha="left")
    fig.tight_layout()
    c = ps.GROUP_COLORS["a"]
    m = len(order)
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ms=7, mfc=c, label=f"p_adj < {cfg['alpha']} (BH, m = {m})"),
                        Line2D([], [], color=c, marker="o", ms=7, mfc="white", label="not significant"),
                        Line2D([], [], color=c, lw=1.6, label="95% CI, not corrected")],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    ps.savefig(fig, path)
    plt.close(fig)


def panels(cfg, values, res, cls, parent, metric, title, path):
    markers = figures._markers(cfg)
    areas = list(cfg["regions"]["sub"])
    ncol = 6
    fig, axes = plt.subplots(-(-len(areas) // ncol), ncol, figsize=(2.15 * ncol + 0.9, 2.3 * -(-len(areas) // ncol) + 0.6),
                             squeeze=False)
    for ax in axes.flat[len(areas):]:
        ax.axis("off")
    for ax, region in zip(axes.flat, areas):
        d = values[(values.cls == cls) & (values.region == region) & (values.metric == metric)]
        t = res[(res.cls == cls) & (res.region == region) & (res.metric == metric)]
        figures._panel(ax, cfg, d, next(t.itertuples()), markers, metric == "fraction")
        ax.set_title(region, fontsize=10)
    fig.suptitle(f"{C.TYPE_LABELS[cls]}, areas of {parent}: {title}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.985))
    figures._legend(fig, cfg, list(cfg["samples"]), markers)
    ps.savefig(fig, path)
    plt.close(fig)


def write_report(cfg, res, parent, parent_tests, path):
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    out = [f"# TSC {case} vs {ctl}: areas of {parent}", "",
           f"4-channel samples, 5 vs 5, MADM colours merged, Welch t-test. Exploratory: the rule below was set after "
           f"the {parent} result was known.", "",
           f"A class is tested here only if its count was significant in {parent} as a whole. "
           f"p_adj: Benjamini-Hochberg over the {len(cfg['regions']['sub'])} areas, per class and metric. "
           "Density and fraction are for reference. Bold = p_adj < " f"{cfg['alpha']}.", "",
           f"## {parent} as a whole (main analysis, m = 15)", "", "| metric | class | ratio | p | p_adj |", "|---|---|---|---|---|"]
    out += [f"| {r.metric} | {C.TYPE_LABELS[r.cls]} | {r.ratio:.2f} | {r.p:.3g} | {r.p_adj:.3g} |"
            for r in parent_tests[parent_tests.metric == "count"].itertuples()]
    for cls in res.cls.unique():
        for metric, title, ratio in METRICS:
            d = res[(res.cls == cls) & (res.metric == metric)]
            s = 100 if metric == "fraction" else 1
            out += ["", f"## {C.TYPE_LABELS[cls]}: {title}" + ("" if metric == "count" else " (reference)"), "",
                    f"| area | {ctl} | {case} | {ratio}{'' if metric == 'fraction' else ' (95% CI)'} | p | p_adj | permutation p | largest leave-one-out p | fewest cells |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for r in d.itertuples():
                b = "**" if r.significant else ""
                out.append(f"| {r.region} | {r.mean_control * s:.4g} +/- {r.sd_control * s:.3g} | {r.mean_case * s:.4g} +/- "
                           f"{r.sd_case * s:.3g} | {models.ratio_text(r)} | {r.p:.3g} | "
                           f"{b}{r.p_adj:.3g}{b} | {r.p_perm:.3g} | {r.loo_p_max:.3g} ({r.loo_worst_sample}) | {r.min_cells} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = C.load_config(ap.parse_args().config)
    cfg["parent_output"] = C.to_local(cfg["parent_output"])
    if any(v["batch"] != "new" for v in cfg["samples"].values()):
        raise SystemExit("4-channel (batch: new) samples only")
    regions = C.Regions(cfg)
    parent = regions.primary
    classes, parent_tests = gated_classes(cfg, parent)
    if not classes:
        raise SystemExit(f"no class is significant in {parent}: nothing to test below it")
    extract.log(f"tested below {parent}: {classes}")

    values = pd.DataFrame([r for s in cfg["samples"] for r in sample_values(cfg, s, regions, parent)])
    values["group"] = values["sample"].map(lambda s: cfg["samples"][s]["group"])
    values["batch"] = "new"
    values["y"] = tables.analysis_scale(values)
    res = run_tests(cfg, values[values.cls.isin(classes)])

    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    shutil.copy2(cfg["_path"], os.path.join(out, "config_used.yaml"))
    res.to_csv(os.path.join(out, "tests.csv"), index=False)
    values.drop(columns="y").to_csv(os.path.join(out, "per_sample_values.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out, "tests.xlsx"), engine="openpyxl") as xw:
        res.to_excel(xw, sheet_name="Tests", index=False)
        values.drop(columns="y").pivot_table(index=["metric", "cls", "region"], columns="sample", values="value",
                                            sort=False).reset_index().to_excel(xw, sheet_name="PerSample_all_classes", index=False)
    write_report(cfg, res, parent, parent_tests, os.path.join(out, "report.md"))
    for cls in classes:
        forest(cfg, res, cls, parent, os.path.join(out, "figures", f"{cls}_effects.png"))
        for metric, title, _ in METRICS:
            panels(cfg, values, res, cls, parent, metric, title, os.path.join(out, "figures", f"{cls}_{metric}.png"))
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
