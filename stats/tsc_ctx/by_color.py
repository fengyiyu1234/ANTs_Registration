"""Every class split by MADM colour (GFP only, RFP only, GFP + RFP), all regions, one report.

    python -m stats.tsc_ctx.by_color --run <finished run_stats output_dir> --out <new dir>

run_stats.py already tests these rows; nothing is recomputed here. This lays them out:
report.md, tests.csv, an overview per analysis, and one figure per region and metric.
p_adj is the one of run_stats: BH over classes x colours, for the primary region and for
the sub regions together, separately for count, fraction and density.
"""
import argparse
import os

import numpy as np
import pandas as pd

from stats import plot_style as ps
from stats.tsc_ctx import common as C
from stats.tsc_ctx import figures, models

plt = figures.plt
METRICS = [("count", "Number of cells", "cells"), ("fraction", "% of MADM cells", "% of MADM cells"),
           ("density", "Cells per mm3", "cells / mm3")]
ANALYSES = [("4ch", C.TYPES_4CH, "4-channel, 5 vs 5"), ("3ch", C.TYPES_3CH, "3-channel, 8 vs 8, batch-adjusted")]


def overview(cfg, res, analysis, types, what, regions, path):
    from matplotlib.colors import TwoSlopeNorm
    rows = [(t, c) for t in types for c in C.COLORS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.34 * len(rows) + 1.7), sharey=True, layout="constrained")
    for ax, (metric, title, _) in zip(axes, METRICS):
        d = res[(res.analysis == analysis) & (res.metric == metric)].set_index(["region", "cls"])
        grid = [[d.loc[(r, f"{t}|{c}"), "effect"] for r in regions] for t, c in rows]
        im = ax.imshow(grid, cmap=ps.diverging_cmap(), norm=TwoSlopeNorm(0, -1.5, 1.5), aspect="auto")
        for i, (t, c) in enumerate(rows):
            for j, r in enumerate(regions):
                x = d.loc[(r, f"{t}|{c}")]
                mark = "**" if x.p_adj < cfg["alpha"] else "*" if x.p < cfg["alpha"] else ""
                ax.text(j, i, f"{x.ratio:.2f}{mark}", ha="center", va="center", fontsize=8,
                        color="white" if abs(x.effect) > 1.0 else ps.INK, fontweight="bold" if mark == "**" else "normal")
        for k in range(1, len(types)):
            ax.axhline(3 * k - 0.5, color="white", lw=4)
        ax.axvline(0.5, color="white", lw=4)
        ax.set_xticks(range(len(regions)), regions)
        ax.set_title(title)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [f"{C.TYPE_LABELS[t]}, {figures.COLOR_LABEL[c]}" for t, c in rows])
    fig.colorbar(im, ax=axes, shrink=0.6, label="log2 ratio", extend="both")
    case, ctl = cfg["groups"]["case"], cfg["groups"]["control"]
    fig.suptitle(f"{case} / {ctl} by MADM colour, {what}. Numbers: {case} / {ctl}.  "
                 "* p < 0.05 uncorrected   ** p_adj < 0.05", x=0.01, ha="left", fontsize=11)
    ps.savefig(fig, path)
    plt.close(fig)


def write_report(cfg, res, regions, path):
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    out = [f"# TSC {case} vs {ctl}, cells split by MADM colour", "",
           "GFP only, RFP only and GFP + RFP (both) cells are separate classes. % = share of ALL MADM cells in the region. "
           "The colours carry the same Tsc alleles. Bold = p_adj < 0.05.", "",
           "p_adj: Benjamini-Hochberg, per metric, over classes x colours in the cortical plate (4ch m = 15, 3ch m = 9) "
           "and over classes x colours x 3 sub regions (4ch m = 45, 3ch m = 27).", "", "## Overview", "",
           "| analysis | regions | metric | m | p < 0.05 | p_adj < 0.05 |", "|---|---|---|---|---|---|"]
    for (a, tier, m), d in res.groupby(["analysis", "tier", "metric"], sort=False):
        out.append(f"| {a} | {'cortical plate' if tier == 'primary' else 'sub regions'} | {m} | {len(d)} | "
                   f"{(d.p < 0.05).sum()} | {(d.p_adj < 0.05).sum()} |")
    for a, types, what in ANALYSES:
        for metric, title, _ in METRICS:
            out += ["", f"## {what}: {title}", "",
                    f"| region | class | colour | {ctl} | {case} | {'proportion ratio' if metric == 'fraction' else 'fold change (95% CI)'} "
                    "| p | p_adj | fewest cells |", "|---|---|---|---|---|---|---|---|---|"]
            d = res[(res.analysis == a) & (res.metric == metric)].set_index(["region", "cls"])
            s = 100 if metric == "fraction" else 1
            for region in regions:
                for t in types:
                    for c in C.COLORS:
                        r = d.loc[(region, f"{t}|{c}")]
                        b = "**" if r.p_adj < cfg["alpha"] else ""
                        out.append(f"| {region} | {C.TYPE_LABELS[t]} | {figures.COLOR_LABEL[c]} | {r.mean_control * s:.4g} +/- "
                                   f"{r.sd_control * s:.3g} | {r.mean_case * s:.4g} +/- {r.sd_case * s:.3g} | {models.ratio_text(r)} "
                                   f"| {r.p:.3g} | {b}{r.p_adj:.3g}{b} | {r.min_cells:.0f} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, out = C.to_local(args.run), C.to_local(args.out)
    cfg = C.load_config(os.path.join(run, "config_used.yaml"))
    res = pd.read_csv(os.path.join(run, "tests.csv"))
    res = res[(res.variant == "main") & (res.scheme == "split")].reset_index(drop=True)
    frac = res["metric"] == "fraction"          # runs before 2026-12-14 stored another ratio here
    res.loc[frac, "ratio"] = res["mean_case"] / res["mean_control"]
    res.loc[frac, ["ratio_lo", "ratio_hi"]] = np.nan
    res["effect"] = np.log2(res["ratio"])
    values = pd.read_csv(os.path.join(run, "per_sample_values.csv"))
    values = values[(values.variant == "main") & (values.scheme == "split")]
    primary, sub = C.region_names(cfg)
    regions = [primary] + sub

    os.makedirs(out, exist_ok=True)
    res.drop(columns="effect").dropna(axis=1, how="all").to_csv(os.path.join(out, "tests.csv"), index=False)
    write_report(cfg, res, regions, os.path.join(out, "report.md"))
    case, ctl = cfg["groups"]["case"], cfg["groups"]["control"]
    for a, types, what in ANALYSES:
        overview(cfg, res, a, types, what, regions, os.path.join(out, "figures", f"{a}_overview.png"))
        for region in regions:
            for metric, _, ylabel in METRICS:
                figures.grid(cfg, values, res, [(c, figures.COLOR_LABEL[c]) for c in C.COLORS],
                             [(t, figures.SHORT[t]) for t in types], f"{case} vs {ctl}, {what}, {region}, by MADM colour", ylabel,
                             os.path.join(out, "figures", f"{a}_{metric}_{region}.png"), metric == "fraction",
                             lambda col, t: dict(analysis=a, metric=metric, region=region, cls=f"{t}|{col}"))
                plt.close("all")
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
