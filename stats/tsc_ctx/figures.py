"""Figures. Palette, sample markers and savefig come from stats/plot_style.py."""
import os

import numpy as np

from stats import plot_style as ps
from stats.tsc_ctx import common as C

ps.apply_rcparams()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SHORT = {
    "astro": "Astro\nSox9+ Olig2-", "oligo": "Oligo\nSox9- Olig2+", "progenitor": "Progenitor\nSox9+ Olig2+",
    "glia_neg": "Glia\nSox9- Olig2-", "non_glia": "Non-glia\nSox9- Olig2-",
    "Sox9_pos": "Sox9+", "glia_Sox9neg": "Glia\nSox9-", "non_glia_Sox9neg": "Non-glia\nSox9-",
    "Sox9_only": "Sox9 only", "Olig2_only": "Olig2 only", "Sox9_Olig2": "Sox9 + Olig2",
    "coexp_of_Sox9": "Co-expressing,\n% of Sox9+", "coexp_of_Olig2": "Co-expressing,\n% of Olig2+",
}
COLOR_LABEL = {"GFP": "GFP only", "RFP": "RFP only", "GFP_RFP": "GFP + RFP"}


def _markers(cfg):
    out = {}
    for group in cfg["groups"].values():
        out.update(ps.sample_style([s for s, v in cfg["samples"].items() if v["group"] == group]))
    return out


def _group_key(cfg, group):
    return "a" if group == cfg["groups"]["control"] else "b"


def _panel(ax, cfg, d, test, markers, percent):
    """Bar = group mean, whisker = SD, one marker per sample (open = old batch)."""
    scale = 100 if percent else 1
    order = [cfg["groups"]["control"], cfg["groups"]["case"]]
    for x, group in enumerate(order):
        k = _group_key(cfg, group)
        g = d[d.group == group]
        v = g["value"].to_numpy() * scale
        ax.bar(x, v.mean(), width=0.56, color=ps.GROUP_FILL[k], edgecolor="none", zorder=1)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color=ps.INK_SOFT, lw=1.2, capsize=3, zorder=2)
        jitter = np.linspace(-0.2, 0.2, len(g)) if len(g) > 1 else [0]
        for dx, s, val, b in zip(jitter, g["sample"], v, g["batch"]):
            ax.plot(x + dx, val, markers[s], ms=5.5, mec=ps.GROUP_COLORS[k], mew=1.2, zorder=3,
                    mfc=ps.GROUP_COLORS[k] if b == "new" else "white")
    top = max(d["value"].max() * scale * 1.08, 1e-9)
    ax.set_ylim(0, top * 1.16)
    if test is not None:
        strong = bool(test.significant)
        ax.text(0.5, top * 1.06, f"p = {test.p:.2g}" + ("" if np.isnan(test.p_adj) else f", p_adj = {test.p_adj:.3g}"), ha="center", va="bottom",
                fontsize=8, color=ps.INK if strong else ps.INK_SOFT, fontweight="bold" if strong else "normal")
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1], order)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))


def _legend(fig, cfg, samples, markers):
    handles = []
    for s in samples:
        v = cfg["samples"][s]
        c = ps.GROUP_COLORS[_group_key(cfg, v["group"])]
        handles.append(Line2D([], [], ls="", marker=markers[s], ms=6, mec=c, mew=1.2,
                              mfc=c if v["batch"] == "new" else "white",
                              label=f"{s} ({v['group']}{', old' if v['batch'] == 'old' else ''})"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(samples), 8),
               fontsize=8, handletextpad=0.2, columnspacing=1.0)


def grid(cfg, values, res, rows, cols, title, ylabel, path, percent, select):
    """rows / cols: lists of (key, label). select(row_key, col_key) -> dict of filters."""
    markers = _markers(cfg)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.15 * len(cols) + 0.9, 2.2 * len(rows) + 0.6),
                             squeeze=False)
    used = []
    for i, (rk, rl) in enumerate(rows):
        for j, (ck, cl) in enumerate(cols):
            f = select(rk, ck)
            d, t = values, res
            for k, v in f.items():
                d, t = d[d[k] == v], t[t[k] == v]
            test = next(t.itertuples(), None)
            _panel(axes[i, j], cfg, d, test, markers, percent)
            used = list(dict.fromkeys(used + list(d["sample"])))
            if i == 0:
                axes[i, j].set_title(cl, fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(f"{rl}\n{ylabel}", fontsize=9)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.985))
    _legend(fig, cfg, used, markers)
    ps.savefig(fig, path)


def effects(cfg, res, analysis, path):
    """Odds ratio per region and class: the main result and both sensitivity versions."""
    d = res[(res.analysis == analysis) & (res.metric == "fraction") & (res.scheme != "split")]
    regions = list(dict.fromkeys(d["region"]))
    classes = list(dict.fromkeys(d["cls"]))
    variants = [("main", "main analysis", ps.INK, "o"),
                ("glia_strict", "marker counted on YOLO glia only", "#1baf7a", "s"),
                ("chance_corrected", "chance colocalization removed", "#eda100", "D"),
                ("aligned_only", "misaligned samples left out", "#e87ba4", "^")]
    variants = [v for v in variants if (d.variant == v[0]).any()]
    fig, axes = plt.subplots(1, len(regions), figsize=(2.6 * len(regions) + 1.8, 0.62 * len(classes) + 1.8),
                             sharey=True, sharex=True, squeeze=False)
    for ax, region in zip(axes[0], regions):
        ax.axvline(1, color=ps.INK_SOFT, lw=0.8)
        for j, cls in enumerate(classes):
            for k, (v, _, color, marker) in enumerate(variants):
                r = d[(d.region == region) & (d.cls == cls) & (d.variant == v)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = -j + 0.18 * ((len(variants) - 1) / 2 - k)
                ax.plot([r.ratio_lo, r.ratio_hi], [y, y], color=color, lw=1.6)
                ax.plot(r.ratio, y, marker, color=color, ms=5.5, mec="white", mew=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xlim(1 / 6, 6)          # the wider intervals run off the panel
        ax.set_title(region)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(axis="x")
    axes[0, 0].set_yticks([-j for j in range(len(classes))], [SHORT[c].replace("\n", ", ") for c in classes])
    fig.supxlabel(f"Odds ratio, {cfg['groups']['case']} / {cfg['groups']['control']} (95% CI, log scale)",
                  fontsize=10)
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=c, marker=m, label=l) for _, l, c, m in variants],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    ps.savefig(fig, path)


def make_all(cfg, values, res, qc):
    out = os.path.join(cfg["output_dir"], "figures")
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    primary, sub = C.region_names(cfg)
    v, r = values[values.variant == "main"], res[res.variant == "main"]
    strict_v, strict_r = values[values.variant == "glia_strict"], res[res.variant == "glia_strict"]
    regions = [(x, x) for x in [primary] + sub]
    for a, types, what in (("4ch", C.TYPES_4CH, "4-channel, 10 samples"),
                           ("3ch", C.TYPES_3CH, "3-channel, 16 samples")):
        cols = [(t, SHORT[t]) for t in types]
        for metric, ylabel in (("count", "cells"), ("fraction", "% of MADM cells"), ("density", "cells / mm3")):
            grid(cfg, v, r, regions, cols, f"{case} vs {ctl}, {what}, MADM colours merged", ylabel,
                 os.path.join(out, f"{a}_{metric}_pooled.png"), metric == "fraction",
                 lambda reg, t: dict(analysis=a, scheme="pooled", metric=metric, region=reg, cls=t))
        grid(cfg, strict_v, strict_r, regions, cols,
             f"{case} vs {ctl}, {what}, sensitivity: markers counted on YOLO glia only", "% of MADM cells",
             os.path.join(out, f"{a}_fraction_pooled_glia_strict.png"), True,
             lambda reg, t: dict(analysis=a, scheme="pooled", metric="fraction", region=reg, cls=t))
        for reg, _ in regions:
            for metric, ylabel in (("count", "cells"), ("fraction", "% of MADM cells")):
                grid(cfg, v, r, [(c, COLOR_LABEL[c]) for c in C.COLORS], cols,
                     f"{case} vs {ctl}, {what}, {reg}, by MADM colour", ylabel,
                     os.path.join(out, "by_color", f"{a}_{metric}_{reg}.png"), metric == "fraction",
                     lambda col, t, m=metric: dict(analysis=a, scheme="split", metric=m, region=reg, cls=f"{t}|{col}"))
        effects(cfg, res, a, os.path.join(out, f"{a}_effects.png"))
    grid(cfg, v, r, regions, [(t, SHORT[t]) for t in ("coexp_of_Sox9", "coexp_of_Olig2")],
         f"{case} vs {ctl}, all nuclei", "%", os.path.join(out, "nuclei_coexpression.png"), True,
         lambda reg, t: dict(analysis="tf", scheme="tf", metric="fraction", region=reg, cls=t))
    grid(cfg, v, r, regions, [(t, SHORT[t]) for t in C.TYPES_TF], f"{case} vs {ctl}, all nuclei", "nuclei",
         os.path.join(out, "nuclei_count.png"), False,
         lambda reg, t: dict(analysis="tf", scheme="tf", metric="count", region=reg, cls=t))
    grid(cfg, v, r, regions, [(t, SHORT[t]) for t in C.TYPES_TF], f"{case} vs {ctl}, all nuclei",
         "nuclei / mm3", os.path.join(out, "nuclei_density.png"), False,
         lambda reg, t: dict(analysis="tf", scheme="tf", metric="density", region=reg, cls=t))
    effects(cfg, res, "tf", os.path.join(out, "nuclei_effects.png"))
    grid(cfg, v, r, regions, [(("region", "volume"), "Volume (mm3)"), (("all_MADM", "count"), "MADM cells"),
                              (("all_MADM", "density"), "MADM cells / mm3")],
         f"{case} vs {ctl}, 16 samples: volume and total cells (p not corrected)", "",
         os.path.join(out, "qc_volume_total.png"), False,
         lambda reg, c: dict(analysis="3ch", scheme="total", region=reg, cls=c[0], metric=c[1]))
