"""Workbook, csv files and the markdown summary."""
import os
import shutil

import numpy as np
import pandas as pd

from stats.tsc_ctx import common as C
from stats.tsc_ctx import models

TEST_COLUMNS = ["role", "region", "cls", "label", "mean_control", "sd_control", "mean_case", "sd_case",
                "ratio", "ratio_lo", "ratio_hi", "hedges_g", "df", "p", "p_adj", "m_family", "significant",
                "direction", "p_perm", "loo_p_max", "loo_worst_sample", "loo_sign_kept", "effect_old",
                "effect_new", "p_group_x_batch", "strict_ratio", "strict_p", "chance_ratio", "chance_p", "aligned_ratio", "aligned_p",
                "robust_direction", "min_cells", "low_count"]

README = """\
TSC {case} vs {control}, cortical plate (olfactory bulb removed)

Effects are {case} relative to {control}.
  fraction rows   ratio = mean {case} proportion / mean {control} proportion. Tested on the logit of  (cells of this type / all MADM cells in the region).
  count rows      ratio = fold change of the number of cells in the region (one hemisphere). Tested on log2.
  density rows    ratio = fold change of cells per mm3. Tested on log2.

Analyses
  4ch   10 samples (5 vs 5), GFP/RFP/Sox9/Olig2, 5 cell types. Welch t-test.
  3ch   16 samples (8 vs 8), GFP/RFP/Sox9 (Olig2 ignored), 3 cell types. Linear model: group + batch (old/new).
  tf    10 samples, every Sox9 / Olig2 nucleus, MADM or not. Welch t-test.
  The 10 samples of 4ch are also in 3ch, so one does not confirm the other.

Cell types (4ch)                                        (3ch)
  astro       Sox9+ Olig2-, YOLO neuron or glia           Sox9_pos          Sox9+, neuron or glia
  oligo       Sox9- Olig2+, neuron or glia                glia_Sox9neg      Sox9-, YOLO glia
  progenitor  Sox9+ Olig2+, neuron or glia                non_glia_Sox9neg  Sox9-, YOLO neuron
  glia_neg    Sox9- Olig2-, YOLO glia
  non_glia    Sox9- Olig2-, YOLO neuron
  Sheets ending in _pooled merge the MADM colours; _by_color split each type into GFP, RFP and GFP_RFP.

Role
  primary      cortical plate, colours merged, fraction or count: the confirmatory tests
  secondary    the three sub regions (colours merged), or the cortical plate split by colour
  supporting   density.   exploratory   sub regions split by colour.   sensitivity   see below.
  descriptive  counts, totals, volume: p values are not corrected.

p_adj is Benjamini-Hochberg within (analysis, variant, colour scheme, metric, cortical plate | sub regions);
m_family is how many tests that is.

Robustness columns
  p_perm                 exact permutation p (within batch for 3ch)
  loo_*                  one sample left out at a time: largest p, the sample behind it, whether the sign holds
  effect_old/effect_new  3ch effect within each batch (log2 scale); p_group_x_batch tests whether they differ
  strict_*               a marker only counts on cells YOLO called glia
  chance_*               Sox9/Olig2 positivity that survives moving the nuclei 26 um removed. Over-corrects.
  aligned_*              4ch and tf without the samples whose Sox9 and Olig2 channels are misaligned (see QC)
  robust_direction       TRUE if all of the above keep the direction
  low_count              some sample has fewer than 30 such cells in the region
"""


def _ascii(df, name):
    for col in df.columns:
        for v in [col] + [x for x in df[col] if isinstance(x, str)]:
            if not str(v).isascii():
                raise ValueError(f"sheet {name}: non-ASCII text {v!r}")


def _label(cls):
    t, _, color = cls.partition("|")
    return C.TYPE_LABELS.get(t, t) + (f", {color.replace('GFP_RFP', 'GFP+RFP')}" if color else "")


def tidy(res):
    out = res.assign(label=res["cls"].map(_label))
    return out[["analysis", "variant", "scheme", "metric", "tier"] + [c for c in TEST_COLUMNS if c in out]]


def _wide(values):
    d = values[(values.variant == "main")].copy()
    idx = ["analysis", "scheme", "metric", "region", "cls"]
    order = list(dict.fromkeys(values["sample"]))
    return d.pivot_table(index=idx, columns="sample", values="value", sort=False)[order].reset_index()


def write_tables(cfg, values, res, qc, odd):
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    shutil.copy2(cfg["_path"], os.path.join(out, "config_used.yaml"))
    tests = tidy(res)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    values.drop(columns="y").to_csv(os.path.join(out, "per_sample_values.csv"), index=False)
    qc.to_csv(os.path.join(out, "qc_per_sample.csv"), index=False)
    odd.to_csv(os.path.join(out, "anomalies.csv"), index=False)

    main = tests[tests.variant == "main"]
    sheets = {"Primary_Secondary": main[main.role.isin(["primary", "secondary"])]}
    for a in ("4ch", "3ch"):
        for scheme, suffix in (("pooled", "pooled"), ("split", "by_color")):
            sheets[f"{a}_{suffix}"] = main[(main.analysis == a) & (main.scheme == scheme)]
    sheets["All_nuclei"] = main[main.analysis == "tf"]
    sheets["Totals_volume"] = main[main.scheme == "total"]
    sheets["Sensitivity"] = tests[tests.variant != "main"]
    sheets["PerSample"] = _wide(values)
    sheets["QC"] = qc
    sheets["Anomalies"] = odd
    readme = README.format(case=cfg["groups"]["case"], control=cfg["groups"]["control"])
    path = os.path.join(out, "tsc_ctx_stats.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"ReadMe": readme.splitlines()}).to_excel(xw, sheet_name="ReadMe", index=False)
        xw.sheets["ReadMe"].column_dimensions["A"].width = 120
        for name, df in sheets.items():
            df = df.dropna(axis=1, how="all") if name not in ("QC", "Anomalies") else df
            _ascii(df, name)
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cells in ws.columns:
                head = str(cells[0].value or "")
                longest = max([len(head)] + [len(str(c.value)) for c in cells[1:40]
                                             if isinstance(c.value, str)])
                ws.column_dimensions[cells[0].column_letter].width = min(max(longest + 2, 9), 34)
                for c in cells[1:]:
                    if isinstance(c.value, float):
                        c.number_format = "0.0000" if abs(c.value) < 1 else "0.00" if abs(c.value) < 1000 else "0"
    print(f"Wrote {path}")


def _pct(r):
    return (f"{100 * r.mean_control:.2f} +/- {100 * r.sd_control:.2f}",
            f"{100 * r.mean_case:.2f} +/- {100 * r.sd_case:.2f}")


def _num(r):
    return f"{r.mean_control:.0f} +/- {r.sd_control:.0f}", f"{r.mean_case:.0f} +/- {r.sd_case:.0f}"


def _md_table(cfg, d, fmt, ratio_name):
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    lines = [f"| region | class | {ctl} | {case} | {ratio_name}{'' if ratio_name == 'proportion ratio' else ' (95% CI)'} | p | p_adj | robust direction |",
             "|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        a, b = fmt(r)
        mark = "**" if r.significant else ""
        rob = {True: "yes", False: "no"}.get(r.robust_direction, "-")
        lines.append(f"| {r.region} | {_label(r.cls)} | {a} | {b} | {models.ratio_text(r)}"
                     f" | {r.p:.3g} | {mark}{r.p_adj:.3g}{mark} | {rob} |")
    return "\n".join(lines)


def write_markdown(cfg, res, qc, odd):
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    main = res[res.variant == "main"]
    frac = main[main.metric == "fraction"]
    out = [f"# TSC {case} vs {ctl}: cortical plate statistics", "",
           "Olfactory bulb removed. Effects are " f"{case} relative to {ctl}. Bold = p_adj < {cfg['alpha']}. "
           "`tsc_ctx_stats.xlsx` has everything, its ReadMe sheet the definitions.", "", "## Significant tests", ""]
    counts = (main[main.role.isin(["primary", "secondary", "supporting", "exploratory"])]
              .groupby(["role", "analysis", "scheme", "metric", "tier"], sort=False)
              .agg(tests=("p", "size"), raw=("p", lambda p: int((p < cfg["alpha"]).sum())),
                   adj=("significant", "sum")).reset_index())
    order = {"primary": 0, "secondary": 1, "supporting": 2, "exploratory": 3}
    counts = counts.sort_values("metric", key=lambda m: m.map({"count": 0, "fraction": 1, "density": 2}), kind="stable")
    counts = counts.sort_values("role", key=lambda s: s.map(order), kind="stable")
    out += ["| role | analysis | classes | metric | regions | tests | p < 0.05 | p_adj < 0.05 |",
            "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.role} | {r.analysis} | {r.scheme} | {r.metric} | {r.tier} | {r.tests} | {r.raw} | {r.adj} |"
            for r in counts.itertuples()]
    titles = {"4ch": "4-channel, 5 vs 5", "3ch": "3-channel, 8 vs 8 (batch-adjusted)",
              "tf": "All Sox9 / Olig2 nuclei, 5 vs 5"}
    for a in ("4ch", "3ch", "tf"):
        scheme = "tf" if a == "tf" else "pooled"
        name = "% of Sox9+ or Olig2+ nuclei" if a == "tf" else "% of MADM cells, colours merged"
        out += ["", f"## {titles[a]}", "", "### Number of cells (one hemisphere)", "",
                _md_table(cfg, main[(main.metric == "count") & (main.analysis == a) & (main.scheme == scheme)],
                          _num, "fold change"),
                "", f"### {name}", "",
                _md_table(cfg, frac[(frac.analysis == a) & (frac.scheme == scheme)], _pct, "proportion ratio"),
                "", "### Density (per mm3)", "",
                _md_table(cfg, main[(main.metric == "density") & (main.analysis == a) & (main.scheme == scheme)],
                          _num, "fold change")]
        if a != "tf":
            primary, _ = C.region_names(cfg)
            out += ["", "### % of MADM cells, split by MADM colour", "",
                    _md_table(cfg, frac[(frac.analysis == a) & (frac.scheme == "split")
                                        & (frac.region == primary)], _pct, "proportion ratio")]
    tot = main[(main.scheme == "total") & (main.analysis == "3ch")]
    out += ["", "## Totals and volume (16 samples, p not corrected)", "",
            f"| region | quantity | {ctl} | {case} | ratio | p | old batch (log2) | new batch (log2) | group x batch p |",
            "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.region} | {r.cls} {r.metric} | {r.mean_control:.4g} | {r.mean_case:.4g} | {r.ratio:.2f} | {r.p:.3g}"
            f" | {r.effect_old:+.2f} | {r.effect_new:+.2f} | {r.p_group_x_batch:.3g} |" for r in tot.itertuples()]
    out += ["", "## Anomalies", "", "Outlier p is Bonferroni-corrected over samples; group p is not corrected.", "",
            "| kind | quantity | sample | p | detail |", "|---|---|---|---|---|"]
    out += [f"| {r.kind} | {r.what} | {r.sample} | {'' if np.isnan(r.p) else f'{r.p:.3g}'} | {r.detail} |"
            for r in odd.itertuples()]
    out += ["", "## QC per sample", "", "| " + " | ".join(qc.columns) + " |", "|" + "---|" * len(qc.columns)]
    for r in qc.itertuples(index=False):
        out.append("| " + " | ".join(
            "" if isinstance(v, float) and np.isnan(v) else f"{v:.4g}" if isinstance(v, float) else str(v)
            for v in r) + " |")
    path = os.path.join(cfg["output_dir"], "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"Wrote {path}")
