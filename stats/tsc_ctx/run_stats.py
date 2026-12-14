"""Step 2: cached counts of every sample -> tests, workbook, figures, report.

    python -m stats.tsc_ctx.run_stats --config stats/configs/tsc_ctx.yaml

Run extract.py for every sample first. See stats/README.md.
"""
import argparse
import os

import numpy as np
import pandas as pd

from stats.tsc_ctx import common as C
from stats.tsc_ctx import models, report, tables

KEYS = ["analysis", "variant", "scheme", "metric", "region", "cls"]
FAMILY = ["analysis", "variant", "scheme", "metric", "tier"]
LOW_COUNT = 30


def role_of(r):
    """What a row may be used for."""
    if r["scheme"] == "total":
        return "descriptive"
    if r["variant"] != "main":
        return "sensitivity"
    if r["metric"] == "density":
        return "supporting"
    if r["scheme"] in ("pooled", "tf"):
        return "primary" if r["tier"] == "primary" else "secondary"
    return "secondary" if r["tier"] == "primary" else "exploratory"


def run_tests(cfg, values):
    case, control = cfg["groups"]["case"], cfg["groups"]["control"]
    primary, _ = C.region_names(cfg)
    rows = []
    for key, d in values.groupby(KEYS, sort=False):
        row = dict(zip(KEYS, key))
        row["tier"] = "primary" if row["region"] == primary else "sub"
        row["role"] = role_of(row)
        g = (d["group"] == case).to_numpy().astype(int)
        batch = (d["batch"] == "new").to_numpy().astype(int) if row["analysis"] == "3ch" else None
        y, raw = d["y"].to_numpy(), d["value"].to_numpy()
        row.update(n_control=int((g == 0).sum()), n_case=int((g == 1).sum()),
                   mean_control=raw[g == 0].mean(), sd_control=raw[g == 0].std(ddof=1),
                   mean_case=raw[g == 1].mean(), sd_case=raw[g == 1].std(ddof=1),
                   min_cells=float(d["n"].min()))
        fit = models.fit(y, g, batch)
        if fit is None:
            raise ValueError(f"test undefined for {row}")
        row.update(fit)
        row["ratio"], row["ratio_lo"], row["ratio_hi"] = models.fold_change(
            row["metric"], fit, row["mean_control"], row["mean_case"])
        if row["variant"] == "main" and row["metric"] in ("fraction", "density"):
            row["p_perm"] = models.permutation_p(y, g, batch)
            loo = models.leave_one_out(y, g, batch)
            row.update(loo_p_max=loo["loo_p_max"], loo_sign_kept=loo["loo_sign_kept"],
                       loo_worst_sample=d["sample"].iloc[loo["loo_worst"]])
            if row["metric"] != "fraction":
                row.update(loo_ratio_min=2 ** loo["loo_effect_min"], loo_ratio_max=2 ** loo["loo_effect_max"])
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_adj"] = np.nan
    res["m_family"] = 0
    tested = res["scheme"] != "total"
    for _, idx in res[tested].groupby(FAMILY).groups.items():
        res.loc[idx, "p_adj"] = models.benjamini_hochberg(res.loc[idx, "p"])
        res.loc[idx, "m_family"] = len(idx)
    res["significant"] = res["p_adj"] < cfg["alpha"]
    res["low_count"] = res["min_cells"] < LOW_COUNT
    res["direction"] = np.where(res["effect"] > 0, f"{case} > {control}", f"{case} < {control}")
    return _robustness(cfg, res)


def _robustness(cfg, res):
    """For every main fraction row: do the sensitivity variants, the two batches
    and leave-one-out agree with it?"""
    id_cols = ["analysis", "scheme", "metric", "region", "cls"]
    out = res.copy()
    for variant, col in (("glia_strict", "strict"), ("chance_corrected", "chance"), ("aligned_only", "aligned")):
        v = res[res.variant == variant][id_cols + ["effect", "p", "ratio"]]
        v = v.rename(columns={"effect": f"{col}_effect", "p": f"{col}_p", "ratio": f"{col}_ratio"})
        out = out.merge(v, on=id_cols, how="left")
    main = (out["variant"] == "main") & (out["metric"] == "fraction")
    sign = np.sign(out["effect"])

    def same(col):
        return out[col].isna() | (np.sign(out[col]) == sign) if col in out else True

    agree = (out["loo_sign_kept"].fillna(True).astype(bool) & same("strict_effect") & same("chance_effect") & same("aligned_effect")
             & same("effect_old") & same("effect_new"))
    out["robust_direction"] = np.where(main, agree, None)
    return out


def anomalies(cfg, qc, values):
    """Samples and technical quantities worth looking at, independent of any result."""
    case = cfg["groups"]["case"]
    rows = []
    log_cols = {"ctx_volume_mm3", "ctx_MADM_cells", "ctx_MADM_per_mm3", "n_sox9_nuclei", "n_olig2_nuclei"}
    cols = [c for c in qc.columns if c not in ("sample", "group", "batch", "lookup_agreement_pct",
                                               "sox9_rule_check_pct", "ctx_coverage")
            and not c.startswith("offset_")]

    def check(name, d, y, batch):
        g = (d["group"] == case).to_numpy().astype(int)
        f = models.fit(y, g, batch)
        if f and f["p"] < 0.05:
            rows.append(dict(kind="groups differ", what=name, sample="", p=f["p"],
                             detail=f"{case} {d.loc[g == 1, 'v'].mean():.4g} vs "
                                    f"{cfg['groups']['control']} {d.loc[g == 0, 'v'].mean():.4g}"))
        _, p = models.studentized_outliers(y, g, batch)
        for s, v, pi in zip(d["sample"], d["v"], p):
            if pi * len(d) < 0.05:
                rows.append(dict(kind="outlier sample", what=name, sample=s, p=min(pi * len(d), 1.0),
                                 detail=f"value {v:.4g}, others of its group and batch differ"))

    for c in cols:
        d = qc[["sample", "group", "batch", c]].dropna().rename(columns={c: "v"}).reset_index(drop=True)
        y = np.log2(d["v"].to_numpy(float)) if c in log_cols else d["v"].to_numpy(float)
        b = (d["batch"] == "new").to_numpy().astype(int)
        check(c, d, y, b if 0 < b.sum() < len(b) else None)
        # A difference confined to one batch is hidden by the pooled test.
        if b.sum() < len(b):
            for batch in ("old", "new"):
                m = (d["batch"] == batch).to_numpy()
                dd = d[m].reset_index(drop=True)
                g = (dd["group"] == case).to_numpy().astype(int)
                f = models.fit(y[m], g)
                if f and f["p"] < 0.05:
                    rows.append(dict(kind=f"groups differ ({batch} batch)", what=c, sample="", p=f["p"],
                                     detail=f"{case} {dd.loc[g == 1, 'v'].mean():.4g} vs "
                                            f"{cfg['groups']['control']} {dd.loc[g == 0, 'v'].mean():.4g}"))
    primary, _ = C.region_names(cfg)
    main = values[(values.variant == "main") & (values.metric == "fraction")
                  & (values.region == primary) & values.scheme.isin(["pooled", "tf"])]
    for (analysis, cls), d in main.groupby(["analysis", "cls"], sort=False):
        d = d.reset_index(drop=True).assign(v=d["value"].to_numpy())
        g = (d["group"] == case).to_numpy().astype(int)
        b = (d["batch"] == "new").to_numpy().astype(int) if analysis == "3ch" else None
        _, p = models.studentized_outliers(d["y"].to_numpy(), g, b)
        for s, v, pi in zip(d["sample"], d["v"], p):
            if pi * len(d) < 0.05:
                rows.append(dict(kind="outlier sample", what=f"{analysis} {cls} fraction", sample=s,
                                 p=min(pi * len(d), 1.0), detail=f"value {v:.4g}"))
    for r in qc.to_dict("records"):
        if r["ctx_coverage"] < 0.9:
            rows.append(dict(kind="low coverage", what="ctx_coverage", sample=r["sample"], p=np.nan,
                             detail=f"{r['ctx_coverage']:.2f} of the region is inside the brain mask"))
        for pair in ("soma_Sox9", "Sox9_Olig2"):
            pct = r.get(f"offset_{pair}_bad_blocks_pct")
            if pct is not None and pct > 100 * cfg["misaligned_blocks"]:
                rows.append(dict(kind="channels misaligned", what=pair.replace("_", " to "), sample=r["sample"],
                                 p=np.nan, detail=f"{pct:.0f}% of blocks off by more than {cfg['max_offset_px']} px"
                                                  f" (median {r[f'offset_{pair}_median_px']:.1f} px)"))
        if r["lookup_agreement_pct"] < 95:
            rows.append(dict(kind="check failed", what="lookup_agreement_pct", sample=r["sample"], p=np.nan,
                             detail=f"{r['lookup_agreement_pct']:.1f}% (affects the nuclei counts only)"))
        if abs(r["sox9_pct"] - r["sox9_rule_check_pct"]) > 2:
            rows.append(dict(kind="check failed", what="sox9_rule_check_pct", sample=r["sample"], p=np.nan,
                             detail=f"pipeline {r['sox9_pct']:.1f}%, re-match {r['sox9_rule_check_pct']:.1f}%"))
    return pd.DataFrame(rows, columns=["kind", "what", "sample", "p", "detail"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    missing = [s for s in cfg["samples"] if not os.path.exists(C.info_path(cfg, s))
               or not os.path.exists(C.cache_path(cfg, s, "offsets"))]
    if missing:
        raise SystemExit(f"run stats.tsc_ctx.extract and channel_offset first for: {missing}")

    values = tables.build(cfg)
    values["y"] = tables.analysis_scale(values)
    qc = tables.qc_table(cfg)
    res = run_tests(cfg, values)
    odd = anomalies(cfg, qc, values)
    report.write_tables(cfg, values, res, qc, odd)
    report.write_markdown(cfg, res, qc, odd)
    if not args.no_figures:
        from stats.tsc_ctx import figures
        figures.make_all(cfg, values, res, qc)
    print(f"Results in {cfg['output_dir']}")


if __name__ == "__main__":
    main()
