"""Superficial vs deep layers of MO + SS + PTLp, FF vs FW (4-channel samples, 5 vs 5).

    python -m stats.tsc_ctx.depth_split --config stats/configs/tsc_isocortex.yaml --out <dir>

Superficial = layers 1, 2/3 and 4 (MO has no layer 4); deep = layers 5, 6a and 6b, of every
subarea of MO, SS and PTLp. Units: the three areas pooled ("MO+SS+PTLp") and each area alone,
each split into sup / deep, plus "all" (sup + deep) for reference.

Per unit, class and brain (as in run_stats / drilldown):
  count       number of cells
  density     cells per mm3 of the unit inside the brain mask, on the sample's own grid
              (labels_in_sample), so volumes are real tissue, not atlas volumes
  fraction    % of the unit's MADM cells
Depth distribution, per area and class:
  deep_share  % of the class' cells in the area that lie in deep layers
  deep_vs_sup deep / sup, of density and of fraction: is the FF change larger in one depth?
Volume of every unit is reported (and tested) because cortex size differs between groups.

Tests: Welch on the run_stats scales (log2 count / density / volume / deep_vs_sup, logit
fraction / deep_share). Benjamini-Hochberg per class x metric, over sup and deep: m = 2 for
MO+SS+PTLp (primary), m = 6 for the three areas; deep_share and deep_vs_sup over the 4 areas.
Ratios: count / density / volume / deep_vs_sup = FF / FW of geometric means (= 2 ** effect);
fraction / deep_share = FF mean % / FW mean %, no odds ratio. p_vol: same test with log2
(sup + deep) volume of the area as a covariate, for reference only.
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
from scipy import stats as sps

from stats.ontology import Ontology
from stats.region_volumes import _mask_on_reference_grid, find_run_volumes
from stats.tsc_ctx import common as C
from stats.tsc_ctx import extract, figures, models, tables

import nibabel as nib

plt = figures.plt
AREAS = {"MO": 500, "SS": 453, "PTLp": 22}
POOLED = "MO+SS+PTLp"
SUP_LAYERS = ("layer 1", "layer 2/3", "layer 4")
DEEP_LAYERS = ("layer 5", "layer 6a", "layer 6b")
DEPTHS = ["sup", "deep"]
CLASSES = C.TYPES_4CH + ["all_MADM"]
CLASS_LABELS = dict(C.TYPE_LABELS, all_MADM="All MADM cells", progenitor="Double positive",
                    glia_neg="Double-negative glia")


def layer_map(cfg):
    """-> {atlas id: (area, depth)} for every layer id of the three areas; raises if any id
    below an area is neither a layer nor a parent of layers (i.e. would hold cells)."""
    ont = Ontology.from_json(cfg["ontology_json"])
    out = {}
    for area, top in AREAS.items():
        for i in ont.ids[ont.descendants_of([top])]:
            name = str(ont.names[ont.order_of_ids(np.array([i]))[0]]).lower()
            if name.endswith(SUP_LAYERS):
                out[int(i)] = (area, "sup")
            elif name.endswith(DEEP_LAYERS):
                out[int(i)] = (area, "deep")
    return out


def unit_code(ids, lmap):
    """atlas ids -> code: 0 outside, 1..6 = area x depth in AREAS / DEPTHS order."""
    keys = [(a, d) for a in AREAS for d in DEPTHS]
    table = {i: keys.index(v) + 1 for i, v in lmap.items()}
    ids = np.asarray(ids, dtype=np.int64)
    u, inv = np.unique(ids, return_inverse=True)
    return np.array([table.get(int(i), 0) for i in u], dtype=np.int8)[inv].reshape(ids.shape), keys


def sample_rows(cfg, sample, regions, lmap):
    reg_cfg = C.registration_config(cfg, sample)
    labels, mask = find_run_volumes(C.run_dir(cfg, sample))
    img = nib.load(labels)
    lab = np.asarray(img.dataobj)
    inside, _ = _mask_on_reference_grid(mask, img)
    vox = float(np.prod(img.header.get_zooms()[:3])) * 1e-9
    code, keys = unit_code(lab, lmap)
    vol = {k: (code == j).sum() * vox for j, k in enumerate(keys, 1)}
    cov = {k: ((code == j) & inside).sum() * vox for j, k in enumerate(keys, 1)}

    cells = extract.load_madm_cells(cfg, sample, regions, C.to_local(reg_cfg["cells"]["cell_centroids_dir"]))
    cells["cls"] = [C.type_4ch(a, b, c) for a, b, c in zip(cells.soma, cells.sox9, cells.olig2)]
    cu, _ = unit_code(cells.region_id.to_numpy(), lmap)
    cells = cells[cu > 0].assign(area=[keys[j - 1][0] for j in cu[cu > 0]], depth=[keys[j - 1][1] for j in cu[cu > 0]])

    # Same cells as the Isocortex drilldown (1213_02): sup + deep of an area = the area.
    ref = os.path.join(C.to_local(cfg["output_dir"]), "per_sample_values.csv")
    if os.path.exists(ref):
        r = pd.read_csv(ref)
        r = r[(r["sample"] == sample) & (r.metric == "count") & r.region.isin(list(AREAS))]
        mine = cells.groupby(["area", "cls"]).size()
        theirs = r.set_index(["region", "cls"])["n"]
        theirs = theirs[theirs > 0]
        if not mine.sort_index().equals(theirs.sort_index().rename(None).astype(mine.dtype)):
            raise ValueError(f"{sample}: MO/SS/PTLp counts differ from {ref}")

    rows = []
    units = [(a, [a]) for a in AREAS] + [(POOLED, list(AREAS))]
    for name, members in units:
        for depth in DEPTHS + ["all"]:
            ds = DEPTHS if depth == "all" else [depth]
            d = cells[cells.area.isin(members) & cells.depth.isin(ds)]
            v = sum(vol[(a, x)] for a in members for x in ds)
            c = sum(cov[(a, x)] for a in members for x in ds)
            base = dict(sample=sample, area=name, depth=depth, coverage=c / v, madm=len(d))
            rows.append(dict(base, cls="volume", metric="volume", n=np.nan, value=c, denom=np.nan))
            for cls in CLASSES:
                n = len(d) if cls == "all_MADM" else int((d.cls == cls).sum())
                b = dict(base, cls=cls, n=n)
                rows += [dict(b, metric="count", value=n, denom=np.nan),
                         dict(b, metric="density", value=n / c, denom=c)]
                if cls != "all_MADM":
                    rows.append(dict(b, metric="fraction", value=n / len(d), denom=len(d)))
    extract.log(f"{sample}: {len(cells)} MADM cells in MO/SS/PTLp, "
                f"{(cells.depth == 'sup').mean():.1%} superficial; matches 1213_02")
    return rows


def depth_rows(values):
    """deep_share and deep_vs_sup from the sup / deep rows."""
    v = values[values.depth.isin(DEPTHS)]
    rows = []
    for (s, area, cls), d in v.groupby(["sample", "area", "cls"], sort=False):
        get = lambda metric, depth: d[(d.metric == metric) & (d.depth == depth)]  # noqa: E731
        base = dict(sample=s, area=area, cls=cls, depth="deep vs sup", coverage=d.coverage.min())
        if cls == "volume":
            sv, dv = get("volume", "sup").value.iloc[0], get("volume", "deep").value.iloc[0]
            rows.append(dict(base, metric="deep_share", n=dv, denom=sv + dv, value=dv / (sv + dv), madm=np.nan))
            continue
        ns, nd = get("count", "sup").n.iloc[0], get("count", "deep").n.iloc[0]
        rows.append(dict(base, metric="deep_share", n=nd, denom=ns + nd, value=nd / max(ns + nd, 1), madm=np.nan))
        for m in ("density", "fraction"):
            a, b = get(m, "sup"), get(m, "deep")
            if len(a) == 0:
                continue
            # half-cell correction, as on the analysis scale, so an empty unit stays finite
            ya = (a.n.iloc[0] + 0.5) / a.denom.iloc[0]
            yb = (b.n.iloc[0] + 0.5) / b.denom.iloc[0]
            rows.append(dict(base, metric=f"deep_vs_sup_{m}", n=np.nan, denom=np.nan, value=yb / ya, madm=np.nan))
    return pd.DataFrame(rows)


def analysis_scale(df):
    y = np.full(len(df), np.nan)
    base = df.metric.isin(["count", "density", "fraction", "volume"]).to_numpy()
    y[base] = tables.analysis_scale(df[base])
    ds = (df.metric == "deep_share").to_numpy()
    n, d = df.n.to_numpy(float), df.denom.to_numpy(float)
    vol = ds & (df.cls == "volume").to_numpy()
    y[ds & ~vol] = np.log2((n[ds & ~vol] + 0.5) / (d[ds & ~vol] - n[ds & ~vol] + 0.5))
    y[vol] = np.log2(n[vol] / (d[vol] - n[vol]))
    vs = df.metric.str.startswith("deep_vs_sup").to_numpy()
    y[vs] = np.log2(df.value.to_numpy(float)[vs])
    return y


def p_with_volume(y, g, logvol):
    X = np.column_stack([np.ones(len(y)), g, logvol])
    beta, se, df, _ = models._ols(y, X)
    return float(2 * sps.t.sf(abs(beta[1] / se[1]), df)) if se[1] > 0 else np.nan


def run_tests(cfg, values):
    case = cfg["groups"]["case"]
    vol = values[(values.cls == "volume") & (values.metric == "volume") & (values.depth == "all")]
    logvol = np.log2(vol.set_index(["sample", "area"]).value)
    rows = []
    for (metric, cls, area, depth), d in values.groupby(["metric", "cls", "area", "depth"], sort=False):
        g = (d.group == case).to_numpy().astype(int)
        y, raw = d.y.to_numpy(), d.value.to_numpy(float)
        f = models.fit(y, g)
        if f is None:
            continue
        loo = models.leave_one_out(y, g)
        if metric in ("fraction", "deep_share"):
            ratio, lo, hi = raw[g == 1].mean() / raw[g == 0].mean(), np.nan, np.nan
        else:
            ratio, lo, hi = 2 ** f["effect"], 2 ** f["ci_lo"], 2 ** f["ci_hi"]
        geo = metric.startswith("deep_vs_sup")
        mc = 2 ** y[g == 0].mean() if geo else raw[g == 0].mean()
        mf = 2 ** y[g == 1].mean() if geo else raw[g == 1].mean()
        lv = logvol.loc[list(zip(d["sample"], d.area))].to_numpy()
        rows.append(dict(metric=metric, cls=cls, area=area, depth=depth,
                         mean_control=mc, sd_control=raw[g == 0].std(ddof=1),
                         mean_case=mf, sd_case=raw[g == 1].std(ddof=1),
                         ratio=ratio, ratio_lo=lo, ratio_hi=hi, hedges_g=f["hedges_g"], df=f["df"], p=f["p"],
                         p_perm=models.permutation_p(y, g), loo_p_max=loo["loo_p_max"],
                         loo_worst_sample=d["sample"].iloc[loo["loo_worst"]],
                         p_vol=p_with_volume(y, g, lv) if cls != "volume" else np.nan,
                         min_cells=int(np.nanmin(d.n)) if metric in ("count", "density", "fraction") else np.nan))
    res = pd.DataFrame(rows)
    res["level"] = np.where(res.area == POOLED, "pooled", "area")
    res["family"] = np.where(res.depth == "all", "reference",
                             np.where(res.depth == "deep vs sup", "depth", res.level))
    res["p_adj"] = np.nan
    for _, i in res[res.family != "reference"].groupby(["metric", "cls", "family"]).groups.items():
        res.loc[i, "p_adj"] = models.benjamini_hochberg(res.loc[i, "p"])
        res.loc[i, "m_family"] = len(i)
    res["significant"] = res.p_adj < cfg["alpha"]
    return res


METRIC_TEXT = {"count": ("Number of cells", "fold change", 1, "{:.0f}"),
               "density": ("Cells per mm3", "fold change", 1, "{:.0f}"),
               "fraction": ("% of MADM cells", "proportion ratio", 100, "{:.2f}%"),
               "volume": ("Volume, mm3 (in brain mask)", "fold change", 1, "{:.3f}"),
               "deep_share": ("% in deep layers", "proportion ratio", 100, "{:.1f}%"),
               "deep_vs_sup_density": ("Density deep / sup", "ratio of geometric means", 1, "{:.2f}"),
               "deep_vs_sup_fraction": ("% of MADM, deep / sup", "ratio of geometric means", 1, "{:.2f}")}


def write_report(cfg, res, path):
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    out = [f"# TSC {case} vs {ctl}: superficial vs deep layers of MO + SS + PTLp", "",
           "4-channel samples, 5 vs 5, MADM colors merged, Welch t-test. Exploratory (chosen after the Isocortex "
           "results). Superficial = L1, L2/3, L4 (MO has no L4); deep = L5, L6a, L6b. Density = cells / mm3 inside "
           "the brain mask on each sample's own grid. p_adj: BH per class x metric over sup / deep (m = 2 pooled, "
           "m = 6 for the three areas), over the 4 areas for the depth metrics; 'all' rows are not adjusted. "
           "p_vol = same test with log2 area volume as covariate, reference only. Bold = p_adj < "
           f"{cfg['alpha']}.", "",
           "Deep / sup rows: geometric mean +/- arithmetic SD (the test runs on log2); the bars in "
           "figures/depth_distribution.png are arithmetic means.", "",
           "Registration caveat (2026-12-16 check): the sup/deep border depth follows cortex size, which is larger "
           "in FF; FW7's atlas cortex looks too thin (superficial share likely underestimated); FW8 has extra cells "
           "40-120 um under the pia. Not corrected here.", ""]
    order = ["astro", "all_MADM", "volume", "oligo", "progenitor", "glia_neg", "non_glia"]
    for cls in order:
        d = res[res.cls == cls]
        if d.empty:
            continue
        out += [f"## {CLASS_LABELS.get(cls, 'Volume')}", ""]
        for metric, (title, rname, s, fmt) in METRIC_TEXT.items():
            t = d[d.metric == metric]
            if t.empty:
                continue
            out += [f"### {title}", "",
                    f"| area | depth | {ctl} | {case} | {rname} | p | p_adj | p_vol | permutation p | largest leave-one-out p |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            t = t.assign(_a=t.area.map({POOLED: 0, "MO": 1, "SS": 2, "PTLp": 3}),
                         _d=t.depth.map({"sup": 0, "deep": 1, "all": 2, "deep vs sup": 3})).sort_values(["_a", "_d"])
            for r in t.itertuples():
                b = "**" if r.significant else ""
                pa = "" if np.isnan(r.p_adj) else f"{b}{r.p_adj:.3g}{b}"
                out.append(f"| {r.area} | {r.depth} | {fmt.format(r.mean_control * s)} +/- {fmt.format(r.sd_control * s)} | "
                           f"{fmt.format(r.mean_case * s)} +/- {fmt.format(r.sd_case * s)} | {models.ratio_text(r)} | "
                           f"{r.p:.3g} | {pa} | {r.p_vol:.3g} | {r.p_perm:.3g} | {r.loo_p_max:.3g} ({r.loo_worst_sample}) |")
            out.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def _percent(values):
    """Copy with fractions and deep shares in %, for the dot panels."""
    v = values.copy()
    pct = v.metric.isin(["fraction", "deep_share"])
    v.loc[pct, "value"] = v.loc[pct, "value"] * 100
    return v


def figure(cfg, values, res, cls, path):
    cols = [(f"{a}|{d}", f"{a} {d}") for a in [POOLED] + list(AREAS) for d in DEPTHS]
    rows = [("count", "Number of cells"), ("density", "Cells per mm3"), ("fraction", "% of MADM")]
    if cls == "all_MADM":
        rows = rows[:2]
    figures.grid(cfg, _percent(values), res, rows, cols, f"{CLASS_LABELS[cls]}, MO + SS + PTLp by depth, 5 vs 5", "", path,
                 False, lambda rk, ck: dict(cls=cls, metric=rk, area=ck.split("|")[0], depth=ck.split("|")[1]))


def figure_depth(cfg, values, res, path):
    cols = [(a, a) for a in [POOLED] + list(AREAS)]
    rows = [(("astro", "deep_share"), "astro, % deep"), (("all_MADM", "deep_share"), "all MADM, % deep"),
            (("volume", "deep_share"), "volume, % deep"), (("astro", "deep_vs_sup_fraction"), "astro % of MADM, deep/sup"),
            (("astro", "deep_vs_sup_density"), "astro density, deep/sup")]
    figures.grid(cfg, _percent(values), res, rows, cols, "Depth distribution, MO + SS + PTLp, 5 vs 5", "", path, False,
                 lambda rk, ck: dict(cls=rk[0], metric=rk[1], area=ck, depth="deep vs sup"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    if any(v["batch"] != "new" for v in cfg["samples"].values()):
        raise SystemExit("4-channel (batch: new) samples only")
    regions, lmap = C.Regions(cfg), layer_map(cfg)
    values = pd.DataFrame([r for s in cfg["samples"] for r in sample_rows(cfg, s, regions, lmap)])
    values = pd.concat([values, depth_rows(values)], ignore_index=True)
    values["group"] = values["sample"].map(lambda s: cfg["samples"][s]["group"])
    values["batch"] = "new"
    values["y"] = analysis_scale(values)
    res = run_tests(cfg, values)

    out = C.to_local(args.out)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    shutil.copy2(cfg["_path"], os.path.join(out, "config_used.yaml"))
    shutil.copy2(__file__, os.path.join(out, "depth_split.py"))
    res.to_csv(os.path.join(out, "tests.csv"), index=False)
    values.drop(columns="y").to_csv(os.path.join(out, "per_sample_values.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out, "tests.xlsx"), engine="openpyxl") as xw:
        res.to_excel(xw, sheet_name="Tests", index=False)
        values.pivot_table(index=["cls", "metric", "area", "depth"], columns="sample", values="value",
                           sort=False).reset_index().to_excel(xw, sheet_name="PerSample", index=False)
    write_report(cfg, res, os.path.join(out, "report.md"))
    for cls in CLASSES:
        figure(cfg, values, res, cls, os.path.join(out, "figures", f"{cls}_by_depth.png"))
    figure_depth(cfg, values, res, os.path.join(out, "figures", "depth_distribution.png"))
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
