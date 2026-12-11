"""Cached per-sample counts -> one long table of values per sample.

Columns: analysis, variant, scheme, region, cls, metric, sample, value, n, denom

  analysis  3ch (16 samples) | 4ch (10) | tf (10)
  variant   main | glia_strict | chance_corrected | aligned_only
  scheme    pooled (colours merged) | split (by GFP / RFP / GFP_RFP) | tf | total
  metric    fraction | density | count | volume
"""
import numpy as np
import pandas as pd

from stats.tsc_ctx import common as C

ANALYSES = ("4ch", "3ch")


def samples_of(cfg, analysis):
    return [s for s, v in cfg["samples"].items() if analysis == "3ch" or v["batch"] == "new"]


def with_primary(cfg, df, value_cols):
    """Append the primary region (= sum of everything in it) and drop '<primary>_other'."""
    primary, sub = C.region_names(cfg)
    keys = [c for c in df.columns if c not in value_cols + ["region"]]
    if keys:
        top = df.groupby(keys)[value_cols].sum().reset_index()
    else:
        top = df[value_cols].sum().to_frame().T
    top.insert(0, "region", primary)
    return pd.concat([top, df[df["region"].isin(sub)]], ignore_index=True)


def load_volumes(cfg):
    out = []
    for s in cfg["samples"]:
        v = with_primary(cfg, pd.read_csv(C.cache_path(cfg, s, "volumes")), ["volume_mm3", "covered_mm3"])
        out.append(v.assign(sample=s))
    return pd.concat(out, ignore_index=True)


def load_cells(cfg, sample):
    return with_primary(cfg, pd.read_csv(C.cache_path(cfg, sample, "cells")), ["n"])


# ---- chance correction -----------------------------------------------------

def correct_for_chance(cells, chance, four):
    """Remove the Sox9/Olig2 positivity that survives moving the nuclei.

    Model, per region x soma x colour: observed state = true state OR a chance
    state, with the chance states' frequencies taken from the shifted match. That
    is a 4x4 triangular system (neg, Sox9, Olig2, both); solve it. Negative
    solutions are clipped. Real nuclei exclude each other, so the shifted rate
    over-states chance: this is the far end of the correction, not an estimate of
    the truth."""
    chance = chance[chance["shift"] != "none"]
    keys = ["region", "soma", "color"]
    states = [(0, 0), (1, 0), (0, 1), (1, 1)] if four else [(0, 0), (1, 0)]
    if not four:
        cells = cells.assign(olig2=0).groupby(keys + ["sox9", "olig2"])["n"].sum().reset_index()
        chance = chance.assign(olig2=0)
    rows = []
    for key, grp in cells.groupby(keys):
        obs = np.array([grp.loc[(grp.sox9 == s) & (grp.olig2 == o), "n"].sum() for s, o in states], float)
        ch = chance[(chance[keys] == list(key)).all(axis=1)]
        c = np.array([ch.loc[(ch.sox9 == s) & (ch.olig2 == o), "n"].sum() for s, o in states], float)
        if c.sum() == 0:
            raise ValueError(f"no chance counts for {key}")
        c /= c.sum()
        M = np.zeros((len(states), len(states)))
        for j, t in enumerate(states):
            for k, e in enumerate(states):
                M[states.index((t[0] | e[0], t[1] | e[1])), j] += c[k]
        true = np.clip(np.linalg.solve(M, obs), 0, None)
        true *= obs.sum() / true.sum()
        rows += [dict(zip(keys, key), sox9=s, olig2=o, n=v) for (s, o), v in zip(states, true)]
    return pd.DataFrame(rows)


# ---- long table ------------------------------------------------------------

def _madm_rows(cfg, analysis, variant, sample, vols):
    cells = load_cells(cfg, sample)
    four = analysis == "4ch"
    if variant == "chance_corrected":
        chance = pd.read_csv(C.cache_path(cfg, sample, "chance"))
        chance = with_primary(cfg, chance[["region", "shift", "soma", "color", "sox9", "olig2", "n"]], ["n"])
        cells = correct_for_chance(cells, chance, four)
    strict = variant == "glia_strict"
    if four:
        f = C.type_4ch_strict if strict else C.type_4ch
        cells["type"] = [f(a, b, c) for a, b, c in zip(cells.soma, cells.sox9, cells.olig2)]
        types = C.TYPES_4CH
    else:
        f = C.type_3ch_strict if strict else C.type_3ch
        cells["type"] = [f(a, b) for a, b in zip(cells.soma, cells.sox9)]
        types = C.TYPES_3CH
    rows = []
    primary, sub = C.region_names(cfg)
    for region in [primary] + sub:
        grp = cells[cells["region"] == region]
        total = grp["n"].sum()
        vol = vols.loc[(vols["sample"] == sample) & (vols["region"] == region), "covered_mm3"].iloc[0]
        classes = [("pooled", t, grp.loc[grp.type == t, "n"].sum()) for t in types]
        classes += [("split", f"{t}|{c}", grp.loc[(grp.type == t) & (grp.color == c), "n"].sum())
                    for t in types for c in C.COLORS]
        for scheme, cls, n in classes:
            base = dict(analysis=analysis, variant=variant, scheme=scheme, region=region,
                        cls=cls, sample=sample, n=n)
            rows.append(dict(base, metric="fraction", value=n / total, denom=total))
            if variant == "main":
                rows.append(dict(base, metric="density", value=n / vol, denom=vol))
                rows.append(dict(base, metric="count", value=n, denom=np.nan))
        if variant == "main":
            base = dict(analysis=analysis, variant=variant, scheme="total", region=region,
                        sample=sample, n=total)
            rows.append(dict(base, cls="all_MADM", metric="count", value=total, denom=np.nan))
            rows.append(dict(base, cls="all_MADM", metric="density", value=total / vol, denom=vol))
            rows.append(dict(base, cls="region", metric="volume", value=vol, denom=np.nan))
    return rows


def _tf_rows(cfg, sample, vols):
    nuc = with_primary(cfg, pd.read_csv(C.cache_path(cfg, sample, "nuclei")),
                       C.TYPES_TF + ["approx_pairs", "approx_pairs_shifted"])
    rows = []
    for r in nuc.to_dict("records"):
        vol = vols.loc[(vols["sample"] == sample) & (vols["region"] == r["region"]), "covered_mm3"].iloc[0]
        chance = r["approx_pairs_shifted"] / r["approx_pairs"]
        for variant, both in (("main", r["Sox9_Olig2"]), ("chance_corrected", r["Sox9_Olig2"] * (1 - chance))):
            sox9 = r["Sox9_only"] + r["Sox9_Olig2"]
            olig2 = r["Olig2_only"] + r["Sox9_Olig2"]
            base = dict(analysis="tf", variant=variant, scheme="tf", region=r["region"], sample=sample)
            rows.append(dict(base, cls="coexp_of_Sox9", metric="fraction", value=both / sox9, n=both, denom=sox9))
            rows.append(dict(base, cls="coexp_of_Olig2", metric="fraction", value=both / olig2, n=both, denom=olig2))
        for t in C.TYPES_TF:
            base = dict(analysis="tf", variant="main", scheme="tf", region=r["region"], sample=sample,
                        cls=t, n=r[t])
            rows.append(dict(base, metric="density", value=r[t] / vol, denom=vol))
            rows.append(dict(base, metric="count", value=r[t], denom=np.nan))
    return rows


def misaligned_samples(cfg):
    """Samples whose Sox9 and Olig2 channels are visibly shifted in too many blocks."""
    out = []
    for s in samples_of(cfg, "4ch"):
        d = pd.read_csv(C.cache_path(cfg, s, "offsets"))
        d = d[d["pair"] == "Sox9-Olig2"]
        if (d["offset_px"] > cfg["max_offset_px"]).mean() > cfg["misaligned_blocks"]:
            out.append(s)
    return out


def build(cfg):
    vols = load_volumes(cfg)
    rows = []
    for analysis in ANALYSES:
        for variant in ("main", "glia_strict", "chance_corrected"):
            for s in samples_of(cfg, analysis):
                rows += _madm_rows(cfg, analysis, variant, s, vols)
    for s in samples_of(cfg, "tf"):
        rows += _tf_rows(cfg, s, vols)
    df = pd.DataFrame(rows)
    bad = misaligned_samples(cfg)
    if bad:
        keep = ((df["variant"] == "main") & df["analysis"].isin(["4ch", "tf"]) & (df["metric"] == "fraction")
                & ~df["sample"].isin(bad))
        df = pd.concat([df, df[keep].assign(variant="aligned_only")], ignore_index=True)
    df["group"] = df["sample"].map(lambda s: cfg["samples"][s]["group"])
    df["batch"] = df["sample"].map(lambda s: cfg["samples"][s]["batch"])
    return df


def analysis_scale(df):
    """-> y: logit for fractions (half-cell correction), log2 for the rest."""
    frac = (df["metric"] == "fraction").to_numpy()
    y = np.empty(len(df))
    n, d = df["n"].to_numpy(float), df["denom"].to_numpy(float)
    y[frac] = np.log2((n[frac] + 0.5) / (d[frac] - n[frac] + 0.5))
    dens = (df["metric"] == "density").to_numpy()
    y[dens] = np.log2((n[dens] + 0.5) / d[dens])
    cnt = (df["metric"] == "count").to_numpy()
    y[cnt] = np.log2(n[cnt] + 0.5)
    vol = (df["metric"] == "volume").to_numpy()
    y[vol] = np.log2(df["value"].to_numpy(float)[vol])
    return y


def qc_table(cfg):
    """Per-sample numbers that should not differ between groups."""
    primary, _ = C.region_names(cfg)
    vols = load_volumes(cfg)
    rows = []
    for s, meta in cfg["samples"].items():
        info = C.read_info(cfg, s)
        cells = load_cells(cfg, s)
        ctx = cells[cells.region == primary]
        total = ctx["n"].sum()
        v = vols[(vols["sample"] == s) & (vols["region"] == primary)].iloc[0]
        ch = with_primary(cfg, pd.read_csv(C.cache_path(cfg, s, "chance")), ["n"])
        ch = ch[ch.region == primary]
        moved, none = ch[ch["shift"] != "none"], ch[ch["shift"] == "none"]

        def rate(d, col):
            return d.loc[d[col] == 1, "n"].sum() / d["n"].sum()

        r = dict(sample=s, group=meta["group"], batch=meta["batch"],
                 ctx_volume_mm3=v.covered_mm3, ctx_coverage=v.covered_mm3 / v.volume_mm3,
                 ctx_MADM_cells=total, ctx_MADM_per_mm3=total / v.covered_mm3,
                 background_pct=100 * info["n_background"] / info["n_cells"],
                 yolo_glia_pct=100 * ctx.loc[ctx.soma == "glia", "n"].sum() / total,
                 GFP_pct=100 * ctx.loc[ctx.color == "GFP", "n"].sum() / total,
                 RFP_pct=100 * ctx.loc[ctx.color == "RFP", "n"].sum() / total,
                 yellow_pct=100 * ctx.loc[ctx.color == "GFP_RFP", "n"].sum() / total,
                 sox9_pct=100 * rate(ctx, "sox9"), sox9_chance_pct=100 * rate(moved, "sox9"),
                 sox9_rule_check_pct=100 * rate(none, "sox9"),
                 **{f"sox9_{k}_{soma}": 100 * rate(d[d.soma == soma], "sox9")
                    for soma in ("neuron", "glia") for k, d in (("pct", ctx), ("chance_pct", moved))},
                 lookup_agreement_pct=100 * info["lookup_agreement"],
                 n_sox9_nuclei=info["n_nuclei"]["Sox9"])
        off = pd.read_csv(C.cache_path(cfg, s, "offsets"))
        for pair, d in off.groupby("pair"):
            name = pair.replace("-", "_")
            r[f"offset_{name}_median_px"] = d["offset_px"].median()
            r[f"offset_{name}_bad_blocks_pct"] = 100 * (d["offset_px"] > cfg["max_offset_px"]).mean()
        if meta["batch"] == "new":
            nuc = pd.read_csv(C.cache_path(cfg, s, "nuclei"))
            r.update({f"olig2_{k}_{soma}": 100 * rate(d[d.soma == soma], "olig2")
                      for soma in ("neuron", "glia") for k, d in (("pct", ctx), ("chance_pct", moved))})
            r.update(olig2_pct=100 * rate(ctx, "olig2"), olig2_chance_pct=100 * rate(moved, "olig2"),
                     n_olig2_nuclei=info["n_nuclei"]["Olig2"],
                     coexp_chance_pct=100 * nuc.approx_pairs_shifted.sum() / nuc.approx_pairs.sum())
        rows.append(r)
    return pd.DataFrame(rows)
