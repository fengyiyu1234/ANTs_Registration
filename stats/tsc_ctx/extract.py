"""Step 1: one sample -> small count tables under <output_dir>/cache/.

    python -m stats.tsc_ctx.extract --config stats/configs/tsc_ctx.yaml --sample TSC_FF6

Reads the registration run (cell_registration, labels_in_sample, brain_mask)
and the detector results behind it (colocalization sources, 3D TF tracks).
Knows nothing about groups; the comparison is run_stats.py.

Writes, per sample:
  <s>_cells.csv    MADM cells by region x soma x colour x Sox9 x Olig2
  <s>_chance.csv   same cells, with Sox9/Olig2 re-matched to nuclei shifted 26 um
  <s>_nuclei.csv   Sox9 / Olig2 nuclei by region (4-channel samples only)
  <s>_volumes.csv  region volumes
  <s>_info.json    QC numbers and what was read
"""
import argparse
import glob
import json
import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from stats.region_volumes import _mask_on_reference_grid, find_run_volumes
from stats.tsc_ctx import common as C

VERSION = 1


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class LabelGrid:
    """Region code at a raw detector coordinate, through labels_in_sample."""

    def __init__(self, cfg, sample, regions, reg_cfg):
        labels, mask = find_run_volumes(C.run_dir(cfg, sample))
        img = nib.load(labels)
        ids, inverse = np.unique(np.asarray(img.dataobj), return_inverse=True)
        self.code = regions.code(ids)[inverse].reshape(img.shape)
        self.inside = (ids > 0)[inverse].reshape(img.shape)
        self.zoom = np.asarray(img.header.get_zooms()[:3], dtype=float)
        if mask is None:
            raise FileNotFoundError(f"{sample}: no brain mask")
        self.mask, _ = _mask_on_reference_grid(mask, img)
        self.px_um = np.asarray(reg_cfg["cells"]["voxel_size_um"], dtype=float)
        self.offset = np.asarray(reg_cfg["cells"].get("offset_px") or [0, 0, 0], dtype=float)
        self.reposition = reg_cfg["sample"].get("reposition_plan")

    def at_index(self, idx):
        idx = np.round(idx).astype(int)
        ok = np.all((idx >= 0) & (idx < self.code.shape), axis=1)
        out = np.zeros(len(idx), dtype=np.int8)
        i = idx[ok]
        out[ok] = self.code[i[:, 0], i[:, 1], i[:, 2]]
        return out

    def at_raw(self, xyz):
        if self.reposition:
            raise ValueError("sample was repositioned; raw coordinates cannot be looked up directly")
        return self.at_index((xyz + self.offset) * self.px_um / self.zoom)


def region_volume_table(grid, regions):
    vox = float(np.prod(grid.zoom)) * 1e-9
    rows = []
    for k, name in enumerate(regions.names, start=1):
        inside = grid.code == k
        rows.append(dict(region=name, volume_mm3=inside.sum() * vox,
                         covered_mm3=(inside & grid.mask).sum() * vox))
    return pd.DataFrame(rows)


def load_madm_cells(cfg, sample, regions, centroids_dir):
    """One row per MADM cell: coloc_id, region code, class parts, fine-grid index."""
    frames = []
    for folder in sorted(glob.glob(os.path.join(C.run_dir(cfg, sample), "cell_registration", "*"))):
        name = os.path.basename(folder)
        soma, color, sox9, olig2 = C.parse_class(name)
        reg = pd.read_csv(os.path.join(folder, "cell_registration.csv"), header=None,
                          usecols=[0, 1, 2, 3, 4, 5, 9])
        src = pd.read_csv(os.path.join(centroids_dir, f"ob_{name}.csv"),
                          usecols=["cx", "cy", "z", "coloc_id"])
        # cell_registration keeps the source row order, so coloc_id joins by position.
        if len(reg) != len(src) or not np.allclose(reg[[0, 1, 2]].to_numpy(float),
                                                   src[["cx", "cy", "z"]].to_numpy(float), atol=1e-3):
            raise ValueError(f"{sample}/{name}: cell_registration does not match its centroid csv "
                             "(detection re-run after registration?)")
        frames.append(pd.DataFrame(dict(
            coloc_id=src["coloc_id"], soma=soma, color=color, sox9=sox9, olig2=olig2,
            x=reg[0], y=reg[1], z=reg[2], xr=reg[3], yr=reg[4], zr=reg[5], region_id=reg[9].astype(np.int64),
            code=regions.code(reg[9]))))
    cells = pd.concat(frames, ignore_index=True)
    if cells.coloc_id.duplicated().any():
        raise ValueError(f"{sample}: duplicated coloc_id, classes are not mutually exclusive")
    return cells


def load_tracks(result_dir, channel):
    """-> (track_id array, float array x1,y1,x2,y2,z_min,z_max)."""
    cols = ["x1", "y1", "x2", "y2", "z_min", "z_max"]
    df = pd.read_csv(os.path.join(result_dir, "6_3d_global", f"{channel}_3d_tracked.csv"),
                     usecols=cols + ["track_id"])
    return df["track_id"].to_numpy(dtype=object), df[cols].to_numpy(dtype=float)


def positive_cells(gate_box, gate_cell, gate_n, gate_z, tracks, tree, shift, ratio):
    """Boolean per cell: is there one nucleus, moved by `shift` px, that passes
    the detector's containment rule for every soma channel of that cell?

    Same rule as brain_detector stitcher.annotate_soma_with_tf_containment, minus
    two refinements that do not matter for a rate: one-nucleus-one-cell ties, and
    the z range shared between Sox9 and Olig2 of one nucleus."""
    centre = (gate_box[:, :2] + gate_box[:, 2:]) / 2
    radius = np.maximum(np.hypot(gate_box[:, 2] - gate_box[:, 0],
                                 gate_box[:, 3] - gate_box[:, 1]) / 2, 1.0)
    n_cells = len(gate_n)
    out = np.zeros(n_cells, dtype=bool)
    step = 50000
    for lo in range(0, len(gate_box), step):
        # keep the gates of one cell in the same chunk (gates are sorted by cell)
        sel = np.arange(lo, min(lo + step, len(gate_box)))
        if lo > 0 and gate_cell[lo] == gate_cell[lo - 1]:
            sel = sel[1:]
        if len(sel) == 0:
            continue
        hi = sel[-1] + 1
        if hi < len(gate_box) and gate_cell[hi] == gate_cell[hi - 1]:
            sel = np.append(sel, hi)
        hits = tree.query_ball_point(centre[sel] - shift, ratio * radius[sel], workers=-1)
        counts = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        if counts.sum() == 0:
            continue
        g = np.repeat(sel, counts)
        t = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if h])
        box = tracks[t, :4] + np.tile(shift, 2)
        mid = (tracks[t, 4] + tracks[t, 5]) / 2
        z = gate_z[gate_cell[g]]
        ok = ((gate_box[g, 0] <= box[:, 0]) & (box[:, 2] <= gate_box[g, 2])
              & (gate_box[g, 1] <= box[:, 1]) & (box[:, 3] <= gate_box[g, 3])
              & (z[:, 0] - 0.5 <= mid) & (mid <= z[:, 1] + 0.5))
        d2 = (((box[:, :2] + box[:, 2:]) / 2 - centre[g]) ** 2).sum(axis=1) + (mid - z.mean(axis=1)) ** 2
        ok &= d2 <= (ratio * radius[g]) ** 2
        g, t = g[ok], t[ok]
        pair = gate_cell[g].astype(np.int64) * len(tracks) + t
        uniq, n = np.unique(pair, return_counts=True)
        cell = uniq // len(tracks)
        out[cell[n >= gate_n[cell]]] = True
    return out


def chance_table(cfg, sample, cells, result_dir, tf_tracks):
    """Counts of cells by region x soma x colour x (Sox9, Olig2) after matching to
    shifted nuclei; shift 'none' repeats the real match as a check on the rule."""
    src = pd.read_csv(os.path.join(result_dir, "7_colocalization", "coloc_source_3d.csv"),
                      usecols=["coloc_id", "channel", "x1_3d", "y1_3d", "x2_3d", "y2_3d",
                               "z_min", "z_max"])
    src = src[src["channel"].isin(["GFP", "RFP"])]
    use = cells[cells["code"] > 0].reset_index(drop=True)
    index = pd.Series(np.arange(len(use)), index=use["coloc_id"])
    src = src[src["coloc_id"].isin(index.index)].copy()
    src["cell"] = index.loc[src["coloc_id"]].to_numpy()
    src = src.sort_values("cell", kind="stable")
    gate_cell = src["cell"].to_numpy()
    gate_n = np.bincount(gate_cell, minlength=len(use))
    if (gate_n == 0).any():
        raise ValueError(f"{sample}: {(gate_n == 0).sum()} cells have no soma source box")
    gate_z = src.groupby("cell").agg(a=("z_min", "min"), b=("z_max", "max")).to_numpy(float)
    gate_box = src[["x1_3d", "y1_3d", "x2_3d", "y2_3d"]].to_numpy(float)

    d = float(cfg["chance_shift_px"])
    shifts = {"none": (0, 0), "+x": (d, 0), "-x": (-d, 0), "+y": (0, d), "-y": (0, -d)}
    rows = []
    trees = {ch: cKDTree((t[:, :2] + t[:, 2:4]) / 2) for ch, t in tf_tracks.items()}
    for name, shift in shifts.items():
        pos = {}
        for ch in ("Sox9", "Olig2"):
            pos[ch] = (positive_cells(gate_box, gate_cell, gate_n, gate_z, tf_tracks[ch], trees[ch],
                                      np.array(shift, float), cfg["max_center_dist_ratio"])
                       if ch in tf_tracks else np.zeros(len(use), dtype=bool))
        t = use[["code", "soma", "color"]].copy()
        t["sox9"], t["olig2"] = pos["Sox9"].astype(int), pos["Olig2"].astype(int)
        t = t.groupby(["code", "soma", "color", "sox9", "olig2"]).size().rename("n").reset_index()
        t.insert(0, "shift", name)
        rows.append(t)
        log(f"  chance shift {name}: Sox9+ {pos['Sox9'].mean():.3f}  Olig2+ {pos['Olig2'].mean():.3f}")
    return pd.concat(rows, ignore_index=True)


def nucleus_pairs(result_dir):
    """Sox9/Olig2 track ids the detector paired as one nucleus (Stage 4)."""
    a, b = [], []
    with open(os.path.join(result_dir, "7_colocalization", "coloc_decisions.csv"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("tf_nucleus,"):
                _, channel, one, other, _ = line.split(",", 4)
                if channel != "Sox9":
                    one, other = other, one
                a.append(one)
                b.append(other)
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("Sox9/Olig2 nucleus pairs are not one-to-one")
    return a, b


def paired_fraction(sox9, olig2, iomin_min, shift):
    """Boolean per Sox9 nucleus: an Olig2 nucleus, moved by `shift`, overlaps it
    (box IoMin, z ranges touching). Approximates the Stage 4 pairing rule."""
    centre = (sox9[:, :2] + sox9[:, 2:4]) / 2
    o = olig2[:, :4] + np.tile(shift, 2)
    tree = cKDTree((o[:, :2] + o[:, 2:]) / 2)
    out = np.zeros(len(sox9), dtype=bool)
    step = 100000
    for lo in range(0, len(sox9), step):
        hits = tree.query_ball_point(centre[lo:lo + step], 16.0, workers=-1)
        counts = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        if counts.sum() == 0:
            continue
        i = np.repeat(np.arange(lo, lo + len(hits)), counts)
        j = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if h])
        ok = (sox9[i, 4] <= olig2[j, 5]) & (olig2[j, 4] <= sox9[i, 5])
        i, j = i[ok], j[ok]
        a, b = sox9[i, :4], o[j]
        w = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
        h = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
        small = np.minimum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]),
                           (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        out[i[(w > 0) & (h > 0) & (w * h >= iomin_min * small)]] = True
    return out


def nuclei_table(cfg, grid, regions, result_dir, ids, tracks):
    """Sox9-only / Olig2-only / co-expressing nuclei per region, plus how much
    pairing is left when Olig2 is moved 26 um."""
    def codes(t):
        return grid.at_raw(np.column_stack([(t[:, 0] + t[:, 2]) / 2, (t[:, 1] + t[:, 3]) / 2,
                                            (t[:, 4] + t[:, 5]) / 2]))

    code = {ch: codes(t) for ch, t in tracks.items()}
    a, b = nucleus_pairs(result_dir)
    paired = {"Sox9": pd.Series(ids["Sox9"]).isin(set(a)).to_numpy(),
              "Olig2": pd.Series(ids["Olig2"]).isin(set(b)).to_numpy()}
    if paired["Sox9"].sum() != len(a) or paired["Olig2"].sum() != len(b):
        raise ValueError("paired track ids missing from the 3D tables")
    # A co-expressing nucleus is counted once, where its Sox9 half is.
    s_in = code["Sox9"] > 0
    d = float(cfg["chance_shift_px"])
    s = tracks["Sox9"][s_in]
    real = paired_fraction(s, tracks["Olig2"], cfg["nucleus_iomin"], np.zeros(2))
    moved = [paired_fraction(s, tracks["Olig2"], cfg["nucleus_iomin"], np.array(v))
             for v in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d))]
    s_code = code["Sox9"][s_in]
    rows = []
    for k, name in enumerate(regions.names, start=1):
        m = s_code == k
        rows.append(dict(
            region=name,
            Sox9_only=int(((code["Sox9"] == k) & ~paired["Sox9"]).sum()),
            Olig2_only=int(((code["Olig2"] == k) & ~paired["Olig2"]).sum()),
            Sox9_Olig2=int(((code["Sox9"] == k) & paired["Sox9"]).sum()),
            approx_pairs=int(real[m].sum()),
            approx_pairs_shifted=float(np.mean([x[m].sum() for x in moved]))))
    return pd.DataFrame(rows)


def signature(cfg, sample, centroids_dir):
    """Changes when the registration or the detection behind the cache changes."""
    labels, _ = find_run_volumes(C.run_dir(cfg, sample))
    files = [labels] + sorted(glob.glob(os.path.join(C.run_dir(cfg, sample), "cell_registration", "*",
                                                     "cell_registration.csv")))
    files += sorted(glob.glob(os.path.join(centroids_dir, "*.csv")))
    return {"version": VERSION,
            "settings": {k: cfg[k] for k in ("regions", "exclude_ids", "chance_shift_px",
                                             "max_center_dist_ratio", "nucleus_iomin")},
            "files": [[os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f),
                       os.path.getsize(f), int(os.path.getmtime(f))] for f in files]}


def extract(cfg, sample, force=False):
    reg_cfg = C.registration_config(cfg, sample)
    centroids = C.to_local(reg_cfg["cells"]["cell_centroids_dir"])
    result_dir = os.path.dirname(os.path.dirname(centroids))
    sig = signature(cfg, sample, centroids)
    if not force and os.path.exists(C.info_path(cfg, sample)):
        if C.read_info(cfg, sample)["signature"] == sig:
            log(f"{sample}: cache is current")
            return
    os.makedirs(os.path.join(cfg["output_dir"], "cache"), exist_ok=True)
    # Removed first and written last, so a killed run never leaves a valid cache.
    if os.path.exists(C.info_path(cfg, sample)):
        os.remove(C.info_path(cfg, sample))

    regions = C.Regions(cfg)
    grid = LabelGrid(cfg, sample, regions, reg_cfg)
    volumes = region_volume_table(grid, regions)
    volumes.to_csv(C.cache_path(cfg, sample, "volumes"), index=False)

    cells = load_madm_cells(cfg, sample, regions, centroids)
    log(f"{sample}: {len(cells)} MADM cells, {(cells.code > 0).sum()} in {regions.primary}")
    grid_code = grid.at_index(cells[["xr", "yr", "zr"]].to_numpy(float))
    in_ctx = cells["code"].to_numpy() > 0
    agree = float((grid_code[in_ctx] == cells["code"].to_numpy()[in_ctx]).mean())
    log(f"{sample}: label-volume lookup agrees with cell_registration for {agree:.2%} of cells")

    named = cells.assign(region=np.array([""] + regions.names, dtype=object)[cells["code"]])
    counts = (named[named.code > 0].groupby(["region", "soma", "color", "sox9", "olig2"]).size()
              .rename("n").reset_index())
    counts.to_csv(C.cache_path(cfg, sample, "cells"), index=False)

    four = cfg["samples"][sample]["batch"] == "new"
    ids, tracks = {}, {}
    for ch in ("Sox9", "Olig2") if four else ("Sox9",):
        ids[ch], tracks[ch] = load_tracks(result_dir, ch)
        log(f"{sample}: {len(ids[ch])} {ch} nuclei")
    chance = chance_table(cfg, sample, cells, result_dir, tracks)
    chance["region"] = np.array([""] + regions.names, dtype=object)[chance["code"]]
    chance.drop(columns="code").to_csv(C.cache_path(cfg, sample, "chance"), index=False)

    if four:
        nuc = nuclei_table(cfg, grid, regions, result_dir, ids, tracks)
        nuc.to_csv(C.cache_path(cfg, sample, "nuclei"), index=False)
        log(f"{sample}: nuclei\n{nuc.to_string(index=False)}")

    info = dict(sample=sample, signature=sig, result_dir=result_dir,
                n_cells=len(cells), n_background=int((cells.region_id <= 0).sum()),
                n_ctx=int(in_ctx.sum()), lookup_agreement=agree,
                n_nuclei={ch: len(v) for ch, v in ids.items()},
                brain_mask_mm3=float(grid.mask.sum() * np.prod(grid.zoom) * 1e-9),
                tissue_labelled=float((grid.inside & grid.mask).sum() / grid.mask.sum()))
    with open(C.info_path(cfg, sample), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    log(f"{sample}: done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", nargs="+", help="default: every sample in the config")
    ap.add_argument("--index", type=int, help="run only the N-th sample (Slurm array)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    names = args.sample or list(cfg["samples"])
    if args.index is not None:
        names = [names[args.index]]
    for s in names:
        extract(cfg, s, force=args.force)


if __name__ == "__main__":
    main()
