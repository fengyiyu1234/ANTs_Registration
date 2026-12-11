"""QC: residual shift between channels, measured block by block.

    python -m stats.tsc_ctx.channel_offset --config stats/configs/tsc_ctx.yaml --sample TSC_FF8

The detector aligns channels with one shift per tile. If a tile is tilted between
channels, part of its depth stays off by several px, and co-expression (box IoMin
>= 0.7 on ~10 um nuclei) or Sox9/Olig2 positivity is missed there. This measures it:
in each ~1.1 mm x 1.1 mm x 1.2 mm block inside the cortical plate, the xy displacement
between the two channels' objects is histogrammed; aligned channels peak at zero.

  Sox9-Olig2   Sox9 nuclei -> Olig2 nuclei   (4-channel samples)
  soma-Sox9    YOLO-glia MADM cells -> Sox9 nuclei

Writes cache/<sample>_offsets.csv, read by run_stats.py.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from stats.tsc_ctx import common as C
from stats.tsc_ctx import extract

BLOCK_PX, BLOCK_Z = 1740, 150
SEARCH_PX, BIN_PX = 40, 2
Z_WEIGHT = 40                   # one layer apart counts as this many px, so only nearby layers pair
MAX_OBJECTS = 6000
PAIRS = {"Sox9-Olig2": dict(min_objects=3000, smooth=1.0),
         "soma-Sox9": dict(min_objects=300, smooth=2.0)}


def block_offsets(a, b, min_objects, smooth):
    """a, b: (n, 3) raw coordinates. -> one row per block with enough of `a`."""
    scale = np.array([1.0, 1.0, Z_WEIGHT])
    tree = cKDTree(b * scale)
    block = np.floor(a / [BLOCK_PX, BLOCK_PX, BLOCK_Z]).astype(int)
    rng = np.random.default_rng(0)
    edges = np.arange(-SEARCH_PX, SEARCH_PX + BIN_PX, BIN_PX)
    centre = (edges[:-1] + edges[1:]) / 2
    rows = []
    blocks, inverse = np.unique(block, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for k, (bx, by, bz) in enumerate(blocks):
        i = np.flatnonzero(inverse == k)
        if len(i) < min_objects:
            continue
        if len(i) > MAX_OBJECTS:
            i = rng.choice(i, MAX_OBJECTS, replace=False)
        hits = tree.query_ball_point(a[i] * scale, SEARCH_PX + 5)
        n = [len(h) for h in hits]
        if sum(n) == 0:
            continue
        j = np.concatenate([np.asarray(h, dtype=int) for h in hits if h])
        d = b[j] - a[np.repeat(i, n)]
        hist = gaussian_filter(np.histogram2d(d[:, 0], d[:, 1], bins=[edges, edges])[0], smooth)
        ix, iy = np.unravel_index(hist.argmax(), hist.shape)
        background = np.median(hist)
        rows.append(dict(bx=bx, by=by, bz=bz, n=len(i), dx=centre[ix], dy=centre[iy],
                         offset_px=float(np.hypot(centre[ix], centre[iy])),
                         peak_over_background=float(hist.max() / background) if background > 0 else np.inf))
    return pd.DataFrame(rows, columns=["bx", "by", "bz", "n", "dx", "dy", "offset_px", "peak_over_background"])


def run(cfg, sample):
    reg_cfg = C.registration_config(cfg, sample)
    centroids = C.to_local(reg_cfg["cells"]["cell_centroids_dir"])
    result_dir = os.path.dirname(os.path.dirname(centroids))
    regions = C.Regions(cfg)

    def points(channel):
        _, t = extract.load_tracks(result_dir, channel)
        return np.column_stack([(t[:, 0] + t[:, 2]) / 2, (t[:, 1] + t[:, 3]) / 2, (t[:, 4] + t[:, 5]) / 2])

    sox9 = points("Sox9")
    cells = extract.load_madm_cells(cfg, sample, regions, centroids)
    glia = cells[(cells["code"] > 0) & (cells["soma"] == "glia")]
    out = [block_offsets(glia[["x", "y", "z"]].to_numpy(float), sox9, **PAIRS["soma-Sox9"])
           .assign(pair="soma-Sox9")]
    if cfg["samples"][sample]["batch"] == "new":
        grid = extract.LabelGrid(cfg, sample, regions, reg_cfg)
        out.append(block_offsets(sox9[grid.at_raw(sox9) > 0], points("Olig2"), **PAIRS["Sox9-Olig2"])
                   .assign(pair="Sox9-Olig2"))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(C.cache_path(cfg, sample, "offsets"), index=False)
    for pair, d in df.groupby("pair"):
        extract.log(f"{sample} {pair}: {len(d)} blocks, {(d.offset_px > cfg['max_offset_px']).mean():.0%} off by "
                    f"more than {cfg['max_offset_px']} px, median peak/background {d.peak_over_background.median():.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", nargs="+")
    ap.add_argument("--index", type=int, help="run only the N-th sample (Slurm array)")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    names = args.sample or list(cfg["samples"])
    if args.index is not None:
        names = [names[args.index]]
    for s in names:
        run(cfg, s)


if __name__ == "__main__":
    main()
