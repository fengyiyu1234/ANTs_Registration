"""Check on the layer difference found by density_groups.py: is it there without atlas layers,
in which cell types, and is it brain size?

    python -m stats.tsc_ctx.density_depth --config stats/configs/density_map.yaml

Exploratory: written after the layer result had been seen, so its p values are not corrected.
Relative density = density / mean density of that brain's Isocortex (layers) or of the lateral
areas (depth), so overall density drops out.
  depth   0 = tissue surface in the real image, 1 = inner border of the cortex. Only the surface
          is free of the atlas; the inner border still comes from the warped labels. Lateral
          areas only: on the medial side the nearest surface is not always the pia.
Writes <output_dir>/groups/layer_check/: layers.csv, depth.csv, *_tests.csv, size.csv, depth.png
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import ndimage

from stats import plot_style as ps
from stats.tsc_ctx import common as C
from stats.tsc_ctx import density_map as D
from stats.tsc_ctx import models

plt = D.plt
LATERAL = ["SS", "MO", "VIS", "PTLp", "AUD"]
BINS = np.linspace(0, 1, 11)


def relative_depth(s):
    lab, _ = ndimage.label(~np.pad(s.tissue, 1))        # background joined to the volume border, not holes
    outer = ndimage.distance_transform_edt(lab != lab[0, 0, 0])[1:-1, 1:-1, 1:-1]
    inner = ndimage.distance_transform_edt(~(s.tissue & (s.areas.layer[s.leaf_index] == "") & (s.area > 0)))
    return outer / (outer + inner)


def measure(cfg):
    layers, depth = [], []
    for name, v in cfg["samples"].items():
        s = D.Sample(cfg, name)
        layer = s.areas.layer[s.leaf_index]
        iso = s.plate & (layer != "")
        lateral = iso & np.isin(np.array(s.areas.names, dtype=object)[s.area], LATERAL)
        b = np.clip(np.digitize(relative_depth(s)[lateral], BINS) - 1, 0, len(BINS) - 2)
        for cls in ["all"] + list(C.TYPES_4CH):
            c = s.counts(cls)
            for k in sorted(set(layer[iso])):
                m = iso & (layer == k)
                layers.append(dict(sample=name, group=v["group"], cls=cls, layer=k, n=int(c[m].sum()),
                                   volume_mm3=m.sum() * s.voxel_mm3))
            n, vol = np.bincount(b, c[lateral], len(BINS) - 1), np.bincount(b, minlength=len(BINS) - 1) * s.voxel_mm3
            depth += [dict(sample=name, group=v["group"], cls=cls, depth=round((BINS[i] + BINS[i + 1]) / 2, 3), n=int(n[i]),
                           volume_mm3=vol[i]) for i in range(len(n))]
    out = []
    for t in (pd.DataFrame(layers), pd.DataFrame(depth)):
        total = t.groupby(["sample", "cls"])[["n", "volume_mm3"]].transform("sum")
        out.append(t.assign(density=t.n / t.volume_mm3, relative=t.n / t.volume_mm3 / (total.n / total.volume_mm3)))
    return out


def tests(cfg, t, by):
    rows = []
    for key, d in t.groupby(["cls", by], sort=False):
        if (d.n == 0).any():
            continue
        g = (d.group == cfg["groups"]["case"]).to_numpy().astype(int)
        for metric in ("relative", "density"):
            y = np.log2(d[metric].to_numpy())
            f = models.fit(y, g)
            rows.append({"cls": key[0], by: key[1], "metric": metric, "ratio": 2 ** f["effect"], "ratio_lo": 2 ** f["ci_lo"],
                         "ratio_hi": 2 ** f["ci_hi"], "p_uncorrected": f["p"], "p_perm": models.permutation_p(y, g),
                         "min_cells": int(d.n.min())})
    return pd.DataFrame(rows)


def size(layers):
    """log2 (L2/3 / L6) next to the Isocortex volume of each brain."""
    d = layers[layers.cls == "all"]
    p = np.log2(d.pivot(index=["group", "sample"], columns="layer", values="density"))
    return pd.DataFrame(dict(log2_L23_over_L6=p["L2/3"] - p["L6"],
                             isocortex_mm3=d.groupby(["group", "sample"]).volume_mm3.sum())).sort_values("isocortex_mm3")


def depth_figure(cfg, t, path):
    classes = [("all", D.TITLES["all"]), ("non_glia", C.TYPE_LABELS["non_glia"]), ("astro", C.TYPE_LABELS["astro"])]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True, layout="constrained")
    for ax, (cls, title) in zip(axes, classes):
        for key, group in (("a", cfg["groups"]["control"]), ("b", cfg["groups"]["case"])):
            p = t[(t.cls == cls) & (t.group == group)].pivot(index="depth", columns="sample", values="relative")
            ax.plot(p, p.index, color=ps.GROUP_COLORS[key], lw=0.8, alpha=0.4)
            ax.plot(p.mean(axis=1), p.index, color=ps.GROUP_COLORS[key], lw=2.4, label=group)
        ax.set_title(title)
        ax.set_xlabel("Density / mean")
        ax.grid(axis="x")
    axes[0].set_ylim(1, 0)
    axes[0].set_ylabel("Relative cortical depth (0 = tissue surface)")
    axes[0].legend(loc="lower left")
    fig.suptitle(f"Lateral areas ({', '.join(LATERAL)}); thick = group mean, thin = one brain", fontsize=11)
    ps.savefig(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = C.load_config(ap.parse_args().config)
    ps.apply_rcparams()
    out = os.path.join(cfg["output_dir"], "groups", "layer_check")
    os.makedirs(out, exist_ok=True)
    layers, depth = measure(cfg)
    for name, t in (("layers", layers), ("depth", depth), ("layers_tests", tests(cfg, layers, "layer")),
                    ("depth_tests", tests(cfg, depth, "depth")), ("size", size(layers).reset_index())):
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    depth_figure(cfg, depth, os.path.join(out, "depth.png"))


if __name__ == "__main__":
    main()
