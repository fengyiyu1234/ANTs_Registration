"""Where the astro cells of Isocortex sit: FF vs FW, between and inside the 17 areas.

    python -m stats.tsc_ctx.astro_position --config stats/configs/tsc_isocortex.yaml --out <dir>

Every brain is one value per area, so the number of cells drops out; n = brains.
  share   % of the brain's Isocortex astro cells that lie in the area (tested on sqrt)
  depth   mean relative cortical depth, 0 = pia, 1 = white matter, from the atlas layers
  ap, ml, dv   mean position minus the centre of the area, mm in the atlas
               (+ = posterior / lateral / ventral)
Positions use atlas coordinates so brains of different size are comparable; they are only as
good as the registration. Same numbers for all other MADM cells ("other") show whether a
shift is specific to astro.

Fixed before looking at the results: exact permutation test over all areas for each of the
5 measures; Welch per area, BH over the 17 areas within share and within depth, and over
the 51 area x axis tests for position.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from stats.ontology import Ontology
from stats.tsc_ctx import common as C
from stats.tsc_ctx import models
from stats.tsc_ctx.density_groups import pattern_test

VOX_MM = 0.02
MEASURES = ["share", "depth", "ap", "ml", "dv"]
FAMILY = dict(share="share", depth="depth", ap="position", ml="position", dv="position")


def relative_depth(iso, l1, l6):
    """Distance to the outside of layer 1 / (that + distance to the inside of layer 6)."""
    near = ndimage.generate_binary_structure(3, 1)
    pia = ~iso & ndimage.binary_dilation(l1, near)
    white = ~iso & ndimage.binary_dilation(l6, near)
    a, b = ndimage.distance_transform_edt(~pia), ndimage.distance_transform_edt(~white)
    return (a / np.maximum(a + b, 1e-9)).astype(np.float32)


class Atlas:
    """Annotation of one orientation / crop, indexed [x, y, z] = medial-lateral, AP, DV."""

    def __init__(self, cfg, variant, regions):
        o = "_".join(map(str, variant["orientation"]))
        s = "_".join("full" if v is None else f"{v[0]}-{v[1]}" for v in variant["slicing"])
        pad = variant.get("background_margin_voxels", 20)
        ann = tifffile.imread(C.REPO / "atlas" / "DeMBA" / f"DeMBA_P5_annotation_{o}__{s}__pad{pad}.tif").transpose(2, 1, 0)
        self.ann = ann
        self.flip_z = variant["orientation"][2] < 0           # slices stored ventral first
        ids, inv = np.unique(ann, return_inverse=True)
        ont = Ontology.from_json(cfg["ontology_json"])
        name = [str(ont.names[k]).lower() if k >= 0 else "" for k in ont.order_of_ids(ids.astype(np.int64))]
        code = regions.code(ids)[inv].reshape(ann.shape)
        pick = lambda f: np.array([f(n) for n in name])[inv].reshape(ann.shape) & (code > 0)
        self.depth = relative_depth(code > 0, pick(lambda n: n.endswith("layer 1")), pick(lambda n: "layer 6" in n))
        self.centre = {r: np.argwhere(code == k).mean(0) for k, r in enumerate(regions.names, 1) if (code == k).any()}


def load_cells(cfg, name, regions):
    frames = []
    for f in sorted(glob.glob(os.path.join(C.run_dir(cfg, name), "cell_registration", "*", "cell_registration.csv"))):
        soma, _, sox9, olig2 = C.parse_class(os.path.basename(os.path.dirname(f)))
        d = pd.read_csv(f, header=None, usecols=[6, 7, 8, 9]).set_axis(["x", "y", "z", "id"], axis=1)
        frames.append(d.assign(cls="astro" if C.type_4ch(soma, sox9, olig2) == "astro" else "other"))
    d = pd.concat(frames, ignore_index=True)
    d["code"] = regions.code(d.id)
    return d[d.code > 0].assign(area=lambda t: np.array([""] + regions.names, dtype=object)[t.code])


def measure(cfg):
    regions, atlases, rows = C.Regions(cfg), {}, []
    for name, info in cfg["samples"].items():
        v = C.registration_config(cfg, name)["atlas_variants"]["demba_p5"]
        key = str((v["orientation"], v["slicing"]))
        a = atlases.setdefault(key, None) or atlases.__setitem__(key, Atlas(cfg, v, regions)) or atlases[key]
        d = load_cells(cfg, name, regions)
        i = np.round(d[["x", "y", "z"]].to_numpy()).astype(int)
        if not (a.ann[tuple(i.T)] == d.id.to_numpy()).mean() > 0.99:
            raise ValueError(f"{name}: coordinates do not match the atlas labels")
        d["depth"] = a.depth[tuple(i.T)]
        off = (d[["x", "y", "z"]].to_numpy() - np.array([a.centre[r] for r in d.area])) * VOX_MM
        d["ml"], d["ap"], d["dv"] = off[:, 0], off[:, 1], off[:, 2] * (-1 if a.flip_z else 1)
        d = d[d.area.isin(regions.sub)]
        for cls, c in d.groupby("cls"):
            t = c.groupby("area").agg(n=("id", "size"), depth=("depth", "mean"), ap=("ap", "mean"), ml=("ml", "mean"), dv=("dv", "mean"))
            rows.append(t.assign(share=100 * t.n / t.n.sum(), sample=name, group=info["group"], cls=cls).reset_index())
    return pd.concat(rows, ignore_index=True)


def run_tests(cfg, v):
    samples = list(cfg["samples"])
    g = np.array([cfg["samples"][s]["group"] == cfg["groups"]["case"] for s in samples]).astype(int)
    overall, areas = [], []
    for cls in ("astro", "other"):
        for m in MEASURES:
            w = v[v.cls == cls].pivot(index="sample", columns="area", values=m).reindex(samples)
            w = w.fillna(0) if m == "share" else w
            y = np.sqrt(w) if m == "share" else w
            ok = y.columns[y.notna().all()]
            overall.append(dict(cls=cls, measure=m, p_perm=pattern_test(y[ok].to_numpy(), g)[1], areas=len(ok)))
            for r in ok:
                f = models.fit(y[r].to_numpy(), g)
                loo = models.leave_one_out(y[r].to_numpy(), g)
                areas.append(dict(cls=cls, measure=m, area=r, FW=w[r][g == 0].mean(), FF=w[r][g == 1].mean(),
                                  p=f["p"], p_perm=models.permutation_p(y[r].to_numpy(), g), loo_p_max=loo["loo_p_max"]))
    t = pd.DataFrame(areas)
    t["diff"] = t.FF - t.FW
    t["p_adj"] = t.groupby(["cls", t.measure.map(FAMILY)]).p.transform(models.benjamini_hochberg)
    return pd.DataFrame(overall), t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    v = measure(cfg)
    overall, areas = run_tests(cfg, v)
    for n, t in (("values", v), ("overall", overall), ("areas", areas)):
        t.to_csv(os.path.join(args.out, f"{n}.csv"), index=False)
    print(overall.round(3).to_string())


if __name__ == "__main__":
    main()
