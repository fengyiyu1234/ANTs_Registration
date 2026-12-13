"""Local cell density in the real image, independent of region borders.

    python -m stats.tsc_ctx.density_map --config stats/configs/density_map.yaml --sample TSC_FF9

The unit volume is a 3D Gaussian placed at every 20 um voxel of the SAMPLE image, so it
has the same physical size everywhere and the atlas has no part in the density. Only
afterwards is each voxel named, from the atlas labels warped onto that image
(labels_in_sample). A registration error can therefore misname a hotspot, not create one.

Two maps per cell class and sigma:
  density   cells per mm3 of tissue: smoothed cells / smoothed tissue. Tissue is the brain
            mask without its dark voxels (background inside the mask, ventricles, tears).
  ratio     density / density expected if the cells of each area were spread evenly
            over it. Finds unevenness inside an area, layers included. Plate only.
Hotspots are the top `hotspot_top` of the cortical plate by volume, so there always are
some. Whether one is more than counting noise is `above_chance`: its peak z beats the
highest z anywhere in the plate in 95% of random placements of the cells inside their areas.
That rules out counting noise only: a single MADM clone also passes.

Writes <output_dir>/<sample>/: hotspots.csv, areas.csv, info.json, maps/*.nii.gz, figures/.
"""
import argparse
import json
import os
import re

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy import ndimage

from stats import plot_style as ps
from stats.ontology import Ontology
from stats.tsc_ctx import common as C
from stats.tsc_ctx import extract, figures

plt = figures.plt
log = extract.log
TITLES = {"all": "All MADM cells", "astro": C.TYPE_LABELS["astro"]}


def smooth(volume, sigma_vox):
    return ndimage.gaussian_filter(volume.astype(np.float32), sigma_vox, mode="constant", truncate=3)


def count_grid(idx, shape):
    return np.bincount(np.ravel_multi_index(idx.T, shape), minlength=np.prod(shape)).reshape(shape)


def tissue_mask(image, mask):
    """The brain mask is an envelope that also holds black background; cut it at the
    Otsu threshold of the log intensity. -> (tissue, threshold)"""
    v = np.log(np.maximum(ndimage.gaussian_filter(image, 1), 1.0))
    hist, edges = np.histogram(v[mask], bins=256)
    mid = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist)[:-1].astype(float)
    m = np.cumsum(hist * mid)
    between = (m[-1] * w / hist.sum() - m[:-1]) ** 2 / np.maximum(w * (hist.sum() - w), 1)
    cut = edges[1:-1][between.argmax()]
    return mask & (v > cut), float(np.exp(cut))


def tile_edges(positions, x, y, mode, tile=2048, patch=512, step=384, margin=16):
    """Bool array len(x) x len(y): raw pixel columns / rows to leave out.

    The soma detector starts a last patch at 1920 px that is only 128 px wide, and finds
    2-8x as many somas there (2026-12-12). `strip` leaves out those last 128 px of every tile
    (plus `margin`), `overlap` also everything that more than one tile covers."""
    start = (tile - 1) // step * step - margin
    if start + margin + patch <= tile:
        raise ValueError("no narrow patch with these settings")
    out, cover = np.zeros((len(x), len(y)), bool), np.zeros((len(x), len(y)), int)
    for x0, y0 in positions:
        u, v = np.asarray(x) - x0, np.asarray(y) - y0
        in_u, in_v = (u >= 0) & (u < tile), (v >= 0) & (v < tile)
        inside = np.outer(in_u, in_v)
        cover += inside
        out |= inside & ((u >= start)[:, None] | (v >= start)[None, :])
    if mode == "strip":
        return out
    if mode == "overlap":
        return out | (cover > 1)
    raise ValueError(f"tile_edges: {mode!r}, expected keep, strip or overlap")


def excluded_columns(s, cells, centroids_dir, mode):
    """tile_edges on the x-y plane of the sample grid."""
    path = os.path.join(centroids_dir, "..", "..", "5_2d_global", "GFP_global_manifest.json")
    with open(path, encoding="utf-8") as f:
        geometry = json.load(f)["input_signature"]["geometry"]
    raw = []
    for a, n in (("x", s.shape[0]), ("y", s.shape[1])):
        k, b = np.polyfit(cells[a], cells[a + "r"], 1)          # raw px -> grid index, offsets included
        if np.abs(k * cells[a] + b - cells[a + "r"]).max() > 0.05:
            raise ValueError(f"{s.name}: raw and grid coordinates are not linearly related")
        raw.append((np.arange(n) - b) / k)
    return tile_edges([p[1][:2] for p in geometry["positions"]], *raw, mode, tile=geometry["tile_size"])


class Areas:
    """Groups atlas ids into areas: the children of Isocortex, OLF and HPF (SS, VIS, PIR,
    HIP, ...), and the level-4 ancestor elsewhere. Code 0 = tissue without a label."""

    def __init__(self, cfg, ids):
        ont = Ontology.from_json(cfg["ontology_json"])
        order = ont.order_of_ids(ids)
        if ((order < 0) & (ids > 0)).any():
            raise ValueError(f"ids missing from the ontology: {ids[(order < 0) & (ids > 0)]}")
        stop = set(ont.order_of_ids(list(cfg["regions"]["sub"].values())).tolist())

        def area(o):
            chain = [o]
            while ont.parent_order[chain[-1]] >= 0:
                chain.append(ont.parent_order[chain[-1]])
            for child, parent in zip(chain, chain[1:]):
                if parent in stop:
                    return child
            return next(x for x in chain if ont.levels[x] <= 4)

        acr = ["unlabelled" if o < 0 else str(ont.acronyms[area(o)]) for o in order]
        self.names = ["unlabelled"] + sorted(set(acr) - {"unlabelled"})
        self.code = np.array([self.names.index(a) for a in acr])
        self.leaf = np.array(["unlabelled" if o < 0 else str(ont.acronyms[o]) for o in order], dtype=object)
        layer = [re.search(r"layer ([\d/]+)", "" if o < 0 else ont.names[o], re.I) for o in order]
        iso = set(ont.descendants_of([315]))
        self.layer = np.array(["L" + m.group(1) if m and o in iso else "" for m, o in zip(layer, order)], dtype=object)


def composition(values, top=4):
    """'SS 62%, MO 30%' """
    names, n = np.unique(values[values != ""].astype(str), return_counts=True)
    order = np.argsort(-n)[:top]
    return ", ".join(f"{names[i]} {n[i] / len(values):.0%}" for i in order if n[i] / len(values) >= 0.005)


class Sample:
    def __init__(self, cfg, name):
        self.cfg, self.name = cfg, name
        self.reg_cfg = C.registration_config(cfg, name)
        regions = C.Regions(cfg)
        grid = extract.LabelGrid(cfg, name, regions, self.reg_cfg)
        self.shape, self.zoom = grid.mask.shape, grid.zoom
        if not np.allclose(self.zoom, self.zoom[0]):
            raise ValueError(f"{name}: voxels are not isotropic")
        self.voxel_mm3 = float(np.prod(self.zoom)) * 1e-9
        labels, _ = extract.find_run_volumes(C.run_dir(cfg, name))
        img = nib.load(labels)
        self.affine = img.affine
        self.image = real_image(self)
        self.mask, self.image_cut = tissue_mask(self.image, grid.mask)
        centroids = C.to_local(self.reg_cfg["cells"]["cell_centroids_dir"])
        cells = extract.load_madm_cells(cfg, name, regions, centroids)
        self.tissue = self.mask                  # before any strips are left out
        mode = cfg.get("tile_edges", "keep")
        if mode != "keep":
            self.mask = self.mask & ~excluded_columns(self, cells, centroids, mode)[:, :, None]
        self.plate = (grid.code > 0) & self.mask
        self.plate_dark = 1 - self.plate.sum() / ((grid.code > 0) & grid.mask).sum()
        ids, inverse = np.unique(np.asarray(img.dataobj), return_inverse=True)
        self.areas = Areas(cfg, ids.astype(np.int64))
        self.leaf_index = inverse.reshape(self.shape)
        self.area = self.areas.code[self.leaf_index]

        cells["cls"] = [C.type_4ch(a, b, c) for a, b, c in zip(cells.soma, cells.sox9, cells.olig2)]
        idx = np.round(cells[["xr", "yr", "zr"]].to_numpy(float)).astype(int)
        ok = np.all((idx >= 0) & (idx < self.shape), axis=1)
        ok[ok] = self.mask[tuple(idx[ok].T)]
        self.n_cells, self.n_outside = len(cells), int((~ok).sum())
        self.cells, self.idx = cells[ok].reset_index(drop=True), idx[ok]
        log(f"{name}: {len(cells)} cells, {self.n_outside} outside the tissue or in a left-out strip (not used), "
            f"plate {self.plate.sum() * self.voxel_mm3:.2f} mm3 after removing {self.plate_dark:.1%} dark or left-out voxels")

    def counts(self, cls):
        sel = np.ones(len(self.cells), bool) if cls == "all" else (self.cells["cls"] == cls).to_numpy()
        return count_grid(self.idx[sel], self.shape)


def local_density(s, counts, sigma_um):
    """Cells per mm3 of tissue around every voxel; 0 outside the tissue."""
    sig = sigma_um / s.zoom[0]
    per_mm3 = np.where(s.mask, 1 / np.maximum(smooth(s.mask, sig), 1e-6) / s.voxel_mm3, 0)
    return smooth(counts, sig) * per_mm3


def analyse(s, cls, sigma_um, rng):
    """-> dict with the two maps, the hotspot labels and their table."""
    cfg = s.cfg
    sig = sigma_um / s.zoom[0]
    counts = s.counts(cls)
    density = local_density(s, counts, sigma_um)
    unit_mm3 = 8 * np.pi ** 1.5 * (sigma_um * 1e-3) ** 3      # volume that averages as many cells

    # Plate only: what each area would look like with its cells spread evenly over it.
    plate = s.plate
    n_area = np.bincount(s.area[plate], weights=counts[plate], minlength=len(s.areas.names)).astype(int)
    v_area = np.bincount(s.area[plate], minlength=len(s.areas.names))
    rate = n_area / np.maximum(v_area, 1)
    expected = np.maximum(smooth(np.where(plate, rate[s.area], 0), sig)[plate], 1e-12)

    def compare(c):
        o = smooth(c, sig)[plate]
        return o / expected, (o - expected) / np.sqrt(expected / (unit_mm3 / s.voxel_mm3))

    ratio, z = np.zeros(s.shape, np.float32), np.zeros(s.shape, np.float32)
    ratio[plate], z[plate] = compare(np.where(plate, counts, 0))

    voxels = [np.flatnonzero(plate & (s.area == k)) for k in range(len(s.areas.names))]
    size = int(np.prod(s.shape))
    null_max, null_ratio_cut = [], []
    for _ in range(cfg["null_runs"]):
        pos = np.concatenate([v[rng.integers(0, len(v), n)] for v, n in zip(voxels, n_area) if n])
        r0, z0 = compare(np.bincount(pos, minlength=size).reshape(s.shape))
        null_max.append(z0.max())
        null_ratio_cut.append(np.quantile(r0, 1 - cfg["hotspot_top"]))
    z_cut = float(np.quantile(null_max, 0.95))

    out = dict(density=density, ratio=ratio, counts=counts)
    tables, summary = [], dict(cls=cls, sigma_um=sigma_um, unit_mm3=unit_mm3, z_above_chance=z_cut,
                               ratio_cut_random=float(np.mean(null_ratio_cut)))
    for kind, vol in (("density", density), ("ratio", ratio)):
        cut = float(np.quantile(vol[plate], 1 - cfg["hotspot_top"]))
        # Tissue the registration left without a label has a density too, so a hotspot may reach into it.
        search = plate | (s.mask & (s.area == 0)) if kind == "density" else plate
        lab, n = ndimage.label(search & (vol >= cut))
        keep = np.flatnonzero(np.bincount(lab.ravel(), minlength=n + 1) * s.voxel_mm3 >= cfg["hotspot_min_mm3"])
        boxes = ndimage.find_objects(lab)
        rows, final = [], np.zeros(s.shape, np.int32)
        for k in keep[keep > 0]:
            box = boxes[k - 1]
            m = lab[box] == k
            if not plate[box][m].any():
                continue
            leaf = s.leaf_index[box][m]
            v = np.where(m, vol[box], -1)
            at = np.unravel_index(v.argmax(), v.shape)
            peak = tuple(a + b.start for a, b in zip(at, box))
            rows.append(dict(
                sample=s.name, cls=cls, sigma_um=sigma_um, kind=kind, _k=k, volume_mm3=m.sum() * s.voxel_mm3,
                n_cells=int(counts[box][m].sum()), mean_density=density[box][m].mean(),
                peak_density=density[peak], peak_ratio=ratio[peak], peak_z=z[box][m].max(),
                above_chance=bool(z[box][m].max() > z_cut),
                areas=composition(np.array(s.areas.names, dtype=object)[s.area[box][m]]),
                layers=composition(s.areas.layer[leaf]), regions=composition(s.areas.leaf[leaf], 5),
                unlabelled=float((s.area[box][m] == 0).mean()),
                peak_region=s.areas.leaf[s.leaf_index[peak]],
                **{f"peak_{a}_raw": round(float(p * s.zoom[i] / s.reg_cfg["cells"]["voxel_size_um"][i]
                                                - (s.reg_cfg["cells"].get("offset_px") or [0, 0, 0])[i]))
                   for i, (a, p) in enumerate(zip("xyz", peak))}))
        rows.sort(key=lambda r: -r["volume_mm3"])
        for i, r in enumerate(rows, start=1):
            box = boxes[r["_k"] - 1]
            final[box][lab[box] == r.pop("_k")] = i
            r["hotspot"] = i
        tables.append(pd.DataFrame(rows))
        out[f"{kind}_hot"] = final
        summary[f"{kind}_cut"], summary[f"{kind}_n_hotspots"] = cut, len(rows)
    out["hotspots"], out["summary"] = pd.concat(tables, ignore_index=True), summary
    return out


def area_table(s, cls, sigma_um, r):
    """One row per cortical area: mean, spread of the local density, share that is hotspot."""
    rows = []
    for k in np.unique(s.area[s.plate]):
        m = s.plate & (s.area == k)
        d = r["density"][m]
        rows.append(dict(sample=s.name, cls=cls, sigma_um=sigma_um, area=s.areas.names[k],
                         volume_mm3=m.sum() * s.voxel_mm3, n_cells=int(r["counts"][m].sum()),
                         mean_density=r["counts"][m].sum() / (m.sum() * s.voxel_mm3),
                         local_p10=np.quantile(d, 0.1), local_median=np.median(d), local_p90=np.quantile(d, 0.9),
                         hotspot_share=(r["density_hot"][m] > 0).mean(), ratio_hotspot_share=(r["ratio_hot"][m] > 0).mean()))
    return pd.DataFrame(rows)


# ---- figures ---------------------------------------------------------------

def planes(s, n=5):
    """z indices spread over the plate, dorsal first."""
    per_z = np.cumsum(s.plate.sum(axis=(0, 1)))
    z = np.searchsorted(per_z, per_z[-1] * np.linspace(0.1, 0.9, n))
    variant = next(iter(s.reg_cfg["atlas_variants"].values()))
    return z[::-1] if variant["orientation"][2] < 0 else z


def borders(area):
    b = np.zeros(area.shape, bool)
    b[:-1] |= area[:-1] != area[1:]
    b[:, :-1] |= area[:, :-1] != area[:, 1:]
    return b


def draw(ax, plane, mask, **kw):
    im = ax.imshow(np.ma.masked_where(~mask, plane).T, interpolation="nearest", **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def overlay(ax, where, color, alpha=1.0):
    rgba = np.zeros(where.T.shape + (4,))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = where.T * alpha
    ax.imshow(rgba, interpolation="nearest")


def contour(ax, hot):
    if hot.any():
        ax.contour(hot.T, levels=[0.5], colors=[ps.INK], linewidths=0.9)


def real_image(s):
    img = nib.load(os.path.join(C.run_dir(s.cfg, s.name), f"{s.name}_fine_20um.nii.gz"))
    if img.shape != s.shape or not np.allclose(img.affine, s.affine):
        raise ValueError(f"{s.name}: image and labels are on different grids")
    return np.asarray(img.dataobj, dtype=np.float32)


def map_figure(s, cls, sigma_um, r, path):
    zs = planes(s)
    x = np.flatnonzero(s.mask.any(axis=(1, 2)))
    y = np.flatnonzero(s.mask.any(axis=(0, 2)))
    w, h = x[-1] - x[0], y[-1] - y[0]
    fig, axes = plt.subplots(3, len(zs), figsize=(2.3 * len(zs) + 1, 2.3 * 3 * h / w + 1), layout="constrained")
    lo, hi = np.quantile(s.image[s.mask], [0.01, 0.995])
    vmax = np.quantile(r["density"][s.plate], 0.995)
    rows = [("Image + atlas areas", "real image"), ("Cells per mm3", "density"), ("Density / area mean", "ratio")]
    for i, (label, key) in enumerate(rows):
        for ax, z in zip(axes[i], zs):
            m = s.mask[:, :, z]
            if i == 0:
                draw(ax, s.image[:, :, z], m, cmap="gray", vmin=lo, vmax=hi)
                overlay(ax, borders(np.where(s.plate[:, :, z], s.area[:, :, z], 0)), ps.SEQ_ORANGE[2])
                ax.set_title(f"z = {z * s.zoom[2] / 1000:.2f} mm")
            else:
                show = s.plate[:, :, z] | (r[f"{key}_hot"][:, :, z] > 0)
                draw(ax, m.astype(float), m, cmap="gray", vmin=0, vmax=1.08)
                if key == "density":
                    im = draw(ax, r["density"][:, :, z], show, cmap=ps.sequential_cmap(), vmin=0, vmax=vmax)
                else:
                    im = draw(ax, np.log2(np.maximum(r["ratio"][:, :, z], 0.01)), show,
                              cmap=ps.diverging_cmap(), vmin=-1, vmax=1)
                contour(ax, r[f"{key}_hot"][:, :, z] > 0)
            ax.set_xlim(x[0] - 2, x[-1] + 2)
            ax.set_ylim(y[-1] + 2, y[0] - 2)
        axes[i, 0].set_ylabel(label)
        if i:
            bar = fig.colorbar(im, ax=axes[i], shrink=0.7, pad=0.01)
            if key == "ratio":
                bar.set_ticks([-1, 0, 1], labels=["0.5x", "1x", "2x"])
    x0, y0 = x[-1] - 1000 / s.zoom[0], y[-1] - 2
    axes[0, 0].plot([x0, x[-1]], [y0, y0], color=ps.INK, lw=2)
    axes[0, 0].text((x0 + x[-1]) / 2, y0 - 4, "1 mm", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"{s.name}   {TITLES.get(cls, cls)}   sigma {sigma_um} um\n"
                 f"planes dorsal to ventral; black outline = top {s.cfg['hotspot_top']:.0%} of the cortical plate in that map",
                 fontsize=11)
    ps.savefig(fig, path, dpi=170, also_pdf=False)


def sigma_figure(s, cls, results, path):
    """Same plane, one column per sigma."""
    z = planes(s)[1]
    sigmas = sorted(results)
    fig, axes = plt.subplots(1, len(sigmas), figsize=(3.2 * len(sigmas) + 1, 5.6), layout="constrained")
    vmax = np.quantile(results[sigmas[0]]["density"][s.plate], 0.99)
    for ax, sg in zip(axes, sigmas):
        m, r = s.mask[:, :, z], results[sg]
        draw(ax, m.astype(float), m, cmap="gray", vmin=0, vmax=1.08)
        im = draw(ax, r["density"][:, :, z], s.plate[:, :, z], cmap=ps.sequential_cmap(), vmin=0, vmax=vmax)
        contour(ax, r["density_hot"][:, :, z] > 0)
        ax.set_title(f"sigma {sg} um")
    fig.colorbar(im, ax=axes, shrink=0.7, label="Cells per mm3")
    fig.suptitle(f"{s.name}   {TITLES.get(cls, cls)}   z = {z * s.zoom[2] / 1000:.2f} mm", fontsize=11)
    ps.savefig(fig, path, dpi=170, also_pdf=False)


def run_sample(cfg, name):
    s = Sample(cfg, name)
    if cfg["samples"][name]["batch"] != "new" and set(cfg["classes"]) - {"all"}:
        raise ValueError(f"{name}: 4-channel classes need a 4-channel sample")
    out = os.path.join(cfg["output_dir"], name)
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    rng = np.random.default_rng(0)
    hot, areas, summaries = [], [], []
    for cls in cfg["classes"]:
        results = {}
        for sg in cfg["sigma_um"]:
            r = results[sg] = analyse(s, cls, sg, rng)
            hot.append(r["hotspots"])
            areas.append(area_table(s, cls, sg, r))
            summaries.append(r["summary"])
            for key, dtype in (("density", np.float32), ("ratio", np.float32), ("density_hot", np.int32),
                               ("ratio_hot", np.int32)):
                nib.save(nib.Nifti1Image(r[key].astype(dtype), s.affine),
                         os.path.join(out, "maps", f"{name}_{cls}_s{sg}_{key}.nii.gz"))
            map_figure(s, cls, sg, r, os.path.join(out, "figures", f"{name}_{cls}_s{sg}.png"))
            log(f"{name} {cls} sigma {sg}: {r['summary']}")
        sigma_figure(s, cls, results, os.path.join(out, "figures", f"{name}_{cls}_sigmas.png"))
    pd.concat(hot, ignore_index=True).to_csv(os.path.join(out, "hotspots.csv"), index=False)
    pd.concat(areas, ignore_index=True).to_csv(os.path.join(out, "areas.csv"), index=False)
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sample=name, n_cells=s.n_cells, n_outside_tissue=s.n_outside, image_cut=s.image_cut, plate_dark=float(s.plate_dark),
                       plate_mm3=float(s.plate.sum() * s.voxel_mm3), runs=summaries,
                       settings={k: cfg[k] for k in ("sigma_um", "hotspot_top", "hotspot_min_mm3", "null_runs")}),
                  f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", nargs="+", help="default: every sample in the config")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    ps.apply_rcparams()
    for name in args.sample or list(cfg["samples"]):
        run_sample(cfg, name)


if __name__ == "__main__":
    main()
