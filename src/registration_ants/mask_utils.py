"""Registration masks: automated atlas-side region exclusion (see
atlas_utils.build_region_exclusion_mask), and a sparse-plane-to-dense
interpolation workflow used by ../GT_tool_for_registration/paint_mask.py's `guide` kind for
turning a hand-painted outline into a full 3D mask.

Both functions here are axis-order-agnostic: "axis 0" just means whichever
axis the caller indexes keyframe planes by. The painting tool operates on
arrays read via SimpleITK (natural (z,y,x), axis 0 = z = the actual imaging
planes a person would scroll through) -- that's the convention these
functions are meant to be used with, but nothing here hardcodes it.
"""
import numpy as np
from scipy import ndimage


def _signed_distance(binary_plane):
    inside = ndimage.distance_transform_edt(binary_plane)
    outside = ndimage.distance_transform_edt(~binary_plane)
    return outside - inside


def interpolate_sparse_mask(keyframe_planes, full_shape):
    """Interpolate a sparse set of hand-painted 2D binary planes into a
    dense 3D binary mask, using signed-distance-field interpolation between
    consecutive keyframes -- smoother and more shape-consistent than
    linearly blending the raw 0/1 arrays, especially when the crack's
    cross-section changes shape a lot between painted planes.

    keyframe_planes: {index: 2D bool array} -- e.g. the planes a user
    painted a rough outline on. Any index NOT in this dict is treated as
    "not painted", not "no damage": interpolation only happens *between*
    the indices actually present, and planes outside
    [min(keyframe), max(keyframe)] are left empty (a crack has a bounded
    start/end -- it doesn't extend to the edges of the volume).
    full_shape: shape of the full 3D volume this mask will cover.
    """
    dense = np.zeros(full_shape, dtype=bool)
    indices = sorted(keyframe_planes)
    if not indices:
        return dense

    for idx in indices:
        dense[idx] = keyframe_planes[idx]

    for i0, i1 in zip(indices[:-1], indices[1:]):
        if i1 - i0 <= 1:
            continue
        sdf0 = _signed_distance(keyframe_planes[i0])
        sdf1 = _signed_distance(keyframe_planes[i1])
        for idx in range(i0 + 1, i1):
            t = (idx - i0) / (i1 - i0)
            dense[idx] = (1 - t) * sdf0 + t * sdf1 <= 0
    return dense


def interpolate_sparse_label_correction(keyframe_edits, original_labels):
    """Sparse per-plane hand corrections to a multi-label volume (e.g. Allen
    CCF region ids warped into sample space) -> a dense corrected volume,
    interpolating the correction itself between keyframes rather than
    overwriting whole planes -- see ../GT_tool_for_registration/edit_sample_labels.py, the
    interactive tool that produces `keyframe_edits`.

    keyframe_edits: {z: (edit_mask_2d, edited_labels_2d)} -- edit_mask_2d is
    a bool array marking only the pixels actually repainted on that plane
    (every other pixel on that plane, and every plane not in this dict, is
    left exactly as `original_labels`: this is a delta edit on top of the
    existing registration output, not a from-scratch resegmentation).
    edited_labels_2d gives the corrected label id at the painted pixels
    (values elsewhere are ignored).

    original_labels: full 3D label array (e.g. from labels_in_sample.nii.gz).

    Between two keyframe z's, each distinct label id present in either
    keyframe's edit gets its own signed-distance field (see
    interpolate_sparse_mask / _signed_distance), linearly blended by depth
    fraction; at each intermediate voxel, the label with the most-negative
    interpolated SDF wins (if none is negative -- i.e. no edited region's
    interpolated shape reaches that voxel -- the original label is kept
    untouched). This lets a correction that only appears at one keyframe
    naturally taper back to the original label towards the other keyframe,
    instead of extending indefinitely. Planes outside
    [min(keyframe_edits), max(keyframe_edits)] are left untouched, same as
    interpolate_sparse_mask.
    """
    corrected = original_labels.copy()
    indices = sorted(keyframe_edits)
    if not indices:
        return corrected

    for z in indices:
        edit_mask, edited_labels = keyframe_edits[z]
        corrected[z][edit_mask] = edited_labels[edit_mask]

    for z0, z1 in zip(indices[:-1], indices[1:]):
        if z1 - z0 <= 1:
            continue
        mask0, labels0 = keyframe_edits[z0]
        mask1, labels1 = keyframe_edits[z1]
        label_ids = set(np.unique(labels0[mask0])) | set(np.unique(labels1[mask1]))

        sdfs0 = {label: _signed_distance((labels0 == label) & mask0) for label in label_ids}
        sdfs1 = {label: _signed_distance((labels1 == label) & mask1) for label in label_ids}

        for z in range(z0 + 1, z1):
            t = (z - z0) / (z1 - z0)
            best_sdf = np.full(original_labels.shape[1:], np.inf)
            best_label = np.zeros(original_labels.shape[1:], dtype=original_labels.dtype)
            for label in label_ids:
                sdf = (1 - t) * sdfs0[label] + t * sdfs1[label]
                take = sdf < best_sdf
                best_sdf = np.where(take, sdf, best_sdf)
                best_label = np.where(take, label, best_label)
            inside = best_sdf <= 0
            corrected[z] = np.where(inside, best_label, original_labels[z])

    return corrected


# =====================================================================================
# Missing tissue: filling a painted hole before registration
# =====================================================================================
# A chunk of cortex torn out of the sample is a hole the atlas does not have.
# Left as it is, the image metric sees bright atlas cortex against a dark hole
# and resolves the mismatch by dragging the neighbouring tissue across it, so
# the regions next to the hole come out stretched. Excluding the hole from the
# metric (damage_labels) only stops it from pulling; nothing then puts the
# atlas tissue that belongs there INTO the hole. Filling it with tissue-like
# intensity does: the hole now looks like tissue, and that tissue is what the
# atlas region lands on.


def _bbox_slices(mask, margin):
    coords = np.nonzero(mask)
    return tuple(slice(max(int(c.min()) - margin, 0), min(int(c.max()) + margin + 1, n))
                 for c, n in zip(coords, mask.shape))


def fill_missing_tissue(arr, region, tissue_threshold=None, smooth_sigma=1.0, margin=64,
                        min_weight=0.1):
    """Fill the dark voxels of a painted hole with intensity extended in from
    the tissue around it. Returns (filled_arr, filled_mask, info).

    arr: the image registration runs on (any float range). region: bool, the
    painted hole -- roughly where the lost tissue used to be, so it may run
    over real tissue at its edges and out past the brain surface.

    Only voxels of `region` that are DARKER than tissue are replaced
    (tissue_threshold, Otsu on the lightly smoothed image unless given), so a
    brush that strayed onto real tissue costs nothing: that tissue is kept as
    it is and becomes a source for the rest.

    The fill is a multi-scale normalized convolution of the tissue voxels:
    at Gaussian scale s, value = G_s(arr * tissue) / G_s(tissue), accepted
    wherever G_s(tissue) > min_weight -- i.e. wherever enough tissue lies
    within ~s voxels. s doubles from 1 until every voxel is covered, so the
    rim of the hole takes the intensity of the tissue right next to it and
    the middle takes a wider average. The result is smooth, without
    texture: what it has to supply is "tissue is here, up to this outline",
    which is what moves the atlas surface into the hole. Anything still
    uncovered once s passes margin/3 (a hole with no tissue within `margin`
    voxels) gets the median of the tissue around the hole.

    Works on the hole's bounding box plus `margin`, so the cost is set by
    the size of the hole, not of the volume.
    """
    arr = np.asarray(arr)
    out = arr.astype(np.float32, copy=True)
    region = np.asarray(region, dtype=bool)
    filled = np.zeros(region.shape, dtype=bool)
    info = {"region_voxels": int(region.sum()), "filled_voxels": 0, "kept_tissue_voxels": 0,
            "threshold": None, "largest_sigma": None, "fallback_voxels": 0, "fill_value_median": None}
    if not region.any():
        return out, filled, info

    sl = _bbox_slices(region, margin)
    box = out[sl]
    smoothed = ndimage.gaussian_filter(box, smooth_sigma) if smooth_sigma else box
    if tissue_threshold is None:
        from skimage.filters import threshold_otsu
        whole = ndimage.gaussian_filter(out, smooth_sigma) if smooth_sigma else out
        stride = tuple(slice(None, None, 2) for _ in range(whole.ndim))
        tissue_threshold = float(threshold_otsu(whole[stride]))
    info["threshold"] = float(tissue_threshold)

    hole = region[sl]
    # Classified on the smoothed image so isolated noise does not decide it,
    # then grown back out over painted voxels that are dark in the RAW image:
    # smoothing blurs tissue into the dark voxels lining the hole, and those
    # would otherwise be left unfilled as a dark rim between tissue and fill.
    target = hole & (smoothed < tissue_threshold)
    dark = hole & (box < tissue_threshold)
    for _ in range(int(np.ceil(3 * smooth_sigma)) if smooth_sigma else 0):
        grown = target | (dark & ndimage.binary_dilation(target))
        if np.array_equal(grown, target):
            break
        target = grown
    # ...and never a voxel that is bright in the raw image: smoothing also
    # pulls a thin sliver of real tissue at a corner of the hole under the
    # threshold, and that tissue is to be kept, not painted over.
    target &= dark
    tissue = (smoothed >= tissue_threshold) & ~target
    info["kept_tissue_voxels"] = int((hole & ~target).sum())
    if not target.any():
        return out, filled, info
    if not tissue.any():
        raise ValueError(
            f"fill_missing_tissue: no tissue (smoothed intensity >= {tissue_threshold:.4g}) within "
            f"{margin} voxels of the painted hole -- nothing to fill it from. Is the fill label "
            f"painted on the right sample, and on the right grid?")

    weight = tissue.astype(np.float32)
    weighted = box * weight
    values = np.zeros(box.shape, dtype=np.float32)
    pending = target.copy()
    sigma, max_sigma = 1.0, max(margin / 3.0, 1.0)
    while pending.any() and sigma <= max_sigma:
        den = ndimage.gaussian_filter(weight, sigma)
        num = ndimage.gaussian_filter(weighted, sigma)
        ok = pending & (den > min_weight)
        values[ok] = num[ok] / den[ok]
        pending &= ~ok
        info["largest_sigma"] = sigma
        sigma *= 2.0
    if pending.any():
        ring = ndimage.binary_dilation(hole, iterations=3) & tissue
        source = box[ring] if ring.any() else box[tissue]
        values[pending] = float(np.median(source))
        info["fallback_voxels"] = int(pending.sum())

    box[target] = values[target]
    filled[sl] = target
    info["filled_voxels"] = int(target.sum())
    info["fill_value_median"] = float(np.median(values[target]))
    return out, filled, info


def assign_fill_to_neighbours(labels, fill_mask, candidate_labels, adjacency_voxels=2):
    """Which guide region each voxel of a painted hole belongs to.

    Returns (owner, counts): owner is an int32 array, the nearest candidate
    label for every voxel of fill_mask and 0 elsewhere; counts is
    {label: voxels}. Only candidates that actually border the hole (within
    adjacency_voxels of it) are considered, so a hole in the cortex is never
    handed to a guide region that merely happens to be the closest one
    painted somewhere else. A hole bordering two regions is split between
    them along the line equidistant from both.

    Why it is needed: the atlas side of a guide region is the whole
    structure, hole included, while its painted sample side stops at the
    hole's edge. Left like that, the guide term pulls the atlas structure
    into the tissue that is left -- squeezing exactly the part that should
    have gone into the hole into its neighbours.
    """
    labels = np.asarray(labels)
    fill_mask = np.asarray(fill_mask, dtype=bool)
    owner = np.zeros(labels.shape, dtype=np.int32)
    candidates = sorted({int(v) for v in candidate_labels})
    if not fill_mask.any() or not candidates:
        return owner, {}

    sl = _bbox_slices(fill_mask, adjacency_voxels + 2)
    lab, hole = labels[sl], fill_mask[sl]
    ring = ndimage.binary_dilation(hole, iterations=adjacency_voxels) & ~hole
    adjacent = sorted(set(int(v) for v in np.unique(lab[ring])) & set(candidates))
    if not adjacent:
        return owner, {}
    source = np.isin(lab, adjacent)
    idx = ndimage.distance_transform_edt(~source, return_distances=False, return_indices=True)
    nearest = lab[tuple(idx)]
    owner[sl] = np.where(hole, nearest, 0)
    present, counts = np.unique(owner[sl][hole], return_counts=True)
    return owner, {int(p): int(c) for p, c in zip(present, counts) if p}
