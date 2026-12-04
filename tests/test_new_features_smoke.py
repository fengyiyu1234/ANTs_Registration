"""Smoke tests for the cellMap.py-derived features ported in this session:
atlas_utils.reorient_volume/prepare_custom_atlas (atlas orientation+cropping),
io_utils.crop_to_bounds (origin-preserving sample crop before registration),
and cell_points.assign_cell_regions (cell centroid -> atlas region assignment).

Synthetic data only, same manual assert-based style as test_pipeline_smoke.py
(no pytest). Run manually: `python tests/test_new_features_smoke.py`.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from registration_ants import atlas_utils, cell_points, config, io_utils  # noqa: E402


def test_reorient_volume():
    print("1. atlas_utils.reorient_volume...")
    # Distinct values per voxel so permutation/flips are checkable exactly.
    arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)  # (x,y,z)

    identity = atlas_utils.reorient_volume(arr, None)
    assert identity is arr or np.array_equal(identity, arr)

    # orientation=(1,3,2): keep axis0, swap axis1<->axis2 (destination axis1
    # comes from source axis3=z, destination axis2 comes from source axis2=y).
    swapped = atlas_utils.reorient_volume(arr, (1, 3, 2))
    assert swapped.shape == (2, 4, 3)
    assert np.array_equal(swapped, arr.transpose(0, 2, 1))

    # orientation=(-1,2,3): flip axis0 only.
    flipped = atlas_utils.reorient_volume(arr, (-1, 2, 3))
    assert flipped.shape == arr.shape
    assert np.array_equal(flipped, arr[::-1, :, :])

    try:
        atlas_utils.reorient_volume(arr, (1, 1, 3))
        assert False, "duplicate-axis orientation must raise"
    except ValueError:
        pass
    print("   OK (identity / permute+flip / duplicate-axis validation all correct)")


def test_prepare_custom_atlas(tmp_dir):
    print("2. atlas_utils.prepare_custom_atlas (reorient + crop + caching)...")
    atlas_dir = tmp_dir / "raw_atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    # Build a small raw "atlas" with distinct values, stored the same way
    # every other raw TIFF in this codebase is (z,y,x) on disk.
    arr_xyz = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    template_path = atlas_dir / "template.tif"
    annotation_path = atlas_dir / "annotation.tif"
    tifffile.imwrite(str(template_path), np.transpose(arr_xyz, (2, 1, 0)))
    tifffile.imwrite(str(annotation_path), np.transpose(arr_xyz, (2, 1, 0)))

    orientation = (1, 3, 2)
    slicing = [[1, 3], None, None]
    template_img, annotation_img = atlas_utils.prepare_custom_atlas(
        str(template_path), str(annotation_path), resolution_um=25,
        orientation=orientation, slicing=slicing,
    )

    expected = atlas_utils.reorient_volume(arr_xyz, orientation)[1:3, :, :]
    assert template_img.numpy().shape == expected.shape
    assert np.array_equal(template_img.numpy(), expected)
    assert all(abs(s - 25.0) < 1e-6 for s in template_img.spacing)

    postfix = atlas_utils._atlas_prep_postfix(orientation, slicing)
    cached_path = atlas_dir / f"template_{postfix}.tif"
    assert cached_path.exists()
    mtime_before = cached_path.stat().st_mtime_ns

    # Re-run with overwrite=False: cached file must be reused, not rewritten.
    atlas_utils.prepare_custom_atlas(
        str(template_path), str(annotation_path), resolution_um=25,
        orientation=orientation, slicing=slicing,
    )
    assert cached_path.stat().st_mtime_ns == mtime_before, "cached atlas file was needlessly recomputed"

    # No orientation/slicing -> falls through to plain load_custom_atlas.
    plain_template, _ = atlas_utils.prepare_custom_atlas(str(template_path), str(annotation_path), resolution_um=25)
    assert np.array_equal(plain_template.numpy(), arr_xyz)
    print("   OK (reorient+crop matches manual computation, caching skips recompute, plain passthrough works)")


def test_atlas_background_margin(tmp_dir):
    print("2b. atlas_utils background_margin_voxels (unfreezing a flush face)...")
    atlas_dir = tmp_dir / "margin_atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    # Tissue flush against the axis-0 low face and the axis-2 high face, with 2
    # voxels of clearance elsewhere -- the shape a hemisphere crop produces at
    # the midline, which is what the margin exists to fix (SyN pins its
    # displacement field to exactly zero on a grid face, so flush tissue cannot
    # move at all; see atlas_utils.background_pad_width).
    arr_xyz = np.zeros((10, 12, 14), dtype=np.float32)
    arr_xyz[0:6, 2:10, 4:14] = 7.0
    template_path = atlas_dir / "template.tif"
    annotation_path = atlas_dir / "annotation.tif"
    for p in (template_path, annotation_path):
        tifffile.imwrite(str(p), np.transpose(arr_xyz, (2, 1, 0)))

    pad = atlas_utils.background_pad_width(arr_xyz, 3)
    assert pad == ((3, 0), (1, 1), (0, 3)), pad          # only what each face is short of

    _, annotation_img = atlas_utils.prepare_custom_atlas(
        str(template_path), str(annotation_path), resolution_um=25, background_margin_voxels=3)
    padded = annotation_img.numpy()
    assert padded.shape == (13, 14, 17), padded.shape

    for axis in range(3):
        present = np.where((padded > 0).any(axis=tuple(a for a in range(3) if a != axis)))[0]
        lo, hi = int(present[0]), padded.shape[axis] - 1 - int(present[-1])
        assert lo >= 3 and hi >= 3, f"axis{axis} clearance {lo}/{hi} < 3"
    assert padded.sum() == arr_xyz.sum(), "padding must not alter tissue values"

    # "Pad UP TO", not "add": re-preparing an already-margined volume is a
    # no-op rather than growing it every run.
    assert atlas_utils.background_pad_width(padded, 3) == ((0, 0),) * 3

    # Margin participates in the cache key, so changing it rebuilds rather than
    # silently reusing a differently-padded atlas...
    assert (atlas_utils._atlas_prep_postfix(None, None, 3)
            != atlas_utils._atlas_prep_postfix(None, None, 20))
    # ...while caches written before the margin existed keep their old names.
    assert (atlas_utils._atlas_prep_postfix((1, 3, 2), [[1, 3], None, None], None)
            == atlas_utils._atlas_prep_postfix((1, 3, 2), [[1, 3], None, None]))
    print("   OK (pads only short faces, preserves tissue, idempotent, cache key back-compatible)")


def test_crop_to_bounds():
    print("3. io_utils.crop_to_bounds (origin-preserving crop)...")
    import ants

    full = np.zeros((20, 20, 20), dtype=np.float32)
    full[10, 12, 8] = 1.0
    img_full = ants.from_numpy(full, spacing=(2.0, 2.0, 2.0))

    cropped = io_utils.crop_to_bounds(img_full, x=(5, 15), y=None, z=(0, 10))
    assert cropped.shape == (10, 20, 10)
    assert np.array_equal(np.array(cropped.origin), np.array([10.0, 0.0, 0.0]))

    # The physical location of the hot voxel (from the FULL image) must map
    # back to the correct index in the cropped image -- this is the property
    # the whole crop-before-registration design depends on (a transform
    # computed with the cropped image stays valid for points in the original
    # image's physical space, with no manual crop-offset correction needed).
    phys = ants.transform_index_to_physical_point(img_full, (10, 12, 8))
    idx_in_crop = ants.transform_physical_point_to_index(cropped, phys)
    idx_in_crop = tuple(int(round(v)) for v in idx_in_crop)
    assert idx_in_crop == (5, 12, 8), f"expected (5,12,8), got {idx_in_crop}"
    assert cropped.numpy()[idx_in_crop] == 1.0
    print("   OK (shape/origin correct, physical-space correspondence preserved)")


def test_read_centroid_csv(tmp_dir):
    print("4. cell_points.read_centroid_csv (tolerant reader)...")
    legacy_path = tmp_dir / "ob_legacy.csv"
    pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).to_csv(legacy_path, header=False, index=False)
    df = cell_points.read_centroid_csv(legacy_path)
    assert list(df["cx"]) == [1.0, 4.0]
    assert df["score"].isna().all()

    modern_path = tmp_dir / "ob_modern.csv"
    pd.DataFrame({
        "cx": [1.0], "cy": [2.0], "z": [3.0],
        "score": [0.9], "slice_name": ["s1"], "tile_name": ["t1"],
    }).to_csv(modern_path, index=False)
    df2 = cell_points.read_centroid_csv(modern_path)
    assert df2["slice_name"].iloc[0] == "s1" and df2["score"].iloc[0] == 0.9
    print("   OK (legacy x,y,z-only and modern header formats both read correctly)")


def test_assign_cell_regions(tmp_dir):
    print("5. cell_points.assign_cell_regions (region assignment end-to-end)...")
    import ants

    atlas_arr = np.zeros((10, 10, 10), dtype=np.float32)
    atlas_arr[2:4, 2:4, 2:4] = 5   # "RegionFive"
    atlas_arr[6:8, 6:8, 6:8] = 7   # present in atlas but missing from structures dict (tests fallback)
    atlas_annotation = ants.from_numpy(atlas_arr, spacing=(25.0, 25.0, 25.0))

    sample_fine_img = ants.from_numpy(np.zeros((20, 20, 20), dtype=np.float32), spacing=(50.0, 50.0, 50.0))
    reg = {"fwdtransforms": [], "invtransforms": [],  # [] == identity (verified: ants passes points through unchanged)
           "atlas_annotation": atlas_annotation}
    atlas_structures = {5: {"name": "RegionFive"}}

    voxel_size_um = (5.0, 5.0, 5.0)
    centroids_dir = tmp_dir / "cell_centroids"
    centroids_dir.mkdir(parents=True, exist_ok=True)
    # raw pixel coords chosen so raw_xyz * voxel_size_um lands exactly at the
    # atlas-index centers below (physical = raw_xyz * voxel_size_um, atlas
    # spacing=25 -> atlas_idx = physical/25).
    rows = pd.DataFrame({
        "cx": [15.0, 35.0, 0.0, 2000.0],
        "cy": [15.0, 35.0, 0.0, 2000.0],
        "z":  [15.0, 35.0, 0.0, 2000.0],
        "score": [0.5, 0.6, 0.7, 0.1],
        "slice_name": ["s0", "s1", "s2", "s3"],
        "tile_name": ["t0", "t1", "t2", "t3"],
    })
    rows.to_csv(centroids_dir / "ob_testclass.csv", index=False)

    output_dir = tmp_dir / "out"
    classes = cell_points.assign_cell_regions(
        str(centroids_dir), str(output_dir), voxel_size_um, sample_fine_img, reg,
        atlas_structures=atlas_structures, prefix="ob_",
    )
    assert classes == ["testclass"]

    out_csv = output_dir / "cell_registration" / "testclass" / "cell_registration.csv"
    assert out_csv.exists()
    result = pd.read_csv(out_csv, header=None)
    assert result.shape == (4, 14)

    # Row 0: physical (75,75,75) -> atlas index (3,3,3) -> id 5 -> "RegionFive".
    assert np.allclose(result.iloc[0, 6:9].values.astype(float), [3, 3, 3])
    assert result.iloc[0, 9] == 5 and result.iloc[0, 10] == "RegionFive"
    assert np.allclose(result.iloc[0, 3:6].values.astype(float), [1.5, 1.5, 1.5])  # 75/50

    # Row 1: atlas index (7,7,7) -> id 7, not in atlas_structures -> fallback name.
    assert np.allclose(result.iloc[1, 6:9].values.astype(float), [7, 7, 7])
    assert result.iloc[1, 9] == 7 and result.iloc[1, 10] == "Region 7"

    # Row 2: index (0,0,0) -> id 0 -> "background" (inside bounds).
    assert result.iloc[2, 9] == 0 and result.iloc[2, 10] == "background"

    # Row 3: way outside the atlas volume -> "no label", not conflated with background.
    assert result.iloc[3, 10] == "no label"

    assert list(result.iloc[:, 11]) == ["s0", "s1", "s2", "s3"]
    assert np.allclose(result.iloc[:, 13].values.astype(float), [0.5, 0.6, 0.7, 0.1])
    print("   OK (resample/atlas indices, region names, background vs out-of-bounds, provenance columns all correct)")


def test_apply_atlas_variant():
    print("6. config._apply_atlas_variant...")

    # No atlas_variants key -> passed through unchanged (existing configs
    # that don't use this feature must be completely unaffected).
    plain = {"atlas": {"source": "demba_p5"}}
    assert config._apply_atlas_variant(dict(plain)) == plain

    # Matching source flips output_dir/registration/atlas fields all at once.
    raw = {
        "atlas": {"source": "devccf_p04"},
        "atlas_variants": {
            "demba_p5": {"output_dir": "/a", "fine_target_um": 25, "atlas_res_um": 25},
            "devccf_p04": {"output_dir": "/b", "fine_target_um": 20, "atlas_res_um": 20,
                           "orientation": [-1, -3, -2]},
        },
    }
    out = config._apply_atlas_variant(raw)
    assert "atlas_variants" not in out  # consumed here, not part of the pipeline's own config shape
    assert out["output_dir"] == "/b"
    assert out["registration"] == {"fine_target_um": 20, "atlas_res_um": 20}
    assert out["atlas"]["orientation"] == [-1, -3, -2]

    # A variant entry may be partial -- fields it doesn't mention are left alone.
    partial = {
        "atlas": {"source": "demba_p5"},
        "registration": {"type_of_transform": "SyNRA"},
        "atlas_variants": {"demba_p5": {"fine_target_um": 25}},
    }
    out2 = config._apply_atlas_variant(partial)
    assert out2["registration"] == {"type_of_transform": "SyNRA", "fine_target_um": 25}

    # atlas.source not present under atlas_variants -> loud error, not a silent no-op.
    try:
        config._apply_atlas_variant({"atlas": {"source": "nope"}, "atlas_variants": {"demba_p5": {}}})
        assert False, "unknown source must raise"
    except ValueError:
        pass

    # Unrecognized field name inside a variant entry -> loud error too (catches typos).
    try:
        config._apply_atlas_variant({
            "atlas": {"source": "demba_p5"},
            "atlas_variants": {"demba_p5": {"not_a_real_field": 1}},
        })
        assert False, "unknown variant field must raise"
    except ValueError:
        pass

    print("   OK (pass-through / multi-field override / partial entry / unknown-source and unknown-field validation all correct)")


def test_guide_damage_labels(tmp_dir):
    print("7. pipeline._build_guide_regions_from_labels damage_labels...")
    import ants
    from registration_ants import pipeline

    shape = (6, 5, 4)  # (x, y, z), same grid for sample and "atlas"
    sample_ref = ants.from_numpy(np.zeros(shape, dtype=np.float32), spacing=(20.0, 20.0, 20.0))

    regions = np.zeros(shape, dtype=np.uint8)
    regions[1:3, 1:4, 1:3] = 1   # guide label, paired to atlas id 5
    regions[5, :, :] = 9         # damage label: tissue with no atlas counterpart
    regions_path = tmp_dir / "guide_damage_regions.nii.gz"
    ants.image_write(ants.from_numpy(regions.astype(np.float32)), str(regions_path))

    annotation = np.zeros(shape, dtype=np.float32)
    annotation[1:3, 1:4, 1:3] = 5
    ann_img = ants.from_numpy(annotation, spacing=(20.0, 20.0, 20.0))
    structures = {5: {"name": "testregion", "structure_id_path": [5]}}

    guide_cfg = {"regions_mask": str(regions_path), "voxel_size_um": [20.0, 20.0, 20.0],
                 "atlas_ids": {1: [5]}, "atlas_names": {}, "atlas_exclude_ids": {},
                 "weight": 1.0, "damage_labels": [9]}
    triples, hole, fill = pipeline._build_guide_regions_from_labels(guide_cfg, sample_ref, ann_img, structures)
    assert fill is None, "no fill label painted -> no fill region"
    assert len(triples) == 1, "damage label must not become a guide pair"
    assert hole is not None and hole.dtype == bool and hole.shape == shape
    assert np.array_equal(hole, regions == 9), "hole must cover exactly the damage-label voxels"

    # Without damage_labels the unpaired label 9 must still be refused loudly.
    plain_cfg = dict(guide_cfg, damage_labels=[])
    try:
        pipeline._build_guide_regions_from_labels(plain_cfg, sample_ref, ann_img, structures)
        assert False, "unconfigured painted label must raise"
    except ValueError as e:
        assert "damage_labels" in str(e), "error should point at the damage_labels option"

    # A damage label that is not painted is stale config.
    stale_cfg = dict(guide_cfg, damage_labels=[9, 7])
    try:
        pipeline._build_guide_regions_from_labels(stale_cfg, sample_ref, ann_img, structures)
        assert False, "unpainted damage label must raise"
    except ValueError:
        pass

    # The sidecar's own damage_labels (paint_mask.py's "damage / no atlas
    # counterpart" pseudo-region) work with NO config entry at all.
    import json
    sidecar_path = tmp_dir / "guide_damage_regions.regions.json"
    sidecar_path.write_text(json.dumps({"region_ids": {"1": [5]}, "damage_labels": [9]}))
    try:
        triples, hole, _fill = pipeline._build_guide_regions_from_labels(
            dict(guide_cfg, damage_labels=[]), sample_ref, ann_img, structures)
        assert len(triples) == 1 and hole is not None and np.array_equal(hole, regions == 9), \
            "sidecar damage_labels must be honored without a config entry"
    finally:
        sidecar_path.unlink()

    print("   OK (damage label excluded from guide pairs, hole exact, sidecar fallback works, "
          "unconfigured/stale still raise)")


def test_fill_missing_tissue():
    print("8. mask_utils.fill_missing_tissue + assign_fill_to_neighbours...")
    from registration_ants import mask_utils

    # A slab of "cortex" (1.0) on background (0.0), with a bite taken out of
    # its outer surface -- the hole a torn-out chunk leaves.
    arr = np.zeros((20, 40, 40), dtype=np.float32)
    arr[:, 5:30, :] = 1.0
    arr[:, 15:30, 15:25] = 0.0          # the missing chunk, opening onto the surface at y=30
    region = np.zeros(arr.shape, dtype=bool)
    region[:, 14:32, 13:27] = True      # painted roughly: runs onto real tissue and past the surface

    filled, filled_mask, info = mask_utils.fill_missing_tissue(arr, region, tissue_threshold=0.5,
                                                               smooth_sigma=0)
    hole = np.zeros(arr.shape, dtype=bool)
    hole[:, 15:30, 15:25] = True
    outside = region & (np.arange(40)[None, :, None] >= 30)
    # Exactly the dark painted voxels are replaced: the hole AND the bit of
    # background past the surface the brush covered; real tissue is kept.
    assert np.array_equal(filled_mask, region & (arr < 0.5)), "only dark painted voxels are filled"
    # With the default smoothing the dark voxels lining the hole must still be
    # filled (no dark rim), and still no real tissue may be replaced.
    _, smooth_mask, _ = mask_utils.fill_missing_tissue(arr, region, tissue_threshold=0.5)
    assert smooth_mask[hole].all(), "no dark rim left inside the hole"
    assert not (smooth_mask & (arr >= 0.5)).any(), "real tissue is never replaced"
    assert info["kept_tissue_voxels"] == int((region & (arr >= 0.5)).sum())
    assert np.allclose(filled[hole], 1.0, atol=1e-3), "the hole takes the surrounding tissue's intensity"
    assert np.array_equal(filled[~region], arr[~region]), "nothing outside the painted region changes"
    assert info["fallback_voxels"] == 0 and outside.any()

    # Brighter tissue on one side of the hole than the other -> the fill
    # follows its neighbours rather than a single global value.
    graded = arr.copy()
    graded[:, 5:30, :20] = 0.6
    out, _, _ = mask_utils.fill_missing_tissue(graded, region, tissue_threshold=0.3)
    assert out[10, 25, 16] < out[10, 25, 23], "each side of the hole follows its own neighbour"

    # Nothing to fill from -> loud error, not a silent zero fill.
    try:
        mask_utils.fill_missing_tissue(np.zeros((10, 10, 10), np.float32),
                                       np.ones((10, 10, 10), bool), tissue_threshold=0.5)
        assert False, "no tissue at all must raise"
    except ValueError:
        pass

    # Neighbour assignment: a hole between labels 1 and 2 is split between
    # them; label 3 is a candidate but does not border the hole -> gets none.
    labels = np.zeros((10, 30, 10), dtype=np.int32)
    labels[:, 0:10] = 1
    labels[:, 20:30] = 2
    labels[0, 0, 0] = 3
    labels[:, 10:20] = 255
    owner, counts = mask_utils.assign_fill_to_neighbours(labels, labels == 255, [1, 2, 3])
    assert set(counts) == {1, 2}, counts
    assert (owner[:, 10:15] == 1).all() and (owner[:, 15:20] == 2).all(), "split at the midline"
    assert (owner[labels != 255] == 0).all()
    _, none = mask_utils.assign_fill_to_neighbours(labels, labels == 255, [3])
    assert none == {}, "a candidate that does not border the hole gets nothing"
    print("   OK (only dark painted voxels filled, follows neighbours, no-source raises, "
          "hole split between bordering guides)")


def test_guide_fill_labels(tmp_dir):
    print("9. pipeline._build_guide_regions_from_labels fill_labels...")
    import json
    import ants
    from registration_ants import pipeline

    shape = (8, 6, 4)
    sample_ref = ants.from_numpy(np.zeros(shape, dtype=np.float32), spacing=(20.0, 20.0, 20.0))
    regions = np.zeros(shape, dtype=np.uint8)
    regions[1:5, 1:5, 1:3] = 1      # cortex as painted: real tissue only
    regions[3:5, 3:5, 1:3] = 255    # ...with a chunk missing, painted as fill
    regions_path = tmp_dir / "guide_fill_regions.nii.gz"
    ants.image_write(ants.from_numpy(regions.astype(np.float32)), str(regions_path))

    annotation = np.zeros(shape, dtype=np.float32)
    annotation[1:5, 1:5, 1:3] = 5   # the atlas has the whole structure
    ann_img = ants.from_numpy(annotation, spacing=(20.0, 20.0, 20.0))
    structures = {5: {"name": "testregion", "structure_id_path": [5]}}
    base = {"regions_mask": str(regions_path), "voxel_size_um": [20.0, 20.0, 20.0],
            "atlas_ids": {}, "atlas_names": {}, "atlas_exclude_ids": {}, "weight": 1.0,
            "damage_labels": [], "ignore_labels": []}

    # From the sidecar alone, the way paint_mask.py's mode: labels writes it.
    sidecar_path = tmp_dir / "guide_fill_regions.regions.json"
    sidecar_path.write_text(json.dumps({"region_ids": {"1": [5]}, "fill_labels": [255]}))
    try:
        triples, hole, fill = pipeline._build_guide_regions_from_labels(base, sample_ref, ann_img, structures)
        assert hole is None
        assert len(triples) == 1, "the fill label must not become a guide pair of its own"
        assert np.array_equal(fill, regions == 255), "fill region = exactly the fill-label voxels"
        sample_side = triples[0][1].numpy() > 0
        assert np.array_equal(sample_side, annotation > 0),             "the hole joins the bordering guide, so its sample side is the whole structure again"

        triples, _, _ = pipeline._build_guide_regions_from_labels(
            dict(base, fill_extend_guides=False), sample_ref, ann_img, structures)
        assert np.array_equal(triples[0][1].numpy() > 0, regions == 1),             "fill_extend_guides: false leaves the guide as painted"
    finally:
        sidecar_path.unlink()

    # Without the sidecar the label is unconfigured and must be refused,
    # pointing at fill_labels; with a config entry it works.
    try:
        pipeline._build_guide_regions_from_labels(dict(base, atlas_ids={1: [5]}), sample_ref,
                                                  ann_img, structures)
        assert False, "unconfigured fill label must raise"
    except ValueError as e:
        assert "fill_labels" in str(e)
    _, _, fill = pipeline._build_guide_regions_from_labels(
        dict(base, atlas_ids={1: [5]}, fill_labels=[255]), sample_ref, ann_img, structures)
    assert fill is not None and fill.sum() == (regions == 255).sum()

    print("   OK (fill from sidecar or config, not a guide pair, hole folded into the bordering "
          "guide, opt-out works, unconfigured raises)")


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="registration_ants_smoketest_"))

    test_reorient_volume()
    test_prepare_custom_atlas(tmp_dir)
    test_atlas_background_margin(tmp_dir)
    test_crop_to_bounds()
    test_read_centroid_csv(tmp_dir)
    test_assign_cell_regions(tmp_dir)
    test_apply_atlas_variant()
    test_guide_damage_labels(tmp_dir)
    test_fill_missing_tissue()
    test_guide_fill_labels(tmp_dir)

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
