"""Self-contained tests (no real data):  python -m stats.tsc_ctx.test_density_map"""
from types import SimpleNamespace

import numpy as np

from stats.tsc_ctx import density_map as D

SHAPE = (60, 60, 60)


def fake(rate_a=0.06, rate_b=0.02, cluster=0):
    """Two areas side by side (x < 30 = A, x >= 30 = B) inside a 50-voxel cube of tissue."""
    rng = np.random.default_rng(3)
    mask = np.zeros(SHAPE, bool)
    mask[5:55, 5:55, 5:55] = True
    area = np.where(np.arange(60)[:, None, None] < 30, 1, 2) * np.ones(SHAPE, int) * mask
    counts = rng.poisson(np.where(area == 1, rate_a, rate_b) * mask)
    if cluster:
        np.add.at(counts, tuple(rng.normal((42, 30, 30), 2.5, (cluster, 3)).round().astype(int).T), 1)
    names = np.array(["unlabelled", "A", "B"], dtype=object)
    return SimpleNamespace(
        name="fake", shape=SHAPE, zoom=np.full(3, 20.0), voxel_mm3=8e-6, mask=mask, plate=mask, area=area,
        leaf_index=area, areas=SimpleNamespace(names=list(names), leaf=names, layer=np.array(["", "L1", "L2/3"], object)),
        counts=lambda cls: counts, reg_cfg=dict(cells=dict(voxel_size_um=[0.65, 0.65, 8])),
        cfg=dict(null_runs=10, hotspot_top=0.05, hotspot_min_mm3=0.001))


def run(s):
    return D.analyse(s, "all", 100, np.random.default_rng(0))


def test_density_is_unbiased_up_to_the_surface():
    s = fake(0.05, 0.05)
    d = run(s)["density"]
    want = 0.05 / s.voxel_mm3
    assert abs(d[s.mask].mean() / want - 1) < 0.03
    assert abs(d[5, 5:55, 5:55].mean() / want - 1) < 0.08       # outermost tissue layer
    assert (d[~s.mask] == 0).all()


def test_density_hotspot_is_in_the_dense_area():
    r = run(fake())
    h = r["hotspots"]
    assert h[h.kind == "density"].areas.iloc[0].startswith("A")


def test_chance_level():
    """Random cells: about 5% of brains may show a ratio hotspot above chance."""
    hits = 0
    for seed in range(40):
        s = fake()
        c = np.random.default_rng(100 + seed).poisson(np.where(s.area == 1, 0.06, 0.02) * s.mask)
        s.counts = lambda cls: c
        s.cfg["null_runs"] = 40
        h = D.analyse(s, "all", 100, np.random.default_rng(seed))["hotspots"]
        hits += h[h.kind == "ratio"].above_chance.any()
    assert hits <= 5, hits


def test_planted_cluster_is_found_and_named():
    r = run(fake(cluster=150))
    h = r["hotspots"]
    top = h[(h.kind == "ratio") & h.above_chance]
    assert len(top) == 1 and top.areas.item() == "B 100%" and top.layers.item() == "L2/3 100%"
    got = [top[f"peak_{a}_raw"].item() * v / 20 for a, v in zip("xyz", (0.65, 0.65, 8))]
    assert np.allclose(got, (42, 30, 30), atol=3), got


def test_tissue_mask_drops_background():
    rng = np.random.default_rng(1)
    mask = np.ones((40, 40, 40), bool)
    img = np.where(np.arange(40)[:, None, None] < 10, 200, 4000) * rng.lognormal(0, 0.3, mask.shape)
    tissue, cut = D.tissue_mask(img.astype(np.float32), mask)
    assert 200 < cut < 4000 and not tissue[:8].any() and tissue[12:].all()


def test_tile_edges():
    x, y = np.arange(0, 4000), np.array([100, 2000])
    pos = [(0, 0), (1738, 0)]
    strip, overlap = D.tile_edges(pos, x, y, "strip"), D.tile_edges(pos, x, y, "overlap")
    assert np.array_equal(np.flatnonzero(strip[:, 0]), np.r_[1904:2048, 1738 + 1904:1738 + 2048])
    assert np.array_equal(np.flatnonzero(overlap[:, 0]), np.r_[1738:2048, 1738 + 1904:1738 + 2048])
    assert strip[:1738 + 2048, 1].all() and not strip[1738 + 2048:, 1].any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok:", name)
