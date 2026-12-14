"""Self-contained tests (no real data):  python -m stats.tsc_ctx.test_cluster_regions"""
import os
import tempfile

import numpy as np
import pandas as pd

from stats.tsc_ctx import cluster_regions as R
from stats.tsc_ctx.test_density_map import fake, run

CFG = dict(groups=dict(control="FW", case="FF"), classes=["all"], alpha=0.05,
           samples={f"{g}{i}": dict(group=g) for g in ("FW", "FF") for i in range(5)})


def values(move=0.0, seed=0):
    """Cluster shares over 6 areas; `move` percent goes from B to C in FF."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, c in CFG["samples"].items():
        x = np.array([35, 25, 15, 15, 10, 0.0]) + np.r_[rng.normal(0, 2, 5), 0]
        if c["group"] == "FF":
            x += np.array([0, -move, move, 0, 0, 0])
        for a, y in zip("ABCDEF", 100 * x / x.sum()):
            rows.append(dict(sample=s, group=c["group"], cls="all", sigma=100, cut="top5", area=a, cell_share=y,
                             enrichment=1, all_share=16 + rng.normal(), n_clusters=1))
    return pd.DataFrame(rows)


def test_profile_adds_up_and_finds_the_planted_cluster():
    s = fake(rate_a=0.02, rate_b=0.02, cluster=400)      # planted in B
    d = run(s)["density"]
    for cut in R.CUTS:
        t = R.profile(s, s.counts("all"), d, cut, 0.05, 0.001).set_index("area")
        assert abs(t.cell_share.sum() - 100) < 1e-6 and abs(t.all_share.sum() - 100) < 1e-6
        assert t.n_clusters.sum() == t.total_clusters.iloc[0]
        assert t.loc["B", "cell_share"] > 80, (cut, t)


def test_moved_clusters_are_found_and_only_there():
    overall, areas = R.run_tests(CFG, values(move=12))
    a = areas.set_index("area")
    assert abs(overall.p_perm[0] - 2 / 252) < 1e-9
    assert "F" not in a.index and a.m_family.eq(5).all()         # no clusters there in any brain
    assert a.loc[["B", "C"], "p_adj"].max() < 0.01 and a.loc[["A", "D", "E"], "p_adj"].min() > 0.05


def test_no_difference_is_calibrated():
    p = [R.run_tests(CFG, values(seed=i))[0].p_perm[0] for i in range(60)]
    assert np.mean(np.array(p) <= 0.05) <= 0.12


def test_figure():
    v = values(move=12)
    overall, areas = R.run_tests(CFG, v)
    with tempfile.TemporaryDirectory() as tmp:
        R.figure(CFG, v, areas, overall, "all", 100, "top5", os.path.join(tmp, "f.png"))
        assert os.listdir(tmp)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok:", name)
