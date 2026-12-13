"""Self-contained tests (no real data):  python -m stats.tsc_ctx.test_density_groups"""
import os
import tempfile

import numpy as np
import pandas as pd

from stats.tsc_ctx import density_groups as G
from stats.tsc_ctx.test_density_map import fake

CFG = dict(groups=dict(control="FW", case="FF"), classes=["all"], hotspot_top=0.05, alpha=0.05,
           samples={f"{g}{i}": dict(group=g) for g in ("FW", "FF") for i in range(5)})


def values(shift=0.0, seed=0, small=None):
    rng = np.random.default_rng(seed)
    rows = []
    for s, v in CFG["samples"].items():
        for level, units in (("plate", ["plate"]), ("area", list("ABCDEF")), ("layer", ["L1", "L5"])):
            for k, u in enumerate(units):
                x = 2 ** (k + rng.normal(0, 0.1) + (shift if u == "B" and v["group"] == "FF" else 0))
                rows.append(dict(sample=s, group=v["group"], cls="all", sigma="100", sigma_um=100, level=level, unit=u,
                                 volume_mm3=0.01 if (s, u) == small else 1.0, n_cells=100, mean=x, p90=x, p90_relative=x,
                                 hotspot_share=0.2 if u == "F" else 0.0, cells_in_hotspot=0.2))
    d = pd.DataFrame(rows)
    d["cells_in_hotspot"] += rng.uniform(0, 0.01, len(d))
    return d


def test_sample_values():
    s = fake(0.06, 0.02)
    s.cfg.update(classes=["all"], samples=dict(fake=dict(group="FW")))
    t = pd.DataFrame(G.sample_values(s, 100, "100", 0.05)).set_index(["level", "unit"])
    c = s.counts("all")
    assert t.loc[("area", "A"), "n_cells"] == c[(s.area == 1) & s.plate].sum()
    assert abs(t.loc[("plate", "plate"), "hotspot_share"] - 0.05) < 0.001
    assert t.loc[("area", "A"), "hotspot_share"] > 0.08 and t.loc[("area", "B"), "hotspot_share"] < 0.02
    assert t.loc[("area", "A"), "p90_relative"] > 1 > t.loc[("layer", "L2/3"), "mean"] / t.loc[("plate", "plate"), "mean"]


def test_relative_ignores_overall_density():
    rel = []
    for k in (1, 3):
        s = fake(0.06 * k, 0.02 * k)
        s.cfg.update(classes=["all"], samples=dict(fake=dict(group="FW")))
        rel.append(pd.DataFrame(G.sample_values(s, 100, "100", 0.05)).set_index("unit").loc["A", "p90_relative"])
    assert abs(rel[0] / rel[1] - 1) < 0.1, rel


def test_small_area_is_dropped_in_every_brain():
    v = G.usable(values(small=("FW2", "C")))
    assert "C" not in set(v.unit) and {"A", "B"} <= set(v.unit)


def test_planted_difference():
    v = values(shift=1.0)
    r = G.run_tests(CFG, v).query("level == 'area' and metric == 'p90_relative'").set_index("unit")
    assert r.m_family.eq(6).all() and abs(r.loc["B", "ratio"] - 2) < 0.4
    assert r.loc["B", "p_adj"] < 0.01 and abs(r.loc["B", "p_perm"] - 2 / 252) < 1e-9
    assert (r.drop("B").p_adj > 0.05).all()
    p = G.patterns(CFG, v).set_index("level")
    assert abs(p.loc["area", "p_perm"] - 2 / 252) < 1e-9 and p.loc["layer", "p_perm"] > 0.02


def test_pattern_test_is_calibrated():
    g = np.r_[np.zeros(5, int), np.ones(5, int)]
    p = [G.pattern_test(np.random.default_rng(i).normal(size=(10, 12)), g)[1] for i in range(200)]
    assert 0.01 <= np.mean(np.array(p) <= 0.05) <= 0.10


def test_recurrence_and_figures():
    v = values()
    rec = G.recurrence(CFG, v)
    f = rec[(rec.level == "area") & (rec.unit == "F")].iloc[0]
    assert f.n_brains_over == 10 and f.n_over_FF == 5 and abs(f.enrichment_mean - 4) < 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        G.heatmap(CFG, v, rec, "100", "all", os.path.join(tmp, "h.png"))
        G.forest(CFG, G.run_tests(CFG, v), "100", "all", os.path.join(tmp, "f.png"))
        assert len(os.listdir(tmp)) == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok:", name)
