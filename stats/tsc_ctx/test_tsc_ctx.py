"""Self-contained tests (no real data):  python -m stats.tsc_ctx.test_tsc_ctx"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.spatial import cKDTree

from stats.tsc_ctx import common as C
from stats.tsc_ctx import extract, models, tables


def test_models():
    rng = np.random.default_rng(0)
    g = np.array([0] * 8 + [1] * 8)
    batch = np.array([0] * 3 + [1] * 5 + [0] * 3 + [1] * 5)
    y = rng.normal(size=16) + 0.8 * g + 3 * batch
    a, b = y[(g == 0)], y[(g == 1)]
    w = sps.ttest_ind(b, a, equal_var=False)
    f = models.fit(y, g)
    assert np.isclose(f["p"], w.pvalue) and np.isclose(f["effect"], b.mean() - a.mean())
    ci = w.confidence_interval()
    assert np.allclose([f["ci_lo"], f["ci_hi"]], [ci.low, ci.high])

    # batch-adjusted effect = partial regression of y on group
    f = models.fit(y, g, batch)
    ry = y - np.array([y[batch == v].mean() for v in batch])
    rg = g - np.array([g[batch == v].mean() for v in batch])
    assert np.isclose(f["effect"], (ry @ rg) / (rg @ rg)) and f["df"] == 13
    # a batch shift must not change it
    f2 = models.fit(y + 100 * batch, g, batch)
    assert np.isclose(f["p"], f2["p"])

    # permutation: perfectly separated 5 vs 5 gives the smallest possible p, 2/252
    ys = np.r_[np.arange(5.0), np.arange(5.0) + 100]
    gs = np.array([0] * 5 + [1] * 5)
    assert np.isclose(models.permutation_p(ys, gs), 2 / 252)
    ys2 = np.r_[ys, np.arange(3.0), np.arange(3.0) + 100]
    gs2, bs2 = np.r_[gs, [0] * 3, [1] * 3], np.r_[[1] * 10, [0] * 6]
    assert np.isclose(models.permutation_p(ys2, gs2, bs2), 2 / (252 * 20))

    p = np.array([0.01, 0.04, np.nan, 0.03])
    q = models.benjamini_hochberg(p)
    assert np.allclose(q[[0, 1, 3]], sps.false_discovery_control([0.01, 0.04, 0.03])) and np.isnan(q[2])

    yo = np.r_[rng.normal(size=5), rng.normal(size=5)]
    yo[2] += 50
    _, po = models.studentized_outliers(yo, gs)
    assert po[2] < 1e-4 and (np.delete(po, 2) > 0.01).all()


def test_false_positive_rate():
    """Null data: the batch model must reject at about alpha."""
    rng = np.random.default_rng(1)
    g = np.array([0] * 8 + [1] * 8)
    batch = np.array([0] * 3 + [1] * 5 + [0] * 3 + [1] * 5)
    hits = np.mean([models.fit(rng.normal(size=16) + 2 * batch, g, batch)["p"] < 0.05 for _ in range(3000)])
    assert 0.035 < hits < 0.065, hits


def test_classes():
    assert C.parse_class("neuron_GFP_Olig2_RFP_Sox9") == ("neuron", "GFP_RFP", 1, 1)
    assert C.parse_class("glia_RFP") == ("glia", "RFP", 0, 0)
    for bad in ("glia", "neuron_Sox9", "glia_GFP_NeuN"):
        try:
            C.parse_class(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert C.type_4ch("neuron", 1, 0) == "astro" and C.type_4ch("neuron", 1, 1) == "progenitor"
    assert C.type_4ch("glia", 0, 0) == "glia_neg" and C.type_4ch("neuron", 0, 1) == "oligo"
    assert C.type_3ch("neuron", 0) == "non_glia_Sox9neg"
    assert C.type_4ch_strict("neuron", 1, 1) == "non_glia"


def _add_acronyms(node):
    node["acronym"] = node["name"]
    for child in node["children"]:
        _add_acronyms(child)


def test_regions():
    tree = {"msg": [{"id": 1, "name": "root", "children": [
        {"id": 10, "name": "plate", "children": [
            {"id": 11, "name": "A", "children": [{"id": 111, "name": "A1", "children": []}]},
            {"id": 12, "name": "B", "children": [{"id": 121, "name": "bulb", "children": []}]},
            {"id": 13, "name": "other", "children": []}]},
        {"id": 20, "name": "out", "children": []}]}]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "o.json")
        _add_acronyms(tree["msg"][0])
        with open(path, "w") as f:
            json.dump(tree, f)
        r = C.Regions(dict(ontology_json=path, exclude_ids=[121],
                           regions=dict(primary={"P": 10}, sub={"A": 11, "B": 12})))
    assert r.names == ["A", "B", "P_other"]
    assert r.code([11, 111, 12, 121, 13, 10, 20, 0, 999]).tolist() == [1, 1, 2, 0, 3, 3, 0, 0, 0]


def test_primary_is_sum():
    cfg = dict(regions=dict(primary={"P": 1}, sub={"A": 2, "B": 3}))
    d = pd.DataFrame(dict(region=["A", "B", "P_other", "A"], soma=["x", "x", "x", "y"], n=[1, 2, 4, 8]))
    out = tables.with_primary(cfg, d, ["n"])
    assert out[(out.region == "P") & (out.soma == "x")]["n"].item() == 7
    assert out[(out.region == "P") & (out.soma == "y")]["n"].item() == 8
    assert "P_other" not in set(out.region)


def test_chance_correction():
    """Cells with known true states, plus independent chance hits, come back."""
    rng = np.random.default_rng(2)
    n = 400000
    true = rng.choice(4, size=n, p=[0.6, 0.2, 0.05, 0.15])
    noise, moved = (rng.choice(4, size=n, p=[0.75, 0.12, 0.08, 0.05]) for _ in range(2))
    s = ((true & 1) | (noise & 1)).astype(int)
    o = ((true >> 1) | (noise >> 1)).astype(int)

    def table(a, b, **extra):
        t = pd.DataFrame(dict(sox9=a, olig2=b)).value_counts().rename("n").reset_index()
        return t.assign(region="P", soma="neuron", color="GFP", **extra)

    ch = table(moved & 1, moved >> 1, shift="+x")
    out = tables.correct_for_chance(table(s, o), ch, four=True)
    got = out.set_index(["sox9", "olig2"])["n"] / n
    for key, want in {(0, 0): 0.6, (1, 0): 0.2, (0, 1): 0.05, (1, 1): 0.15}.items():
        assert abs(got[key] - want) < 0.005, (key, got[key], want)
    out3 = tables.correct_for_chance(table(s, o), ch, four=False)
    assert abs(out3.loc[out3.sox9 == 1, "n"].sum() / n - 0.35) < 0.005


def test_matching_rule():
    # cell 0: one gate; cell 1: two gates (GFP and RFP), nucleus must pass both
    gate_box = np.array([[0, 0, 40, 40], [100, 100, 140, 140], [103, 100, 143, 140]], float)
    gate_cell, gate_n = np.array([0, 1, 1]), np.array([1, 2])
    gate_z = np.array([[5, 7], [5, 7]], float)

    def run(x, y, z, shift=(0, 0)):
        t = np.array([[x - 5, y - 5, x + 5, y + 5, z, z]], float)
        tree = cKDTree((t[:, :2] + t[:, 2:4]) / 2)
        return extract.positive_cells(gate_box, gate_cell, gate_n, gate_z, t, tree,
                                      np.array(shift, float), 0.35).tolist()

    assert run(20, 20, 6) == [True, False]
    assert run(20, 20, 8) == [False, False]             # outside z
    assert run(34, 20, 6) == [False, False]             # too far from the centre
    assert run(121, 120, 6) == [False, True]
    assert run(111, 120, 6) == [False, False]           # inside the GFP gate only
    assert run(60, 20, 6, shift=(-40, 0)) == [True, False]


def test_pairing_rule():
    s = np.array([[0, 0, 10, 10, 3, 4], [50, 50, 60, 60, 3, 4]], float)
    o = np.array([[1, 1, 9, 9, 4, 5], [50, 50, 60, 60, 8, 9]], float)
    assert extract.paired_fraction(s, o, 0.7, np.zeros(2)).tolist() == [True, False]
    assert extract.paired_fraction(s, o, 0.7, np.array([40.0, 0])).tolist() == [False, False]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok:", name)
