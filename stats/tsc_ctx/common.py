"""Config, paths, regions and cell-type definitions shared by extract.py and
run_stats.py."""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from stats.ontology import Ontology  # noqa: E402

DRIVES = {"Y:": "/rsstu/users/a/agrinba/DeepDesign", "X:": "/rsstu/users/t/tekaeser/Chlamydia"}


def to_local(path):
    """X:/... <-> /rsstu/... depending on the machine this runs on."""
    s = str(path).replace("\\", "/")
    for drive, root in DRIVES.items():
        if os.name == "nt":
            if s.startswith(root):
                return drive + s[len(root):]
        elif s[:2].upper() == drive:
            return root + s[2:]
    return s


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("registration_root", "ontology_json", "output_dir"):
        cfg[key] = to_local(cfg[key])
    ctl, case = cfg["groups"]["control"], cfg["groups"]["case"]
    bad = [s for s, v in cfg["samples"].items()
           if v["group"] not in (ctl, case) or v["batch"] not in ("old", "new")]
    if bad:
        raise ValueError(f"bad group/batch for samples {bad}")
    cfg["_path"] = os.path.abspath(path)
    return cfg


def region_names(cfg):
    """-> (primary name, [sub names])."""
    return next(iter(cfg["regions"]["primary"])), list(cfg["regions"]["sub"])


def run_dir(cfg, sample):
    return os.path.join(cfg["registration_root"], sample, cfg["run_subdir"])


def registration_config(cfg, sample):
    """The yaml the registration pipeline saved in its run directory."""
    found = glob.glob(os.path.join(run_dir(cfg, sample), "*.yaml"))
    if len(found) != 1:
        raise FileNotFoundError(f"{sample}: expected one yaml in {run_dir(cfg, sample)}, got {found}")
    with open(found[0], encoding="utf-8") as f:
        reg_cfg = yaml.safe_load(f)
    # Optional: the data moved after the registration saved this yaml.
    for before, after in (cfg.get("path_map") or {}).items():
        d = reg_cfg["cells"]["cell_centroids_dir"]
        if d.startswith(before) and not d.startswith(after):
            reg_cfg["cells"]["cell_centroids_dir"] = after + d[len(before):]
    return reg_cfg


class Regions:
    """Maps CCF ids to one small code: 0 outside the primary region, 1..k its
    sub regions, k+1 inside the primary region but in none of them."""

    def __init__(self, cfg):
        self.primary, self.sub = region_names(cfg)
        ont = Ontology.from_json(cfg["ontology_json"])

        def id_set(i):
            return set(ont.ids[ont.descendants_of([i])].tolist())

        excluded = set().union(*(id_set(i) for i in cfg["exclude_ids"]))
        ids = {name: id_set(i) - excluded for name, i in cfg["regions"]["sub"].items()}
        top = id_set(cfg["regions"]["primary"][self.primary]) - excluded
        for a in ids:
            if not ids[a] <= top:
                raise ValueError(f"region {a} is not inside {self.primary}")
            for b in ids:
                if a < b and ids[a] & ids[b]:
                    raise ValueError(f"regions {a} and {b} overlap")
        self.names = self.sub + [f"{self.primary}_other"]
        code = {}
        for k, name in enumerate(self.sub, start=1):
            code.update({i: k for i in ids[name]})
        for i in top:
            code.setdefault(i, len(self.sub) + 1)
        self._ids = np.array(sorted(code), dtype=np.int64)
        self._codes = np.array([code[i] for i in self._ids], dtype=np.int8)

    def code(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.clip(np.searchsorted(self._ids, ids), 0, len(self._ids) - 1)
        return np.where(self._ids[pos] == ids, self._codes[pos], 0).astype(np.int8)


# ---- cell types ------------------------------------------------------------

COLORS = ["GFP", "RFP", "GFP_RFP"]          # single, single, double-positive MADM
TYPES_4CH = ["astro", "oligo", "progenitor", "glia_neg", "non_glia"]
TYPES_3CH = ["Sox9_pos", "glia_Sox9neg", "non_glia_Sox9neg"]
TYPES_TF = ["Sox9_only", "Olig2_only", "Sox9_Olig2"]

TYPE_LABELS = {
    "astro": "Astro (Sox9+ Olig2-)", "oligo": "Oligo (Sox9- Olig2+)",
    "progenitor": "Progenitor (Sox9+ Olig2+)", "glia_neg": "Glia, Sox9- Olig2-",
    "non_glia": "Non-glia, Sox9- Olig2-", "Sox9_pos": "Sox9+",
    "glia_Sox9neg": "Glia, Sox9-", "non_glia_Sox9neg": "Non-glia, Sox9-",
    "Sox9_only": "Sox9 only", "Olig2_only": "Olig2 only", "Sox9_Olig2": "Sox9 + Olig2",
    "coexp_of_Sox9": "Co-expressing, % of Sox9+", "coexp_of_Olig2": "Co-expressing, % of Olig2+",
}


def parse_class(folder):
    """'neuron_GFP_Olig2_Sox9' -> (soma, color, sox9, olig2)."""
    t = set(re.split(r"[^a-zA-Z0-9]+", folder))
    soma = "glia" if "glia" in t else "neuron" if "neuron" in t else None
    color = "GFP_RFP" if {"GFP", "RFP"} <= t else "GFP" if "GFP" in t else "RFP" if "RFP" in t else None
    if soma is None or color is None or t - {"glia", "neuron", "GFP", "RFP", "Sox9", "Olig2"}:
        raise ValueError(f"unexpected class folder {folder!r}")
    return soma, color, int("Sox9" in t), int("Olig2" in t)


def type_4ch(soma, sox9, olig2):
    if sox9 and olig2:
        return "progenitor"
    if sox9:
        return "astro"
    if olig2:
        return "oligo"
    return "glia_neg" if soma == "glia" else "non_glia"


def type_3ch(soma, sox9):
    """Olig2 is ignored on purpose, so new and old samples are classified alike."""
    if sox9:
        return "Sox9_pos"
    return "glia_Sox9neg" if soma == "glia" else "non_glia_Sox9neg"


def type_4ch_strict(soma, sox9, olig2):
    """Sensitivity: a marker only counts on cells YOLO called glia."""
    return type_4ch(soma, sox9, olig2) if soma == "glia" else "non_glia"


def type_3ch_strict(soma, sox9):
    return type_3ch(soma, sox9) if soma == "glia" else "non_glia_Sox9neg"


def cache_path(cfg, sample, kind):
    return os.path.join(cfg["output_dir"], "cache", f"{sample}_{kind}.csv")


def info_path(cfg, sample):
    return os.path.join(cfg["output_dir"], "cache", f"{sample}_info.json")


def read_info(cfg, sample):
    with open(info_path(cfg, sample), encoding="utf-8") as f:
        return json.load(f)
