"""Shared definitions for the 3DEEP-FISH hair follicle overview.

Vocabulary used everywhere
  pt     pseudotime: inferred developmental age, 0 to 1, ONE value per follicle
  depth  transformedZ, micrometres below the skin surface along the straightened follicle
  L      follicle length: 98th percentile of keratinocyte depth in that follicle
  rel    depth / L (0 = skin surface, 1 = tip of the follicle)
  tip    L - depth, distance to the growing tip
  T      "thinned" counts: every cell is randomly reduced to the same number of transcripts, so that a gene
         cannot look patterned only because cells at some depth were measured better
"""
import json, os
import numpy as np, pandas as pd

DATA = "/data-master/biodata/3DEEP_FISH_follicles/"
OUT = os.environ.get("OVERVIEW_OUT", "/data-master/runs/2026-12-31-follicle-overview/")
FILES = {"new": "20260710.4D_Organogenesis_Cell_Count_Table.224genes.tsv",
         "old": "20241212.4D_Organogenesis_Cell_Count_Table.81genes.tsv"}
META = "cell HF x y z transformedX transformedY transformedZ Adj_transformedZ Pseudotime CellType Structure Sample Group".split()
THIN = {"new": 20, "old": 10}
ORDER = ["Epi-suprabasal", "uHF-basal", "uHF-supra", "Upper_bulge", "Lower_bulge", "ORS", "Matrix", "IRS", "mCP", "Hairshaft",
         "DC/DP", "Upper_fibroblast", "Lower_fibroblast", "Epidermal_melanocyte", "Bulge_melanocyte", "Bulb_melanocyte"]
WINDOWS = [0, .2, .35, .5, .7, 1.0]          # five developmental windows used for summaries
WNAMES = ["0-0.2", "0.2-0.35", "0.35-0.5", "0.5-0.7", "0.7-1"]
CYCLE = ["Ube2c", "Rrm2"]                    # division genes; Cdc20 left out: it is detected everywhere (see check_division.py)
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))


def load(which="new"):
    c = pd.read_parquet(f"{OUT}cache/{which}_cells.parquet")
    z = np.load(f"{OUT}cache/{which}_counts.npz", allow_pickle=False)
    return c, z["X"], z["T"], [str(g) for g in z["genes"]]


def window(pt):
    return np.clip(np.digitize(pt, WINDOWS[1:-1]), 0, 4)


def save(name, obj):
    def f(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray): return clean(o.tolist())
        raise TypeError(type(o))
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o): return None
        if isinstance(o, np.ndarray): return clean(o.tolist())
        if isinstance(o, np.floating): return clean(float(o))
        return o
    json.dump(clean(obj), open(f"{OUT}tables/{name}.json", "w"), default=f)


def bh(p):
    """Benjamini-Hochberg false discovery rate."""
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.empty_like(q); r[o] = np.minimum.accumulate(q[::-1])[::-1]; return np.clip(r, 0, 1)
