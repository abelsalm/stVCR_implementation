"""Read a cell's depth from its genes, in mice the decoder has never seen."""
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as GB
import sys
rng = np.random.default_rng(4); c, X, T, genes = load(); ok = c.ok.values & (c.rel > -.1).values & (c.rel < 1.2).values; from scipy.spatial import cKDTree
Fx = {1: T.astype(np.float32)}; P = c[["X", "Y", "depth"]].values
for k in [5, 20]:
    A = np.zeros(T.shape, np.float32)
    for _, ix in c.groupby("HF").indices.items():
        ix = ix[ok[ix]]
        if len(ix) > k: A[ix] = T[ix[cKDTree(P[ix]).query(P[ix], k)[1]]].mean(1)
    Fx[k] = A
ptv = c.pt.values[:, None]; lab = pd.Categorical(c.Structure, ORDER).codes; onehot = np.eye(16, dtype=np.float32)[lab]; wts = ["WT1", "WT2", "WT3"]; S = c.Sample.values; L = c.L.values; rel = c.rel.values
def fit(F, tr, it=200): return GB(max_iter=it, learning_rate=.1, max_leaf_nodes=31, loss="absolute_error", random_state=0).fit(F[tr], rel[tr])
sets = {"nothing (always guess the middle)": None, "cell type only": onehot, "genes, one cell": Fx[1], "genes, average of 5 neighbours": Fx[5], "genes, average of 20 neighbours": Fx[20], "genes and age, one cell": np.hstack([Fx[1], ptv]), "genes and age, 20 neighbours": np.hstack([Fx[20], ptv])}
out = {}; keep = {}
for nme, F in sets.items():
    p = np.full(len(c), np.nan); pk = np.full((3, len(c)), np.nan)
    for i, s in enumerate(wts):                           # leave one WT mouse out; the KO mice are predicted by the same three decoders
        tr = np.where(ok & np.isin(S, wts) & (S != s))[0]; te = ok & ((S == s) | (c.Group == "KO").values)
        if F is None: q = np.full(te.sum(), np.median(rel[tr]))
        else: q = fit(F, tr).predict(F[te])
        full = np.full(len(c), np.nan); full[te] = q; m = ok & (S == s); p[m] = full[m]; pk[i] = full
    ko = ok & (c.Group == "KO").values; p[ko] = pk[:, ko].mean(0); e = (p - rel) * L; keep[nme] = p; m = ok & (c.Group == "WT").values
    f = lambda q: np.nanmedian(np.abs(e[q])); out[nme] = dict(WT=f(m), KO=f(ko), WT_rel=np.nanmedian(np.abs((p - rel)[m])), byw={q: [f(ok & (c.Group == q).values & (c.w == w).values) for w in range(5)] for q in ["WT", "KO"]}, mice={s: f(ok & (S == s)) for s in sorted(set(S))}, bydepth=[f(m & (rel >= a / 10) & (rel < (a + 1) / 10)) for a in range(10)])
    print(f"{nme}: median error WT {out[nme]['WT']:.1f} um ({out[nme]['WT_rel']:.3f} of length), KO {out[nme]['KO']:.1f} um", "| by window WT", np.round(out[nme]["byw"]["WT"], 1), "| mice", {k: round(v, 1) for k, v in out[nme]["mice"].items()}, flush=True)
# decoding map: true versus decoded position, average of 20 neighbours
def dmap(p, m): H = np.histogram2d(rel[m], np.clip(p[m], 0, .999), bins=20, range=[[0, 1], [0, 1]])[0]; return (H / H.sum(1, keepdims=True)).round(3)
KEY = "genes, one cell"; KEY20 = "genes and age, 20 neighbours"
out["map1"] = dmap(keep[KEY], ok & (c.Group == "WT").values); out["map20"] = dmap(keep[KEY20], ok & (c.Group == "WT").values)
# displacement in KO: signed error by depth and structure, relative to held-out WT mice; mouse is the unit
sh = {}
for w in ["all"]:
    b = np.clip((rel * 10).astype(int), 0, 9); e = keep[KEY] - rel; z = pd.DataFrame(dict(b=b, S=S, e=e))[ok].groupby(["b", "S"]).e.median().unstack(); print("signed error (decoded - true, fraction of length)\n", z.round(3).to_string()); sh["depth"] = z.to_dict("list")
out["shift"] = sh; save("decode", out)
