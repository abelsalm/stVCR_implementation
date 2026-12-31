"""How much do genes tell a cell about its position?  Mutual information, then decoding in held-out follicles."""
from common import *
from joblib import Parallel, delayed
rng = np.random.default_rng(3); c, X, T, genes = load(); ok = c.ok.values & (c.rel > -.1).values & (c.rel < 1.2).values; out = {}
def mi(a, b, na, nb):
    p = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float); p /= p.sum(); q = p.sum(1, keepdims=True) * p.sum(0); m = p > 0; return (p[m] * np.log2(p[m] / q[m])).sum()
def shuffled(pos, hf):                       # shuffle positions inside each follicle: keeps follicle effects, kills pattern
    o = np.lexsort((rng.random(len(pos)), hf)); s = np.empty_like(pos); s[np.argsort(hf, kind="stable")] = pos[o]; return s
def info(m, pos, nb=10, B=5):
    q = np.quantile(pos[m], np.linspace(0, 1, nb + 1)[1:-1]); p = np.searchsorted(q, pos[m]); hf = pd.factorize(c.HF[m])[0]; g = np.minimum(T[m], 5).astype(int); sh = [shuffled(p, hf) for _ in range(B)]
    return np.array([mi(g[:, j], p, 6, nb) - np.mean([mi(g[:, j], s, 6, nb) for s in sh]) for j in range(g.shape[1])])
rel, r = c.rel.values, (c.r / c.groupby(["HF", np.clip((c.rel * 8).astype(int), 0, 8)]).r.transform("max")).values
wt = (c.Group == "WT").values; tab = pd.DataFrame({"gene": genes, "mean": T[ok & wt].mean(0)})
tab["WT_depth"] = info(ok & wt, rel); tab["WT_radius"] = info(ok & wt, r); tab["KO_depth"] = info(ok & ~wt, rel)
for w in range(5): tab[f"WT_w{w}"] = info(ok & wt & (c.w == w).values, rel, B=3)
for s in sorted(c.Sample.unique()): tab[s] = info(ok & (c.Sample == s).values, rel, B=3)
inside = np.zeros(len(genes)); tot = 0                    # information left once the cell type is known
for k in ORDER:
    m = ok & wt & (c.Structure == k).values; inside += m.sum() * info(m, rel, B=3); tot += m.sum()
tab["WT_within_type"] = inside / tot
lab = pd.Categorical(c.Structure, ORDER).codes.astype(int); m = ok & wt; p = np.searchsorted(np.quantile(rel[m], np.linspace(0, 1, 11)[1:-1]), rel[m]); hf = pd.factorize(c.HF[m])[0]
out["type_bits"] = mi(lab[m], p, 16, 10) - np.mean([mi(lab[m], shuffled(p, hf), 16, 10) for _ in range(5)]); print("cell type label alone carries", round(out["type_bits"], 3), "bits of a possible", round(np.log2(10), 2))
tab = tab.sort_values("WT_depth", ascending=False); tab.to_csv(OUT + "tables/positional_information.csv", index=False); print(tab.head(25).round(3).to_string()); print("most radial\n", tab.sort_values("WT_radius", ascending=False).head(10)[["gene", "WT_depth", "WT_radius"]].round(3).to_string())
print("rank agreement between mice (spearman)\n", tab[sorted(c.Sample.unique())].corr("spearman").round(2).to_string()); out["mi"] = tab.round(4).to_dict("list"); save("positional", out)
