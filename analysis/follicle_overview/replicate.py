"""Does the independent 2024 table (81 genes) tell the same story?"""
from common import *
import statsmodels.api as sm
from scipy.stats import spearmanr
rng = np.random.default_rng(6); out = {}
def mi(a, b, na, nb):
    p = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float); p /= p.sum(); q = p.sum(1, keepdims=True) * p.sum(0); m = p > 0; return (p[m] * np.log2(p[m] / q[m])).sum()
O = load("old"); N = load("new"); n = 10
def info(c, T, genes, m, use):
    rel = c.rel.values; m = m & (rel > -.1) & (rel < 1.2); p = np.searchsorted(np.quantile(rel[m], np.linspace(0, 1, 11)[1:-1]), rel[m]); hf = pd.factorize(c.HF[m])[0]; r = []
    sh = []
    for _ in range(4): o = np.lexsort((rng.random(len(p)), hf)); s = np.empty_like(p); s[np.argsort(hf, kind="stable")] = p[o]; sh.append(s)
    for g in use: v = np.minimum(T[m, genes.index(g)], 5).astype(int); r.append(mi(v, p, 6, 10) - np.mean([mi(v, s, 6, 10) for s in sh]))
    return np.array(r)
use = [g for g in O[3] if g in N[3]]; a = info(O[0], O[2], O[3], O[0].ok.values, use); b = info(N[0], N[2], N[3], (N[0].ok & (N[0].Group == "WT")).values, use)
t = pd.DataFrame(dict(gene=use, old=a, new=b)).sort_values("new", ascending=False); t.to_csv(OUT + "tables/replication_information.csv", index=False); print("shared genes", len(use), "information about depth old vs new, spearman", round(spearmanr(a, b)[0], 3)); print(t.head(12).round(3).to_string()); out["info"] = t.to_dict("list"); out["info_rho"] = spearmanr(a, b)[0]
for k, (c, _, _, _) in dict(old=O, new=N).items():
    c = c[c.Group != "KO"]; h = c.groupby("HF").agg(pt=("pt", "first"), n=("cell", "size"), L=("L", "first")); r = sm.OLS(np.log2(h.n), sm.add_constant(h.pt)).fit(); q = sm.OLS(np.log(h.n), sm.add_constant(np.log(h.L))).fit(); print(k, "follicles", len(h), "doublings per pt", r.params.iloc[1].round(2), r.conf_int().iloc[1].round(2).tolist(), "| cells ~ L^a", q.params.iloc[1].round(2), q.conf_int().iloc[1].round(2).tolist()); out[k] = dict(doublings=r.params.iloc[1], allom=q.params.iloc[1], pt=h.pt.tolist(), n=h.n.tolist(), L=h.L.round(1).tolist())
save("replicate", out)
