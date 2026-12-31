"""How follicles grow, how composition changes, and what pseudotime really encodes."""
from common import *
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(1); c, X, T, genes = load(); gi = {g: i for i, g in enumerate(genes)}
c["cyc"] = np.where(c.ok & (c.Structure == "Matrix"), T[:, [gi[g] for g in CYCLE]].sum(1), np.nan)
S = pd.crosstab(c.HF, c.Structure)[ORDER]
g = c.groupby("HF"); h = g.agg(pt=("pt", "first"), Group=("Group", "first"), Sample=("Sample", "first"), n=("cell", "size"), L=("L", "first"), Ladj=("Ladj", "first"), tx=("total", "median"), cyc=("cyc", "mean"))
kc = c[c.CellType == "Keratinocyte"]
h["ker"] = kc.groupby("HF").size(); h["bulbr"] = kc[kc.rel > .75].groupby("HF").r.quantile(.9); h["neckr"] = kc[(kc.rel > .3) & (kc.rel < .5)].groupby("HF").r.quantile(.9)
h.join(S).to_csv(OUT + "tables/follicles.csv")
grid = np.linspace(0, 1, 26)
def trend(x, y, B=200, frac=.45):
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(y); x, y = x[m], y[m]; lo, hi = np.quantile(x, [.01, .99]); gr = grid[(grid >= lo) & (grid <= hi)]
    f = lambda i: lowess(y[i], x[i], frac=frac, it=0, xvals=gr)   # it=0: plain local average; the robust version erases rare cell types
    b = np.array([f(rng.integers(0, len(x), len(x))) for _ in range(B)])
    return dict(x=gr, y=f(np.arange(len(x))), lo=np.nanquantile(b, .025, 0), hi=np.nanquantile(b, .975, 0))
out = {"follicles": h.reset_index().to_dict("list"), "trend": {}, "frac": {}, "count": {}}
for q in ["WT", "KO"]:
    s = h[h.Group == q]; f = S.loc[s.index].div(s.n, axis=0)
    out["trend"][q] = {k: trend(s.pt, s[k]) for k in ["n", "L", "tx", "cyc", "bulbr", "neckr"]}
    out["frac"][q] = {k: trend(s.pt, f[k], 100) for k in ORDER}; out["count"][q] = {k: trend(s.pt, S.loc[s.index, k], 100) for k in ORDER}
# growth law: number of cells versus length; exponential rate versus pseudotime
import statsmodels.api as sm
def slope(x, y, cl):
    r = sm.OLS(y, sm.add_constant(x)).fit(); return [r.params[1], *r.conf_int()[1], r.rsquared]
for q in ["WT", "KO"]:
    s = h[h.Group == q]; print(q, "cells ~ length^a : a, CI, R2", np.round(slope(np.log(s.L.values), np.log(s.ker.values), None), 3), "| doublings of cells per unit pt", np.round(slope(s.pt.values, np.log2(s.n.values), None), 3))
    out[f"allometry_{q}"] = slope(np.log(s.L.values), np.log(s.ker.values), None); out[f"doublings_{q}"] = slope(s.pt.values, np.log2(s.n.values), None)
# per structure: onset and growth, WT
on = {}
for k in ORDER:
    s = h[h.Group == "WT"]; y = S.loc[s.index, k]; o = s.pt.sort_values().index; run = (y[o] >= 5).rolling(25, center=True).mean(); a = s.pt[o][run >= .5]
    ea, la = y[(s.pt < .25)].mean(), y[(s.pt > .75)].mean(); on[k] = dict(onset=a.iloc[0] if len(a) else np.nan, early=ea, late=la, fold=la / max(ea, .1))
print("onset (half of follicles have 5+ cells), mean cells per follicle early (<0.25) and late (>0.75)\n", pd.DataFrame(on).T.round(2).to_string()); out["onset"] = on
# what is pseudotime made of? predict it in held-out mice
ker = c.CellType == "Keratinocyte"; lx = np.log1p(T.astype(float)); ok = c.ok.values
E1 = pd.DataFrame(lx[ok], columns=genes).groupby(c.HF[ok].values).mean().loc[h.index]
ES = pd.concat([pd.DataFrame(lx[ok & (c.Structure == k)], columns=[f"{k}:{g}" for g in genes]).groupby(c.HF[ok & (c.Structure == k)].values).mean().reindex(h.index) for k in ["Upper_bulge", "Upper_fibroblast", "DC/DP", "Matrix", "Epi-suprabasal"]], axis=1); ES = ES.fillna(ES.mean())
size = np.log(h[["L", "ker"]]); comp = np.log((S + .5).div(h.n, axis=0))
feats = {"length and cell number": size, "cell type composition": comp, "average gene expression": E1, "expression inside fixed cell types": ES, "all together": pd.concat([size, comp, E1], axis=1)}
R = {}
for nme, F in feats.items():
    p = pd.Series(np.nan, h.index)
    for sm_ in h.Sample.unique():
        tr = h.Sample != sm_; mdl = make_pipeline(StandardScaler(), *([SplineTransformer(4, degree=3)] if F.shape[1] < 20 else []), RidgeCV(np.logspace(-1, 5, 25))); mdl.fit(F[tr], h.pt[tr]); p[~tr] = mdl.predict(F[~tr])
    e = (p - h.pt); R[nme] = dict(R2=1 - (e ** 2).sum() / ((h.pt - h.pt.mean()) ** 2).sum(), mae=e.abs().median(), bias={s_: e[h.Sample == s_].median() for s_ in sorted(h.Sample.unique())}, pred=p.round(3).tolist())
    print("pseudotime from", nme, "R2 %.3f median error %.3f" % (R[nme]["R2"], R[nme]["mae"]), {k: round(v, 3) for k, v in R[nme]["bias"].items()})
out["ptpred"] = R
# beyond size: does expression still know the age among follicles of the same size?
rs = lambda y, F: y - lowess(y, F, frac=.4, return_sorted=False)
a = rs(h.pt.values, np.log(h.L.values)); b = rs(np.array(R["average gene expression"]["pred"]), np.log(h.L.values)); print("partial correlation pseudotime ~ expression-predicted, given length:", np.corrcoef(a, b)[0, 1].round(3)); out["partial_given_length"] = np.corrcoef(a, b)[0, 1]
# are the mice alike in age coverage and size at given age
res = np.log2(h.n) - lowess(np.log2(h.n), h.pt, frac=.4, return_sorted=False); rl = np.log2(h.L) - lowess(np.log2(h.L), h.pt, frac=.4, return_sorted=False)
t = pd.DataFrame(dict(S=h.Sample, cells=res, length=rl)).groupby("S").mean(); print("log2 excess of cells and length at equal pseudotime\n", t.round(3).to_string()); out["size_at_age"] = t.to_dict()
save("growth", out)
