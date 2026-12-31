"""Foxn1-deficient versus normal, at equal pseudotime, with the MOUSE as the unit (3 versus 3)."""
from common import *
from itertools import combinations
from scipy.stats import ttest_ind
from sklearn.preprocessing import SplineTransformer
c, X, T, genes = load(); h = c.groupby("HF").agg(pt=("pt", "first"), S=("Sample", "first"), G=("Group", "first"), n=("cell", "size")); SM = ["WT1", "WT2", "WT3", "KO1", "KO2", "KO3"]; out = {}
lo, hi = max(h[h.G == q].pt.quantile(.02) for q in ["WT", "KO"]), min(h[h.G == q].pt.quantile(.98) for q in ["WT", "KO"]); h = h[(h.pt >= lo) & (h.pt <= hi)]; print("common age range", round(lo, 3), round(hi, 3), h.groupby("S").size().to_dict())
def bymouse(Y, w, h_):                     # remove the age trend (common curve + one shift per mouse), return the shifts
    B = SplineTransformer(4, degree=3, include_bias=False).fit_transform(h_[["pt"]]); D = np.stack([(h_.S == s) for s in SM], 1).astype(float); Z = np.hstack([D, B - B.mean(0)]); sw = np.sqrt(w)[:, None]
    return np.linalg.lstsq(Z * sw, Y * sw, rcond=None)[0][:6]
def test(m):                               # m: 6 mice x features
    d = m[3:].mean(0) - m[:3].mean(0); p = ttest_ind(m[3:], m[:3], axis=0).pvalue; sep = (m[3:].min(0) > m[:3].max(0)) | (m[3:].max(0) < m[:3].min(0)); return d, p, sep
S = pd.crosstab(c.HF, c.Structure)[ORDER].loc[h.index]; F = np.log2((S + .5).div(h.n, axis=0)); m = bymouse(F.values, h.n.values.astype(float), h); d, p, sep = test(m)
t = pd.DataFrame(dict(structure=ORDER, log2fc=d, p=p, q=bh(p), separated=sep)); t[SM] = m.T; t.to_csv(OUT + "tables/ko_composition.csv", index=False); print(t.round(3).to_string()); out["composition"] = t.to_dict("list")
rows = []
for k in ORDER:
    s = ((c.Structure == k) & c.ok).values; g = c.HF[s]; A = pd.DataFrame(T[s], columns=genes).groupby(g.values).agg("sum"); n = g.value_counts(); hh = h.loc[h.index.intersection(n[n >= 3].index)]
    if hh.S.nunique() < 6 or hh.groupby("S").size().min() < 10: continue
    A = A.loc[hh.index]; w = n[hh.index].values.astype(float); mean = T[s].mean(0); use = mean > .05
    Y = A.values[:, use] / w[:, None]; raw = bymouse(Y, w, hh); M = np.log2(np.maximum(raw, 0) + .02); d, p, sep = test(M)
    rows.append(pd.DataFrame(dict(structure=k, gene=np.array(genes)[use], mean=mean[use], log2fc=d, p=p, sep=sep, **{x: raw[i] for i, x in enumerate(SM)})))
e = pd.concat(rows); e["q"] = bh(e.p); e = e.sort_values("p"); e.to_csv(OUT + "tables/ko_expression.csv", index=False)
big = e[e.sep & (e.log2fc.abs() > .58)]; print("tests", len(e), "q<0.1:", (e.q < .1).sum(), "| mice fully separated and >1.5 fold:", len(big)); print(big.sort_values("log2fc", key=abs, ascending=False).head(45).round(3).to_string())
# how many separated pairs appear when the mice are regrouped at random (every other 3-versus-3 split)
cnt = []
for a in combinations(range(6), 3):
    if 0 not in a or a == (0, 1, 2): continue
    b = [i for i in range(6) if i not in a]; L = np.log2(np.maximum(e[SM].values.T, 0) + .02); dd = L[b].mean(0) - L[list(a)].mean(0); s_ = (L[b].min(0) > L[list(a)].max(0)) | (L[b].max(0) < L[list(a)].min(0)); cnt.append(int((s_ & (abs(dd) > .58)).sum())); print('  regrouping', [SM[i] for i in a], 'vs', [SM[i] for i in b], cnt[-1], e.gene[s_ & (abs(dd) > .58)].value_counts().head(6).to_dict())
print("same count for the 9 wrong groupings of mice:", sorted(cnt)); out.update(n_tests=len(e), n_big=len(big), null=cnt, n_q10=int((e.q < .1).sum()), top=e[e.sep].head(400).round(4).to_dict("list")); save("ko", out)
