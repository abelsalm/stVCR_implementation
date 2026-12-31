"""Read both tables once, define length and relative depth, thin the counts, cache."""
from common import *
os.makedirs(OUT + "cache", exist_ok=True)
rng = np.random.default_rng(0)
for k, f in FILES.items():
    d = pd.read_csv(DATA + f, sep="\t", low_memory=False)
    d = d.loc[:, [c for c in d.columns if not c.startswith("Unnamed")]]
    if k == "old":                                   # cells assigned to several follicles: ambiguous, removed
        d = d[~d.duplicated("cell", keep=False)]; d["Sample"] = "old"; d["Group"] = "WT?"
    d = d.reset_index(drop=True); genes = [c for c in d.columns if c not in META]
    X = d[genes].to_numpy(np.int64); n = THIN[k]; tot = X.sum(1)
    T = np.zeros(X.shape, np.uint8)
    for i in np.where(tot >= n)[0]: T[i] = rng.multivariate_hypergeometric(X[i], n)
    c = d[[m for m in META if m in d]].rename(columns={"Pseudotime": "pt", "transformedZ": "depth", "transformedX": "X", "transformedY": "Y", "Adj_transformedZ": "adj"})
    c["total"] = tot; c["ngenes"] = (X > 0).sum(1); c["ok"] = tot >= n
    kc = c[c.CellType == "Keratinocyte"]
    c["L"] = c.HF.map(kc.groupby("HF").depth.quantile(.98)); c["Ladj"] = c.HF.map(kc.groupby("HF").adj.quantile(.98))
    c["rel"] = c.depth / c.L; c["tip"] = c.L - c.depth; c["r"] = np.hypot(c.X, c.Y); c["w"] = window(c.pt)
    c.to_parquet(f"{OUT}cache/{k}_cells.parquet"); np.savez_compressed(f"{OUT}cache/{k}_counts.npz", X=X.astype(np.uint16), T=T, genes=np.array(genes))
    h = c.groupby("HF").agg(pt=("pt", "first"), L=("L", "first"), Ladj=("Ladj", "first"), n=("cell", "size"))
    fit = c.groupby("HF").apply(lambda g: pd.Series(list(np.polyfit(g.depth, g.adj, 1)) + [np.corrcoef(g.depth, g.adj)[0, 1] ** 2]), include_groups=False)
    print(k, len(c), "cells; usable after thinning", round(c.ok.mean(), 3), "| max count", X.max(), "| cells/follicle min", h.n.min())
    print("adjusted depth = a*depth+b, slope quantiles", fit[0].quantile([.02, .25, .5, .75, .98]).round(2).tolist(), "offset", fit[1].quantile([.02, .5, .98]).round(1).tolist(), "R2 min", fit[2].min().round(4))
    print("spearman pt~L raw", h.pt.corr(h.L, method="spearman").round(3), "adjusted", h.pt.corr(h.Ladj, method="spearman").round(3), "| depth vs native z", c.groupby("HF").apply(lambda g: g.depth.corr(g.z), include_groups=False).describe()[["mean", "min"]].round(3).tolist())
    if k == "new":
        q = c.assign(m=X[:, [genes.index("Hmgb2")]].ravel()); print("per sample\n", c.groupby("Sample").agg(tx=("total", "median"), ok=("ok", "mean"), surf=("depth", lambda s: s.quantile(.02))).round(2).to_string())
