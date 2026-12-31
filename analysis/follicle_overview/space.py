"""Gene maps (depth x time), which coordinate the patterns follow, neighbours, left-right symmetry, division."""
from common import *
from scipy.spatial import cKDTree
rng = np.random.default_rng(2); c, X, T, genes = load(); gi = {g: i for i, g in enumerate(genes)}; ok = c.ok.values
lt = np.log1p(T.astype(np.float32)); out = {"genes": genes}
wt = (c.Group == "WT").values
# 1. depth x time maps: mean transcripts out of 20, 10 time bins, 25 bins of 20 um
tb = np.clip((c.pt * 8).astype(int), 0, 7).values; db = np.clip((c.depth / 20).astype(int), 0, 23).values; K = {}
for q in ["WT", "KO"]:
    m = ok & (c.Group == q).values; ix = tb[m] * 24 + db[m]; n = np.bincount(ix, minlength=192); s = np.stack([np.bincount(ix, T[m, j], minlength=192) for j in range(len(genes))])
    K[q] = np.where(n >= 15, s / np.maximum(n, 1), np.nan).round(3); out[f"map_n_{q}"] = n
    st = np.zeros((len(ORDER), 192));
    mm = (c.Group == q).values; na = np.bincount(tb[mm] * 24 + db[mm], minlength=192)
    for a, k in enumerate(ORDER): w_ = mm & (c.Structure == k).values; st[a] = np.bincount(tb[w_] * 24 + db[w_], minlength=192)
    out[f"struct_map_{q}"] = np.where(na >= 15, st / np.maximum(na, 1), np.nan).round(3)
np.savez_compressed(OUT + "tables/gene_maps.npz", WT=K["WT"], KO=K["KO"], genes=genes)
# 2. mean expression per structure, and top markers
M = np.stack([T[ok & (c.Structure == k).values].mean(0) for k in ORDER]); pd.DataFrame(M, ORDER, genes).round(3).to_csv(OUT + "tables/mean_by_structure.csv")
spec = np.log2((M + .02) / (np.stack([(M.sum(0) - M[i]) / (len(ORDER) - 1) for i in range(len(ORDER))]) + .02))
for i, k in enumerate(ORDER): print(k, [f"{genes[j]}({M[i, j]:.2f})" for j in np.argsort(-spec[i] * (M[i] > .1))[:7]])
# 3. which ruler? variance of each gene explained by 20 equal-population bins of each coordinate, WT, follicle bootstrap
def ruler(tag, subset):
    sel = np.where(ok & wt & (c.depth > -20).values & subset)[0]; cc = c.iloc[sel]; G = lt[sel]; keep = np.where(G.mean(0) > .03)[0]; G = G[:, keep]
    def bins(v): return np.clip(np.searchsorted(np.quantile(v, np.linspace(0, 1, 21)[1:-1]), v), 0, 19)
    co = {"surface": bins(cc.depth.values), "tip": bins(cc.tip.values), "relative": bins(cc.rel.values)}
    hf = pd.factorize(cc.HF)[0]; nh = hf.max() + 1
    # per follicle sufficient statistics so the bootstrap is instantaneous
    ss = {}
    for k, b in co.items():
        ix = hf * 20 + b; ss[k] = (np.bincount(ix, minlength=nh * 20).reshape(nh, 20), np.stack([np.bincount(ix, G[:, j], minlength=nh * 20) for j in range(G.shape[1])], 1).reshape(nh, 20, -1))
    n1 = np.bincount(hf); s1 = np.stack([np.bincount(hf, G[:, j]) for j in range(G.shape[1])], 1); s2 = np.stack([np.bincount(hf, G[:, j] ** 2) for j in range(G.shape[1])], 1)
    def r2(w):
        N = w @ n1; mu = w @ s1 / N; V = w @ s2 / N - mu ** 2; o = []
        for k in co: n, s = ss[k]; nb = w @ n; sb = np.tensordot(w, s, 1); o.append(((sb ** 2 / np.maximum(nb, 1)[:, None]).sum(0) / N - mu ** 2) / V)
        return np.array(o)
    R = r2(np.ones(nh)); B = np.array([r2(np.bincount(rng.integers(0, nh, nh), minlength=nh).astype(float)) for _ in range(200)])
    best = R.argmax(0); conf = (B.argmax(1) == best).mean(0); names = list(co)
    ru = pd.DataFrame(R.T, columns=names); ru["gene"] = [genes[j] for j in keep]; ru["best"] = [names[b] for b in best]; ru["conf"] = conf; ru["max"] = R.max(0); ru = ru.sort_values("max", ascending=False)
    ru.to_csv(OUT + f"tables/ruler_by_gene_{tag}.csv", index=False); print(tag, ru.head(14).round(3).to_string()); s = ru[(ru["max"] > .03)]; print("genes with >3% explained", len(s), s.best.value_counts().to_dict(), "| confident >95%:", s[s.conf > .95].best.value_counts().to_dict()); print("mean R2 over those", s[names].mean().round(4).to_dict())
    return ru.round(4).to_dict("list")
LOWER = ["Lower_bulge", "ORS", "Matrix", "IRS", "mCP", "Hairshaft", "DC/DP", "Lower_fibroblast", "Bulb_melanocyte"]
out["ruler"] = ruler("all", np.ones(len(c), bool)); out["ruler_lower"] = ruler("lower", c.Structure.isin(LOWER).values)
# same question for cell type boundaries: median depth of each structure in a follicle versus follicle length
sc = {}
for q in ["WT", "KO"]:
    for k in ORDER:
        z = c[(c.Group == q) & (c.Structure == k)].groupby("HF").agg(d=("depth", "median"), n=("depth", "size"), L=("L", "first"), pt=("pt", "first")); z = z[z.n >= 5]
        if len(z) < 25: continue
        b = np.array([np.polyfit(*z.iloc[rng.integers(0, len(z), len(z))][["L", "d"]].T.values, 1)[0] for _ in range(300)]); a_, i_ = np.polyfit(z.L, z.d, 1)
        sd = dict(surface=(z.d - z.d.mean()).std(), tip=((z.L - z.d) - (z.L - z.d).mean()).std(), relative=((z.d / z.L - (z.d / z.L).mean()) * z.L).std())
        sc[f"{q}|{k}"] = dict(slope=a_, lo=np.quantile(b, .025), hi=np.quantile(b, .975), n=len(z), rel=(z.d / z.L).mean(), icpt=i_, **{f"sd_{x}": v for x, v in sd.items()}, L=z.L.round(1).tolist(), d=z.d.round(1).tolist())
print(pd.DataFrame(sc).T.drop(columns=["L", "d"]).astype(float).round(2).to_string()); out["scaling"] = sc
# 4. neighbours: 6 nearest cells within the follicle, observed over expected (labels shuffled inside each follicle)
lab = pd.Categorical(c.Structure, ORDER).codes.astype(int); P = c[["X", "Y", "depth"]].values; NN = np.zeros((len(c), 6), int); D1 = np.zeros(len(c))
for _, ix in c.groupby("HF").indices.items(): d, j = cKDTree(P[ix]).query(P[ix], 7); NN[ix] = ix[j[:, 1:]]; D1[ix] = d[:, 1]
np.save(OUT + "cache/nn6.npy", NN); print("nearest neighbour distance um, quartiles by window", {WNAMES[w]: np.quantile(D1[c.w == w], [.25, .5, .75]).round(1).tolist() for w in range(5)}); out["nnd"] = np.median(D1)
def cont(l, m): return np.bincount((l[m][:, None] * 16 + l[NN[m]]).ravel(), minlength=256).reshape(16, 16).astype(float)
for q in ["WT", "KO"]:
    m = np.where((c.Group == q).values)[0]; ob = cont(lab, m); ex = 0
    for _ in range(20):
        l = lab.copy()
        for _, ix in c.iloc[m].groupby("HF").indices.items(): l[m[ix]] = rng.permutation(l[m[ix]])
        ex = ex + cont(l, m) / 20
    out[f"contact_{q}"] = np.log2((ob + 1) / (ex + 1)).round(2)
print("contacts WT log2 obs/exp\n", pd.DataFrame(out["contact_WT"], ORDER, ORDER).to_string())
# 5. symmetry around the axis: does a type or gene sit on the same side in every follicle?
sl = np.clip((c.rel * 8).astype(int), 0, 8); key = pd.factorize(c.HF + "_" + sl.astype(str))[0]; n = np.bincount(key); RR = np.sqrt(np.bincount(key, c.X ** 2 + c.Y ** 2) / n)[key] + 5
ux = (c.X - (np.bincount(key, c.X) / n)[key]) / RR; uy = (c.Y - (np.bincount(key, c.Y) / n)[key]) / RR; pol = []
def polar(name, wgt, m):
    z = pd.DataFrame(dict(HF=c.HF, S=c.Sample, x=ux * wgt, y=uy * wgt, w=wgt))[m & (wgt > 0)].groupby("HF").agg(S=("S", "first"), x=("x", "sum"), y=("y", "sum"), w=("w", "sum"), k=("w", "size")); z = z[z.k >= 5]
    if len(z) < 40: return
    x, y = z.x / z.w, z.y / z.w; T2 = len(z) * np.array([x.mean(), y.mean()]) @ np.linalg.solve(np.cov(x, y), [x.mean(), y.mean()]); ang = {s_: np.degrees(np.arctan2(y[z.S == s_].mean(), x[z.S == s_].mean())) for s_ in sorted(z.S.unique())}
    pol.append(dict(name=name, n=len(z), shift=np.hypot(x.mean(), y.mean()), T2=T2, angle=np.degrees(np.arctan2(y.mean(), x.mean())), **ang))
for k in ORDER: polar(k, np.ones(len(c)), (c.Structure == k).values)
for g in genes:
    if X[:, gi[g]].mean() > .03: polar("gene " + g, T[:, gi[g]].astype(float), ok)
pol = pd.DataFrame(pol).sort_values("T2", ascending=False); pol.to_csv(OUT + "tables/polarity.csv", index=False); print("side-preference (T2 >14 is roughly p<0.001)\n", pol.head(22).round(2).to_string(), "\nShh:", pol[pol.name == "gene Shh"].round(2).to_string()); out["polarity"] = pol.head(60).to_dict("list")
# 5b. stricter test: Shh inside matrix cells only, relative to the centre of the matrix cells of the same follicle and slice
mx = (c.Structure == "Matrix").values & ok; k2 = key[mx]; n2 = np.bincount(k2, minlength=key.max() + 1); cx, cy_ = [np.bincount(k2, c[a].values[mx], minlength=len(n2)) / np.maximum(n2, 1) for a in "XY"]
z = pd.DataFrame(dict(HF=c.HF[mx], S=c.Sample[mx], w=T[mx, gi["Shh"]].astype(float), x=c.X[mx] - cx[k2], y=c.Y[mx] - cy_[k2])); z = z[z.w > 0]; z["x"] *= z.w; z["y"] *= z.w; z = z.groupby("HF").agg(S=("S", "first"), x=("x", "sum"), y=("y", "sum"), w=("w", "sum"), k=("w", "size")); z = z[z.k >= 3]; z["x"] /= z.w; z["y"] /= z.w
t = z.groupby("S")[["x", "y"]].agg(["mean", "sem", "size"]).round(2); print("Shh inside matrix: mean displacement in um per mouse\n", t.to_string()); out["shh_matrix"] = dict(mouse=list(t.index), x=t["x"]["mean"].values, xsem=t["x"]["sem"].values, y=t["y"]["mean"].values, ysem=t["y"]["sem"].values, n=t["x"]["size"].values)
# 6. division signal: mean Ube2c + Rrm2 transcripts out of 20, per structure; the mouse is the unit for the range
cy = T[:, [gi[g] for g in CYCLE]].sum(1).astype(float); t = pd.DataFrame(dict(k=c.Structure, w=c.w, G=c.Group, S=c.Sample, cy=cy))[ok]
z = t.groupby(["G", "k", "w"]).cy.agg(["mean", "size"]); z["mean"] = z["mean"].where(z["size"] >= 50); out["cycle"] = {q: z["mean"].unstack().loc[q].loc[ORDER].values for q in ["WT", "KO"]}; print("division signal WT\n", z["mean"].unstack().loc["WT"].loc[ORDER].round(3).to_string())
u = t.groupby(["k", "S"]).cy.mean().unstack().loc[ORDER]; print(u.round(3).to_string()); out["cycle_mouse"] = u.round(4).to_dict("list")
save("space", out)
