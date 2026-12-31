"""Cell map (UMAP) and the light data file behind the 3D viewer."""
from common import *
import base64, umap
from sklearn.decomposition import PCA
rng = np.random.default_rng(5); c, X, T, genes = load(); out = {}
# balanced sample: up to 1500 cells per structure
ix = np.concatenate([rng.permutation(np.where(c.ok & (c.Structure == k))[0])[:1500] for k in ORDER]); N = np.log1p(X[ix] / c.total.values[ix][:, None] * 45); Z = PCA(30, random_state=0).fit_transform(N - N.mean(0)); U = umap.UMAP(n_neighbors=30, min_dist=.3, random_state=0).fit_transform(Z)
out["umap"] = dict(x=U[:, 0].round(2), y=U[:, 1].round(2), s=pd.Categorical(c.Structure.values[ix], ORDER).codes, pt=c.pt.values[ix].round(2), g=(c.Group.values[ix] == "KO").astype(int), m=pd.Categorical(c.Sample.values[ix]).codes)
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]; l = c.Structure.values[ix]; mm = c.Sample.values[ix]
print("neighbours with same label", {k: round((l[nn[l == k]] == k).mean(), 2) for k in ORDER}); fr = pd.Series(mm).value_counts(normalize=True); print("same-mouse neighbours", round((mm[nn] == mm[:, None]).mean(), 3), "expected if perfectly mixed", round((fr ** 2).sum(), 3)); out["mix"] = [(mm[nn] == mm[:, None]).mean(), (fr ** 2).sum()]
pd.crosstab(l.repeat(15), l[nn].ravel(), normalize="index").loc[ORDER, ORDER].round(3).to_csv(OUT + "tables/label_confusion_nn.csv")
# viewer: for each group, 8 follicles spread over age, each the most typical in cell number for its age
h = c.groupby("HF").agg(pt=("pt", "first"), G=("Group", "first"), n=("cell", "size"), L=("L", "first"), S=("Sample", "first")); V = []; buf = []
for q in ["WT", "KO"]:
    s = h[h.G == q]; tr = np.polyfit(s.pt, np.log(s.n), 2)
    for a in np.linspace(.05, .92, 8):
        near = s[(s.pt - a).abs() < .05]; near = near if len(near) else s.loc[[(s.pt - a).abs().idxmin()]]; hf = (np.log(near.n) - np.polyval(tr, near.pt)).abs().idxmin(); i = np.where(c.HF == hf)[0]; z = c.iloc[i]
        V.append(dict(hf=hf, G=q, S=h["S"][hf], pt=round(h.pt[hf], 3), n=len(i), L=round(h.L[hf]), x=z.X.round(1).tolist(), y=z.Y.round(1).tolist(), z=z.depth.round(1).tolist(), s=pd.Categorical(z.Structure, ORDER).codes.tolist())); buf.append(np.minimum(X[i], 255).astype(np.uint8))
E = np.vstack(buf); out["view"] = V; out["expr"] = base64.b64encode(E.T.tobytes()).decode(); out["genes"] = genes; print("viewer cells", len(E), [(v["hf"], v["G"], v["pt"], v["n"]) for v in V]); save("embed", out)
