"""Data quality per mouse, suspicious genes, and the developmental stages proposed for stVCR."""
from common import *
c, X, T, genes = load(); co, Xo, To, go = load("old"); out = {}; ok = c.ok.values
q = c.groupby("Sample").agg(cells=("cell", "size"), follicles=("HF", "nunique"), tx=("total", "median"), genes=("ngenes", "median"), usable=("ok", "mean")); q["age"] = c.groupby(["Sample", "HF"]).pt.first().groupby("Sample").median(); print(q.round(3).to_string()); out["mice"] = q.reset_index().to_dict("list")
s = c.groupby("Structure").agg(cells=("cell", "size"), tx=("total", "median")).loc[ORDER]; out["types"] = s.reset_index().to_dict("list"); print(s.to_string())
h = c.groupby("HF").agg(pt=("pt", "first"), G=("Group", "first"), S=("Sample", "first"), n=("cell", "size"), L=("L", "first"), w=("w", "first"))
for g in ["WT", "KO"]:
    k = h[h.G == g]; t = k.groupby("w").agg(follicles=("n", "size"), cells=("n", "sum"), per=("n", "median"), L=("L", "median"), age=("pt", "median")); t[sorted(k.S.unique())] = k.groupby(["w", "S"]).size().unstack(fill_value=0); t.insert(0, "window", WNAMES); print(g, "\n", t.round(2).to_string()); out[f"stages_{g}"] = t.to_dict("list")
# genes that rise near the surface in cells that should not care: upper fibroblasts, 0-40 um versus 80-200 um
m = ok & (c.Structure == "Upper_fibroblast").values; a, b = T[m & (c.depth < 40).values].mean(0), T[m & c.depth.between(80, 200).values].mean(0); r = pd.DataFrame(dict(gene=genes, top=a, deep=b)); r["fold"] = (r.top + .01) / (r.deep + .01)
i = pd.read_csv(OUT + "tables/replication_information.csv").set_index("gene"); r["info_new"] = r.gene.map(i.new); r["info_old"] = r.gene.map(i.old); r = r[r.top > .05].sort_values("fold", ascending=False); print(r.head(25).round(3).to_string()); out["surface"] = r.head(25).to_dict("list")
print("informative in the new table, not in the old\n", i[(i.new > .012) & (i.old < .3 * i.new)].round(3).to_string()); out["discord"] = i[(i.new > .012) & (i.old < .3 * i.new)].reset_index().to_dict("list")
print("upper fibroblasts lying in the top 40 um:", round((c.depth[c.Structure == "Upper_fibroblast"] < 40).mean(), 3)); save("summary", out)
