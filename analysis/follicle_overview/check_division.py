"""Which 'division' genes behave like real division genes?  True ones are switched on together in the same cells."""
from common import *
c, X, T, genes = load(); gi = {g: i for i, g in enumerate(genes)}; cand = ["Cdc20", "Ube2c", "Rrm2", "Hmgb2", "Stmn1", "Ccnd2"]
A = X[:, [gi[g] for g in cand]]; D = pd.DataFrame(A, columns=cand); D["s"] = c.Structure; D["total"] = c.total
print("mean raw count by structure (WT)\n", D[c.Group == "WT"].groupby("s").mean().loc[ORDER].round(2).to_string())
for k in ["Matrix", "Epi-suprabasal", "uHF-basal", "ORS"]:
    m = ((c.Structure == k) & c.ok).values; B = T[m][:, [gi[g] for g in cand]] > 0; n = len(B); O = np.zeros((6, 6))
    for i in range(6):
        for j in range(6): a = (B[:, i] & B[:, j]).mean(); O[i, j] = a / (B[:, i].mean() * B[:, j].mean())
    print(k, "co-detection, observed over expected if independent (thinned counts)\n", pd.DataFrame(O, cand, cand).round(2).to_string())
c["b"] = (c.depth // 20).clip(0, 12) * 20; F = pd.DataFrame(T[:, [gi[g] for g in cand]], columns=cand)[c.ok & (c.CellType == "Fibroblast")]; print("fibroblasts, thinned count by depth: a gene that rises near the surface in every cell type is background\n", F.groupby(c.b[c.ok & (c.CellType == "Fibroblast")]).mean().round(3).to_string())
# all genes: surface excess inside fibroblasts, 0-40 um versus 80-200 um
m = (c.ok & (c.Structure == "Upper_fibroblast")).values; a, b = T[m & (c.depth < 40).values].mean(0), T[m & c.depth.between(80, 200).values].mean(0); r = pd.DataFrame(dict(gene=genes, top=a, deep=b, lfc=np.log2((a + .01) / (b + .01)))); print("Upper fibroblasts, genes richer near the surface\n", r[r.top > .1].sort_values("lfc", ascending=False).head(15).round(2).to_string(index=False))
