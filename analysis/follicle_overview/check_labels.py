"""Cell type labels in places where the type should not exist: tip cell types close to the skin surface."""
from common import *
c, X, T, genes = load(); o = c[c.L > 200]                       # long follicles only, so that surface and tip are far apart
t = o.groupby("Structure").depth.agg(cells="size", top40=lambda d: (d < 40).mean(), top100=lambda d: (d < 100).mean()).loc[ORDER]; print("follicles longer than 200 um\n", t.round(3).to_string())
g = [genes.index(x) for x in ["Shh", "Ube2c", "Rrm2", "Mt1", "Krt15", "Dmkn", "Krt10"]]; m = (c.ok & (c.L > 200) & (c.Structure == "Matrix")).values
print("matrix cells near the surface versus near the tip\n", pd.DataFrame([T[m & (c.depth < 60).values][:, g].mean(0), T[m & (c.tip < 60).values][:, g].mean(0)], ["surface", "tip"], [genes[i] for i in g]).round(3).to_string()); t.to_csv(OUT + "tables/misplaced_labels.csv")
