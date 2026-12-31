"""Collect the results into the two small files read by the page (no raw table is copied)."""
from common import *
import shutil
J = lambda n: json.load(open(f"{OUT}tables/{n}.json")); g, s, p, d, k, e, r, q = map(J, "growth space positional decode ko embed replicate summary".split()); R = lambda a, n=3: [None if v is None or v != v else round(v, n) for v in a]
f = g["follicles"]; D = dict(order=ORDER, windows=WNAMES, genes=s["genes"], fol=dict(pt=R(f["pt"]), n=f["n"], L=R(f["L"], 0), G=[int(x == "KO") for x in f["Group"]], S=f["Sample"]))
tr = lambda t: {a: R(t[a]) for a in ["x", "y", "lo", "hi"]}
D["trend"] = {G: {m: tr(g["trend"][G][m]) for m in ["n", "L"]} for G in ["WT", "KO"]}; D["frac"] = {G: {o: tr(g["frac"][G][o]) for o in ORDER} for G in ["WT", "KO"]}; D["count"] = {G: {o: tr(g["count"][G][o]) for o in ORDER} for G in ["WT", "KO"]}
D["onset"] = g["onset"]; D["ptpred"] = {n: [round(v["R2"], 3), round(v["mae"], 3)] for n, v in g["ptpred"].items()}; D["allom"] = g["allometry_WT"]; D["doublings"] = g["doublings_WT"]; D["sizeAtAge"] = g["size_at_age"]["cells"]
z = np.load(OUT + "tables/gene_maps.npz"); D["maps"] = {G: [[-1 if not np.isfinite(v) else int(round(v * 100)) for v in m] for m in z[G]] for G in ["WT", "KO"]}
D["smap"] = {G: [[-1 if v is None else int(round(v * 100)) for v in m] for m in s[f"struct_map_{G}"]] for G in ["WT", "KO"]}
D["bytype"] = [[int(round(v * 100)) for v in row] for row in pd.read_csv(OUT + "tables/mean_by_structure.csv", index_col=0).values]
D["scaling"] = {n: {a: (R(v[a], 0) if a in "Ld" else round(v[a], 3)) for a in ["slope", "lo", "hi", "n", "rel", "sd_surface", "sd_tip", "sd_relative", "L", "d"]} for n, v in s["scaling"].items()}
D["ruler"] = {t: {a: s[t][a][:40] for a in ["gene", "surface", "tip", "relative", "best", "conf"]} for t in ["ruler", "ruler_lower"]}
D["contact"] = s["contact_WT"]; D["cycle"] = s["cycle"]; D["cycleMouse"] = s["cycle_mouse"]; D["shh"] = s["shh_matrix"]
P = pd.read_csv(OUT + "tables/polarity.csv"); D["polar"] = P[P.name.isin(["gene Shh", "gene Lrig1", "gene Col3a1", "gene Cxcl14", "gene Bmp2", "gene Igf1", "Lower_fibroblast", "Epi-suprabasal"])].round(3).to_dict("records")
m = p["mi"]; D["mi"] = dict(gene=m["gene"], wt=m["WT_depth"], ko=m["KO_depth"], within=m["WT_within_type"], radius=m["WT_radius"], win=[m[f"WT_w{i}"] for i in range(5)]); D["typeBits"] = p["type_bits"]
D["decode"] = {n: v for n, v in d.items() if n not in ("map1", "map20", "shift")}; D["map1"] = d["map1"]; D["map20"] = d["map20"]
D["ko"] = dict(comp=k["composition"], null=k["null"], big=k["n_big"], tests=k["n_tests"], q10=k["n_q10"], top={a: k["top"][a] for a in ["structure", "gene", "log2fc", "WT1", "WT2", "WT3", "KO1", "KO2", "KO3"]})
D["mice"] = q["mice"]; D["types"] = q["types"]; D["stages"] = q["stages_WT"]; D["stagesKO"] = q["stages_KO"]; D["surface"] = q["surface"]; D["discord"] = q["discord"]; D["repl"] = dict(info=r["info"], rho=r["info_rho"], old=[r["old"]["doublings"], r["old"]["allom"]], new=[r["new"]["doublings"], r["new"]["allom"]]); D["mix"] = e["mix"]
i = np.random.default_rng(0).permutation(len(e["umap"]["x"]))[:9000]; D["umap"] = {a: [e["umap"][a][j] for j in i] for a in ["x", "y", "s", "pt", "g"]}
os.makedirs(OUT + "page", exist_ok=True); sep = dict(separators=(",", ":"))
json.dump(D, open(OUT + "page/data.json", "w"), **sep); json.dump(dict(view=e["view"], expr=e["expr"]), open(OUT + "page/cells.json", "w"), **sep)
shutil.copy("page/index.html", OUT + "page/index.html"); print({a: os.path.getsize(OUT + "page/" + a) // 1024 for a in os.listdir(OUT + "page")}, "KB")
