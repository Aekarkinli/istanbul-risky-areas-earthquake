"""Manuscript tables (LaTeX) and a numbers digest, all read from out/results. Every number in the text must come
from out/results/RESULTS_DIGEST.md or the tables written here.
Table 1  Declarations, polygons and quality.
Table 2  Targeting by decision set: budget, captured, random, ideal (three), TE, relative risk, AUC (95% CI).
Table 3  Robustness.
Table 4  Selection model (odds ratios)."""
import json
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1]
RES = R / "out/results"
TB = R / "manuscript/tables"
TB.mkdir(parents=True, exist_ok=True)
T = pd.read_csv(RES / "targeting_by_set.csv").set_index("set")
RB = pd.read_csv(RES / "robustness.csv")
SM = pd.read_csv(RES / "selection_model.csv")
DEC = pd.read_csv(RES / "decision_risk_percentiles.csv")
S = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
Q = pd.read_csv(R / "out/polygon_final_quality.csv").drop_duplicates("karar")
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
LB = pd.read_csv(R / "out/legal_basis.csv").drop_duplicates("karar")


def ci(m, k, f="{:.2f}"):
    return f"{f.format(T.loc[m, k])} ({f.format(T.loc[m, k + '_lo'])}, {f.format(T.loc[m, k + '_hi'])})"


RC = json.loads((RES / "additional_checks.json").read_text(encoding="utf-8"))


def cir(r, k, f="{:.2f}"):
    if pd.isna(r.get(k + "_lo", float("nan"))):
        return f.format(r[k])
    return f"{f.format(r[k])} ({f.format(r[k + '_lo'])}, {f.format(r[k + '_hi'])})"


# ---- Table 2
names = {"all": "All designations", "pre6704": "Before Law 6704", "post6704": "After Law 6704",
         "cohort2017plus": "Published 2017 or later", "basis_art2_only": "Article 2 only",
         "basis_with_ek1": "Additional Article 1 cited", "basis_ek1_only": "Additional Article 1 only"}
lines = [r"\begin{tabular}{lrrrrrrrll}", r"\toprule",
         r" & & & \multicolumn{5}{c}{Share of heavily damaged buildings (\%)} & \multicolumn{2}{c}{Damage-rate ratio} \\",
         r"\cmidrule(lr){4-8}\cmidrule(lr){9-10}",
         r"Designation set & $n$ & Buildings & Designated & Random & District-constrained & Cluster & Unconstrained & City & District \\",
         r"\midrule"]
for k, lab in names.items():
    t = T.loc[k]
    lines.append(f"{lab} & {int(t.n_decisions)} & {t.budget_bld:,.0f} & {100 * t.share_captured:.2f} & "
                 f"{100 * t.share_random:.2f} & {100 * t.ideal_dist:.2f} & {100 * t.ideal_contig:.2f} & {100 * t.ideal_unc:.2f} & "
                 f"{ci(k, 'rr_city')} & {ci(k, 'rr_district')} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TB / "table2_targeting.tex").write_text("\n".join(lines), encoding="utf-8")

# ---- Table 3 sensitivity analyses: same estimand (scenario damage rate) first, other indicators last
RBi = RB.set_index("spec")
main = T.loc["all"].to_dict()
SUB = RC["subsets"]
_DEC = D[D.kind == "declared"].karar
N_HICONF = int(Q[Q.karar.isin(_DEC)].quality.isin(["area_ok_2pct", "area_ok_10pct", "no_printed_area_valid_ring"]).sum())


def row(lab, r):
    return f"{lab} & {r['budget_bld']:,.0f} & {cir(r, 'rr_city')} & {cir(r, 'rr_district')} & {cir(r, 'TE_unc')} \\\\"


def subrow(lab, k):
    v = SUB[k]
    return (f"{lab} & {v['budget']:,.0f} & {v['rr_city']:.2f} ({v['rr_city_ci'][0]:.2f}, {v['rr_city_ci'][1]:.2f}) & "
            f"{v['rr_district']:.2f} ({v['rr_district_ci'][0]:.2f}, {v['rr_district_ci'][1]:.2f}) & "
            f"{v['TE']:.2f} ({v['TE_ci'][0]:.2f}, {v['TE_ci'][1]:.2f}) \\\\")


blk = lambda t: r"\multicolumn{5}{l}{\textit{" + t + r"}} \\"
lines = [r"\begin{tabular}{lrlll}", r"\toprule",
         r"Specification & Buildings & Ratio, city & Ratio, district & Targeting efficiency \\", r"\midrule",
         row("Main specification", main), r"\addlinespace", blk("Boundaries and coverage"),
         row(f"Area-verified or valid polygons only ({N_HICONF} designations)", RBi.loc["high-confidence polygons only"]),
         row("Uncertain polygons replaced by convex hulls", RBi.loc["uncertain polygons as convex hulls"]),
         row("All polygons buffered by 100 m", RBi.loc["polygons buffered by 100 m"]),
         row("Neighbourhoods named in decision titles, fully covered", RBi.loc["neighbourhood indicator (all 72 declarations, c=1)"]),
         row("Footprint count within 30\\% of inventory count", RBi.loc["footprint completeness 0.7-1.3 only"]),
         r"\addlinespace", blk("Designation subsets"),
         subrow(f"Designations with at least 100 buildings ({SUB['large_100plus']['n']})", "large_100plus"),
         subrow(f"Without Sar\\i yer, Beykoz, Be\\c{{s}}ikta\\c{{s}}, \\\"Usk\\\"udar ({SUB['excl_bosphorus_slope']['n']})", "excl_bosphorus_slope"),
         row("Without the decision revoked in 2026 (71)", RBi.loc["excluding declaration revoked in 2026"]),
         (lambda v: f"Without decision 2012/4099 (71) & {v['budget']:,.0f} & {v['rr_city']:.2f} ({v['rr_city_ci'][0]:.2f}, {v['rr_city_ci'][1]:.2f}) & "
                    f"{v['rr_district']:.2f} ({v['rr_district_ci'][0]:.2f}, {v['rr_district_ci'][1]:.2f}) & "
                    f"{v['TE_unc']:.2f} ({v['TE_unc_ci'][0]:.2f}, {v['TE_unc_ci'][1]:.2f}) \\\\")(RC["round5"]["without_4099"]["all"]),
         r"\addlinespace", blk("Other indicators in place of the scenario damage rate"),
         row("Share built before 1980", RBi.loc["risk = pre-1980 share"]),
         row("Share built before 2000", RBi.loc["risk = pre-2000 share"]),
         row("Scenario deaths per building", RBi.loc["risk = expected deaths per building"]),
         r"\bottomrule", r"\end{tabular}"]
(TB / "table3_robustness.tex").write_text("\n".join(lines), encoding="utf-8")

# ---- Table 4 neighbourhood logistic regression (three models; the 2012 network variant is in Table S2)
tl = {"z_r": "Scenario damage rate", "z_pre80": "Share built before 1980", "z_ln_d_cbd": "Distance to historic centre",
      "z_ln_d_rail": "Distance to rail station", "z_ln_N": "Building count"}
models = ["risk only", "with controls", "district fixed effects"]
lines = [r"\begin{tabular}{lccc}", r"\toprule",
         r" & (1) Damage rate only & (2) With controls & (3) District fixed effects \\", r"\midrule"]
for term, l in tl.items():
    cells = []
    for m in models:
        r = SM[(SM.model == m) & (SM.term == term)]
        cells.append(f"{r.OR.iloc[0]:.2f} ({r.lo.iloc[0]:.2f}, {r.hi.iloc[0]:.2f})" if len(r) else "")
    lines.append(f"{l} & " + " & ".join(cells) + r" \\")
pr = [f"{SM[SM.model == m].pseudoR2.iloc[0]:.3f}" for m in models]
lines += [r"\midrule", "McFadden pseudo-$R^2$ & " + " & ".join(pr) + r" \\",
          "Neighbourhoods & " + " & ".join(str(int(SM[SM.model == m].n.iloc[0])) for m in models) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
(TB / "table4_selection.tex").write_text("\n".join(lines), encoding="utf-8")

# ---- Table 1 declarations
d = D[D.kind == "declared"].copy()
d["post"] = pd.to_datetime(d.rg_date) >= "2016-04-26"
d = d.merge(LB[["karar", "basis"]], on="karar", how="left").merge(Q[["karar", "quality"]], on="karar", how="left")
qmap = {"area_ok_2pct": "Area within 2\\%", "area_ok_10pct": "Area within 2--10\\%",
        "no_printed_area_valid_ring": "No stated area, valid ring", "no_printed_area_invalid_ring": "No stated area, self-intersecting ring",
        "area_mismatch": "Area differs by more than 10\\%", "no_points": "No coordinates read"}
tab = pd.crosstab(d.quality.map(qmap).fillna("No coordinates read"), d.post.map({False: "Before Law 6704", True: "After Law 6704"}))
lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Boundary reconstruction & Before Law 6704 & After Law 6704 \\", r"\midrule"]
ordr = ["Area within 2\\%", "Area within 2--10\\%", "Area differs by more than 10\\%", "No stated area, valid ring",
        "No stated area, self-intersecting ring", "No coordinates read"]
tab = tab.reindex([o for o in ordr if o in tab.index])
for k, r in tab.iterrows():
    lines.append(f"{k} & {r.get('Before Law 6704', 0)} & {r.get('After Law 6704', 0)} \\\\")
lines += [r"\midrule", f"Designations & {(~d.post).sum()} & {d.post.sum()} \\\\", r"\bottomrule", r"\end{tabular}"]
(TB / "table1_quality.tex").write_text("\n".join(lines), encoding="utf-8")

# ---- digest
pf = S["period_diff_bootstrap"]
tests = S["decision_level_tests"]
prof = S["covered_stock_profile"]
basis_counts = pd.crosstab(LB[LB.kind == "declared"].basis, pd.to_datetime(LB[LB.kind == "declared"].rg_date) >= "2016-04-26")
dg = f"""# Results digest (generated by src/d13_tables.py; do not edit by hand)

Neighbourhoods: {S['n_nbhd']} (with polygons {S['n_nbhd_poly']}); footprint buildings assigned: {S['n_buildings_osm']:,};
footprint completeness vs MAKS, median {S['completeness_median']:.2f} (IQR {S['completeness_iqr'][0]:.2f}-{S['completeness_iqr'][1]:.2f}).
Declarations analysed: {S['n_decisions']} (with covered buildings {S['n_decisions_with_coverage']}).
Legal basis (declared; columns: post-6704 False/True):
{basis_counts.to_string()}

All declarations: buildings covered {T.loc['all','budget_bld']:,.0f}; share of city expected heavy damage captured {100*T.loc['all','share_captured']:.2f}%;
random {100*T.loc['all','share_random']:.2f}%; ideal unconstrained {100*T.loc['all','ideal_unc']:.2f}%; ideal within district {100*T.loc['all','ideal_dist']:.2f}%;
ideal contiguous {100*T.loc['all','ideal_contig']:.2f}%; TE (unconstrained) {ci('all','TE_unc')}; TE contiguous {T.loc['all','TE_contig']:.3f};
relative risk city {ci('all','rr_city')}; relative risk district {ci('all','rr_district')};
AUC {ci('all','AUC')}; pAUC(FPR<=0.2) {T.loc['all','pAUC20']:.2f}; AUC pre-1980 share {T.loc['all','AUC_pre80']:.2f}; declared neighbourhoods {int(T.loc['all','n_declared_nbhd'])}.

Before 6704: rr city {ci('pre6704','rr_city')}; rr district {ci('pre6704','rr_district')}; AUC {ci('pre6704','AUC')}; TE {ci('pre6704','TE_unc')}.
After 6704: rr city {ci('post6704','rr_city')}; rr district {ci('post6704','rr_district')}; AUC {ci('post6704','AUC')}; TE {ci('post6704','TE_unc')}.
2017+: rr city {ci('cohort2017plus','rr_city')}; rr district {ci('cohort2017plus','rr_district')}; AUC {ci('cohort2017plus','AUC')}.
Article 2 only: rr city {ci('basis_art2_only','rr_city')}; rr district {ci('basis_art2_only','rr_district')}.
Additional Article 1 cited: rr city {ci('basis_with_ek1','rr_city')}; rr district {ci('basis_with_ek1','rr_district')}.
Additional Article 1 only (n={int(T.loc['basis_ek1_only','n_decisions'])}): rr city {ci('basis_ek1_only','rr_city')}; rr district {ci('basis_ek1_only','rr_district')}.

Paired district bootstrap, post minus pre:
""" + "\n".join(f"  {k}: {v['point']:.3f} (95% {v['lo']:.3f}, {v['hi']:.3f}); share of draws below 0 {v['share_below_0']:.3f}" for k, v in pf.items()) + f"""

Decision-level risk percentiles: median {S['decision_pct_median']:.1f}; share in top 20 percent {100*S['decision_pct_share_top20']:.0f}%; share below median {100*S['decision_pct_share_below50']:.0f}%.
""" + "\n".join(f"  {k}: diff {v['diff']:.1f} pct points, permutation p={v['p']:.3f}, n={v['n1']}/{v['n2']}, medians {v['median1']:.1f}/{v['median2']:.1f}" for k, v in tests.items()) + f"""

Covered stock vs city (building-weighted): """ + "; ".join(f"{k} {v['covered']:.3f} vs {v['city']:.3f}" for k, v in prof.items()) + f"""
Moran's I declared indicator {S['moran_declared']['I']:.2f} (p={S['moran_declared']['p']:.3f}); risk {S['moran_risk']['I']:.2f} (p={S['moran_risk']['p']:.3f}).
District level: AUC {S['district_auc']:.2f}; districts {S['n_districts']}, with declarations {S['n_districts_declared']}.
"""
import numpy as np
SC = pd.read_csv(R / "data/raw/ibb_deprem_senaryosu.csv", sep=None, engine="python", encoding="cp1254")
for col, lab in (("can_kaybi_sayisi", "deaths"), (None, "heavy")):
    v = (SC[col] if col else SC.cok_agir_hasarli_bina_sayisi + SC.agir_hasarli_bina_sayisi).to_numpy(float)
    v = np.sort(v)[::-1]
    k = int(np.searchsorted(np.cumsum(v) / v.sum(), 0.5) + 1)
    dg += f"Concentration: {k} of {len(v)} neighbourhoods ({100*k/len(v):.1f}%) hold half of expected {lab}; total {v.sum():,.0f}" + chr(10)
B0 = pd.read_csv(R / "data/raw/ibb_mahalle_bina_2017.csv", sep=";", encoding="cp1254")
dg += f"Register buildings total {int(B0[['1980_oncesi','1980-2000_arasi','2000_sonrasi']].sum().sum()):,}" + chr(10)
import geopandas as gpd
FF = gpd.read_file(R / "out/riskli_alan_final.gpkg")
FF = FF[FF.karar.isin(D[D.kind == "declared"].karar)]
dg += f"Union of declared polygons {FF.union_all().area / 1e4:,.0f} ha" + chr(10)
RS = gpd.read_file(R / "data/raw/ibb_rayli_istasyon.geojson")
dg += f"Rail stations in operation {int(RS.PROJE_ASAMA.astype(str).str.contains('Mevcut').sum())}" + chr(10)
dg += f"Robustness TE pre-1980 share {RB.set_index('spec').loc['risk = pre-1980 share', 'TE_unc']:.3f}" + chr(10)
pn = S["post6704_new_areas_only"]
dg += (f"District AUC {S['district_auc']:.2f}, bootstrap 95% {S['district_auc_ci'][0]:.2f}-{S['district_auc_ci'][1]:.2f}, "
       f"Mann-Whitney p={S['district_auc_p']:.2f}" + chr(10))
dg += f"Buildings in areas declared in both periods {S['overlap_buildings_pre_post']:,.0f}" + chr(10)
dg += (f"Post-6704 new areas only: buildings {pn['budget_bld']:,.0f}; rr city {pn['rr_city']:.2f} ({pn['rr_city_ci'][0]:.2f}-{pn['rr_city_ci'][1]:.2f}); "
       f"rr district {pn['rr_district']:.2f} ({pn['rr_district_ci'][0]:.2f}-{pn['rr_district_ci'][1]:.2f}); TE {pn['TE_unc']:.2f}; AUC {pn['AUC']:.2f}" + chr(10))
ix = SM[(SM.model == "rail x risk interaction") & (SM.term == "z_r:z_ln_d_rail")].iloc[0]
dg += f"Interaction risk x log rail distance OR {ix.OR:.2f} ({ix.lo:.2f}-{ix.hi:.2f}), p={ix.p:.2f}" + chr(10)
(RES / "RESULTS_DIGEST.md").write_text(dg, encoding="utf-8")
print(dg)

# typeset minus signs in the generated tables
import re as _re
for _f in ("table2_targeting.tex", "table3_robustness.tex", "table4_selection.tex"):
    _p = TB / _f
    _p.write_text(_re.sub(r"(?<![\w$\-])-(\d)", r"$-$\1", _p.read_text(encoding="utf-8")), encoding="utf-8")
