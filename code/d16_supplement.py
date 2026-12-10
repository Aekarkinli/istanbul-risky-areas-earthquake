"""Supplementary tables and figure.
Table S1  All Istanbul risky-area decisions: Official Gazette date, decision number, district, neighbourhoods named,
          legal basis, polygon quality, polygon area, stated area, buildings covered, risk percentile.
Table S2  Covered stock against the city stock (building-weighted shares and rates).
Figure S1 Reconstructed polygon area against the area stated on the sketch map.
Outputs: manuscript/supplement_tables/*.tex, out/figures/figS1_area_check.(png|pdf), out/supplement_decisions.csv"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
ST = R / "manuscript/supplement_tables"
ST.mkdir(exist_ok=True)
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
D = D[D.kind.isin(["declared", "revoked", "excluded"])].copy()
LB = pd.read_csv(R / "out/legal_basis.csv").drop_duplicates("karar").set_index("karar")
Q = pd.read_csv(R / "out/polygon_final_quality.csv").drop_duplicates("karar").set_index("karar")
P = pd.read_csv(R / "out/results/decision_risk_percentiles.csv").set_index("karar")
M = pd.read_csv(R / "out/istanbul_decl_mahalle.csv")
names = M.groupby(["karar", "kind"]).mahalle.apply(lambda s: ", ".join(sorted({str(x) for x in s if isinstance(x, str) and x})))
basis = {"art2": "Art. 2", "both": "Art. 2 + Add. 1", "ek1": "Add. 1", "unknown": "not legible"}
qual = {"area_ok_2pct": "verified ($\\le$2\\%)", "area_ok_10pct": "verified ($\\le$10\\%)",
        "no_printed_area_valid_ring": "valid ring", "no_printed_area_invalid_ring": "self-intersecting",
        "area_mismatch": "area differs", "no_points": "not read"}
kind = {"declared": "", "revoked": "revocation", "excluded": "partial exclusion"}
rows = []
for _, r in D.sort_values("rg_date").iterrows():
    k = r.karar
    rows.append(dict(rg_date=r.rg_date, decision=k, act=kind[r.kind], district={"Eyüp": "Eyüpsultan"}.get(r.ilce, r.ilce),
                     notice=str(r.url).rsplit("/", 1)[-1].replace(".htm", "").replace(".pdf", ""),
                     neighbourhoods=names.get((k, r.kind), ""), basis=basis.get(LB.basis.get(k, "unknown"), ""),
                     quality=qual.get(Q.quality.get(k, "no_points"), ""),
                     area_ha=Q.area_ha.get(k, np.nan), stated_ha=Q.printed_ha.get(k, np.nan),
                     buildings=(P.n_bld.get(k, 0) if Q.quality.get(k, "no_points") != "no_points" else -1)
                     if r.kind == "declared" else np.nan,
                     risk_pct=P.pct.get(k, np.nan) if r.kind == "declared" else np.nan))
S1 = pd.DataFrame(rows)
# 2026 acts carry their own decision number; the earlier decision they amend stays in the Decision column
import re
_new = {i: re.search(r"Karar Sayısı:\s*(\d+)", str(t)) for i, t in zip(D.sort_values("rg_date").index, D.sort_values("rg_date").title)}
S1["new_no"] = [m.group(1) if m else "" for m in _new.values()]
S1.loc[S1.act != "", "neighbourhoods"] = S1.neighbourhoods.where(S1.act == "", S1.neighbourhoods.str.replace(r" \((revocation|partial exclusion)\)$", "", regex=True)
                                         + " (" + S1.act + " by decision " + S1.new_no + ")")
# revocation and exclusion rows refer to an earlier decision: its basis and polygon are listed on that decision's row
S1.loc[S1.act != "", ["basis", "quality"]] = ""
S1.loc[S1.act != "", ["area_ha", "stated_ha"]] = np.nan
S1.to_csv(R / "out/supplement_decisions.csv", index=False, encoding="utf-8")


def tex(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def f(v, d=1):
    return "" if pd.isna(v) else f"{v:,.{d}f}"


CAP = r"\caption{Risky-area decisions for Istanbul in the Official Gazette, 2012--2026 (Add.~1: Additional Article~1; --: coordinates not read).}"
lines = [r"\begin{longtable}{p{1.85cm}p{1.95cm}p{1.65cm}p{2.25cm}p{2.85cm}p{1.4cm}p{1.75cm}rrrr}", CAP + r"\label{tab:s3}\\",
         r"\toprule",
         r"Gazette date & Notice & Decision & District & Neighbourhoods named & Basis & Polygon & Area & Stated & Mapped bldgs & Pct. \\",
         r"\midrule", r"\endfirsthead", r"\toprule",
         r"Gazette date & Notice & Decision & District & Neighbourhoods named & Basis & Polygon & Area & Stated & Mapped bldgs & Pct. \\",
         r"\midrule", r"\endhead"]
for _, r in S1.iterrows():
    nb = tex(r.neighbourhoods)
    b = "" if pd.isna(r.buildings) else ("--" if r.buildings < 0 else f"{r.buildings:,.0f}")
    lines.append(f"{r.rg_date} & {tex(r.notice)} & {tex(r.decision)} & {tex(r.district)} & {nb} & {r.basis} & {r.quality} & "
                 f"{f(r.area_ha, 2)} & {f(r.stated_ha, 2)} & {b} & {('--' if b in ('--', '0') else f(r.risk_pct, 0))} \\\\")
lines += [r"\bottomrule", r"\end{longtable}"]
(ST / "tableS1_decisions.tex").write_text("\n".join(lines), encoding="utf-8")

S = json.loads((R / "out/results/summary.json").read_text(encoding="utf-8"))
lab = {"r": "Heavily or very heavily damaged buildings per building", "pre80": "Share built before 1980",
       "pre00": "Share built before 2000", "low14": "Share with 1--4 storeys", "mid59": "Share with 5--9 storeys",
       "death_rate": "Scenario deaths per building"}
lines = [r"\begin{tabular}{lrrr}", r"\toprule", r" & Covered stock & City stock & Ratio \\", r"\midrule"]
for k, l in lab.items():
    v = S["covered_stock_profile"][k]
    lines.append(f"{l} & {v['covered']:.4f} & {v['city']:.4f} & {v['covered'] / v['city']:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ST / "tableS2_profile.tex").write_text("\n".join(lines), encoding="utf-8")

RC = json.loads((R / "out/results/additional_checks.json").read_text(encoding="utf-8"))
L = [r"\begin{tabular}{p{9.5cm}p{11cm}}", r"\toprule", r"Check & Result \\", r"\midrule"]
u = RC["universe"]
mu = RC["mapped_universe"]["all"]
L.append(f"Analysis universe & {u['n_all']} neighbourhoods in the municipal tables ({u['N_all']:,.0f} buildings, {u['H_all']:,.0f} "
         f"heavily damaged); {u['n_mapped']} with a matched boundary ({u['N_mapped']:,.0f}; {u['H_mapped']:,.0f}). Restricted to "
         f"matched neighbourhoods: designated {100*mu['share_captured']:.2f}\\%, random {100*mu['share_random']:.2f}\\%, "
         f"unconstrained {100*mu['ideal_unc']:.2f}\\%, district-constrained {100*mu['ideal_dist']:.2f}\\%; ratio city {mu['rr_city']:.2f}, "
         f"district {mu['rr_district']:.2f} \\\\")
c = RC["contiguous"]
def cs(k):
    return f"{100*c[k]['share']:.2f}"
L.append("Cluster benchmark, processing order and adjacency (all designations) & largest building count first "
         f"{cs('all|size|queen')}\\%, chronological {cs('all|date|queen')}\\%, smallest first {cs('all|size_asc|queen')}\\%; "
         f"queen and rook adjacency give the same values; building count conserved in every run; "
         f"{int(c['all|size|queen']['reseeds'])} allocations restarted from a new seed where no free neighbour remained "
         f"(designations {', '.join(sorted(c['all|size|queen']['split']))}) \\\\")
inf = RC["influence"]
L.append("Leaving out one designation at a time & ratio city {:.2f}--{:.2f}, district {:.2f}--{:.2f} (all); district {:.2f}--{:.2f} "
         "before and {:.2f}--{:.2f} after Law 6704 \\\\".format(*inf["all"]["rr_city"], *inf["all"]["rr_district"],
                                                            *inf["pre6704"]["rr_district"], *inf["post6704"]["rr_district"]))
L.append("Leaving out one district & period difference in the district ratio between {:.2f} and {:.2f} \\\\".format(
    inf["period_diff_leave_one_district_out"]["min"], inf["period_diff_leave_one_district_out"]["max"]))
e1 = inf["ek1_only_drop_one"]
L.append(f"Additional Article 1 only, leaving out one designation & ratio city {min(e1):.2f}--{max(e1):.2f}; the highest value is "
         f"obtained without the 2016 Sar\\i yer designation ({inf['ek1_only_buildings']['2016/9526']:,.0f} of "
         f"{sum(inf['ek1_only_buildings'].values()):,.0f} buildings) \\\\")
b = RC["within_neighbourhood_bound"]
L.append(f"Illustrative within-neighbourhood sensitivity & covered buildings given 1.5, 2 or 3 times their neighbourhood rate: share "
         f"{100*b['1.5']['share']:.2f}, {100*b['2.0']['share']:.2f}, {100*b['3.0']['share']:.2f}\\%; multiplier needed to reach "
         f"random {b['alpha_to_random']:.2f}, to reach the cluster benchmark {b['alpha_to_contiguous']:.2f}. With the damage of covered "
         f"buildings also limited to the neighbourhood total: shares {100*b['1.5_constrained_share']:.2f}, {100*b['2.0_constrained_share']:.2f}, "
         f"{100*b['3.0_constrained_share']:.2f}\\%; multiplier to reach random {b['constrained_alpha_to_random']:.2f}; the cluster benchmark "
         + (f"is reached at {b['constrained_alpha_to_contiguous']:.2f}" if b['constrained_alpha_to_contiguous'] else
            f"cannot be reached (maximum {100*b['constrained_max_share']:.2f}\\%)") + " \\\\")
f17 = RC["subsets"]["first_time_2017plus"]
L.append(f"Areas first designated in 2017 or later & {f17['budget']:,.0f} buildings; ratio city {f17['rr_city']:.2f}, district {f17['rr_district']:.2f} \\\\")
lc = RC["location"]
L.append(f"Location of polygons & {lc['district_ge95']} of {lc['n_named']} polygons with named neighbourhoods lie at least 95\\% "
         f"in the district of those neighbourhoods; {lc['named250_ge80']} lie at least 80\\% within 250 m of them \\\\")
z = RC["zero_building_polygons"]
L.append("Polygons without mapped buildings & " + "; ".join(f"{k}: {v['area_ha']:.1f} ha, nearest footprint {v['nearest_m']:.0f} m"
                                                      for k, v in z.items()) + r" \\")
sv = RC["selection_variants"]
def o(m, t):
    v = sv[m][t]
    return f"{v['est']:.2f} ({v['lo']:.2f}, {v['hi']:.2f})"
L.append(f"Logistic regression variants (damage rate; rail distance) & 2012 network {o('rail network 2012','z_r')}; "
         f"{o('rail network 2012','z_ln_d_rail2012')}. 2016 network {o('rail network 2016','z_r')}; "
         f"{o('rail network 2016','z_ln_d_rail2016')}. With building density {o('with building density','z_r')}; "
         f"{o('with building density','z_ln_d_rail')}. Coverage of at least 5\\% as outcome {o('coverage at least 5%','z_r')}; "
         f"{o('coverage at least 5%','z_ln_d_rail')}. Fractional logit of the covered share {o('fractional logit (coverage share)','z_r')}; "
         f"{o('fractional logit (coverage share)','z_ln_d_rail')}. Linear probability with district fixed effects (coefficients) "
         f"{o('FE linear probability','z_r')}; {o('FE linear probability','z_ln_d_rail')} \\\\")
ns = RC["n_stations"]
L.append(f"Rail networks & {ns['y2026']} stations in the 2025 dataset, {ns['y2012']} on lines in service in May 2012, {ns['y2016']} in April 2016 "
         f"(Section S3); correlation of log rail and log centre distance {RC['corr']['ln_d_rail']['ln_d_cbd']:.2f} \\\\")
mr = RC["moran_residual_logit"]
L.append(f"Spatial dependence & Moran's $I$ of Pearson residuals of model (2): {mr['I']:.2f} ($p$ = {mr['p']:.3f}) \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(ST / "tableS2_checks.tex").write_text("\n".join(L), encoding="utf-8")

v = Q.dropna(subset=["printed_ha", "area_ha"])
v = v[(v.printed_ha > 0) & v.index.isin(D.karar)]
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ok = (v.area_ha / v.printed_ha - 1).abs() <= 0.10
ax.scatter(v.printed_ha[ok], v.area_ha[ok], s=16, color="#0072B2", label="within 10%", zorder=3)
ax.scatter(v.printed_ha[~ok], v.area_ha[~ok], s=16, color="#D55E00", marker="s", label="differs by more than 10%", zorder=3)
lim = [0.3, max(v.printed_ha.max(), v.area_ha.max()) * 1.3]
ax.plot(lim, lim, color="#999999", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Area stated on the sketch map (ha)"); ax.set_ylabel("Area of reconstructed polygon (ha)")
ax.legend(frameon=False, fontsize=7, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(R / "out/figures/figS1_area_check.png", dpi=300, bbox_inches="tight")
fig.savefig(R / "out/figures/figS1_area_check.pdf", bbox_inches="tight")
print(len(S1), "decisions;", int(ok.sum()), "of", len(v), "within 10%")

# typeset minus signs in the table of additional analyses
import re as _re
_p = ST / "tableS2_checks.tex"
_p.write_text(_re.sub(r"(?<![\w$\-])-(\d)", r"$-$\1", _p.read_text(encoding="utf-8")), encoding="utf-8")
