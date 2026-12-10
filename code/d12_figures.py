"""Figures for the manuscript and supplement (300 dpi PNG + PDF in out/figures).
Fig. 1  Map: scenario damage rate by neighbourhood (one-hue sequential, quintiles, per 100 buildings), district
        boundaries, rail stations and designated areas; metropolitan panel and three enlargements.
Fig. 2  Share of the citywide heavily damaged buildings in designated areas and in reference allocations of the same
        building count: (a) all designations, directly labelled; (b) by period and provision cited.
Fig. 3  Percentile of the scenario damage rate of the buildings covered by each designation, by date and provision.
Fig. S2 Concentration curve of scenario damage over buildings ranked by neighbourhood rate.
Fig. S3 Sketch maps of three decisions next to the reconstructed boundaries.
Colours: Okabe-Ito categorical order (colour-vision-deficiency safe); text in neutral ink."""
from pathlib import Path
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

R = Path(__file__).resolve().parents[1]
O = R / "out/figures"
O.mkdir(exist_ok=True)
RES = R / "out/results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42})
INK, MUTED = "#222222", "#777777"
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00", "grey": "#9A9A9A",
     "sky": "#56B4E9", "navy": "#0B2E59"}
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def save(fig, name):
    fig.savefig(O / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(O / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- data for maps
B = pd.read_csv(R / "data/raw/ibb_mahalle_bina_2017.csv", sep=";", encoding="cp1254")
S = pd.read_csv(R / "data/raw/ibb_deprem_senaryosu.csv", sep=None, engine="python", encoding="cp1254")
X = B.merge(S.drop(columns=["ilce_adi", "mahalle_adi"]), left_on="mahalle_uavt", right_on="mahalle_koy_uavt")
X["N"] = X[["1980_oncesi", "1980-2000_arasi", "2000_sonrasi"]].sum(axis=1)
X["r"] = 100 * (X.cok_agir_hasarli_bina_sayisi + X.agir_hasarli_bina_sayisi) / X.N.replace(0, np.nan)
M = gpd.read_file(R / "out/mahalle_polygons.gpkg").merge(X[["mahalle_uavt", "r"]], left_on="uavt",
                                                          right_on="mahalle_uavt")
F = gpd.read_file(R / "out/riskli_alan_final.gpkg")
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
F = F[F.karar.isin(D[D.kind == "declared"].karar)]
A = gpd.read_parquet(R / "data/raw/overture_division_area_ist_2026-10-21.0.parquet").set_crs(4326, allow_override=True)
CTY = A[A.subtype == "county"].to_crs(5254)
CTY = CTY[CTY.representative_point().within(M.union_all().buffer(2000))]
ST = gpd.read_file(R / "data/raw/ibb_rayli_istasyon.geojson").to_crs(5254)
ST = ST[ST.PROJE_ASAMA.astype(str).str.contains("Mevcut")]

# ---------------------------------------------------------------- Fig. 1 map
q = M.r.quantile([0, .2, .4, .6, .8, 1]).to_numpy()
M["cls"] = np.clip(np.searchsorted(q[1:-1], M.r, side="right"), 0, 4)
cols = ["#fdf0e1", "#fbd3a4", "#f5a65b", "#d9701f", "#9c4209"]  # one hue, light to dark
FU = F.dissolve()
EXT = {"b": ((394500, 416500), (4538000, 4555500)), "c": ((410500, 429500), (4540500, 4558500)),
       "d": ((416000, 444500), (4521000, 4545000))}
TITLES = {"b": "Inner western districts", "c": "Bosphorus", "d": "Asian shore"}
LABELS = {"Gaziosmanpaşa": (401500, 4558500), "Sarıyer": (421000, 4566500), "Küçükçekmece": (388000, 4549000),
          "Kadıköy": (431500, 4537500), "Pendik": (446000, 4527000), "Büyükçekmece": (370000, 4548500)}


def draw(a, lw_poly, lw_dist, stations=True):
    CTY.plot(ax=a, color="#d9d9d9", linewidth=0)
    for k in range(5):
        M[M.cls == k].plot(ax=a, color=cols[k], edgecolor="white", linewidth=0.12)
    CTY.boundary.plot(ax=a, color="#4d4d4d", linewidth=lw_dist)
    if stations:
        ST.plot(ax=a, color="#8a8a8a", markersize=0.6 if a is ax else 1.2, zorder=4)
    FU.plot(ax=a, facecolor=C["sky"], alpha=0.35, linewidth=0, zorder=5)
    FU.boundary.plot(ax=a, color="white", linewidth=lw_poly + 1.6, zorder=5)
    FU.boundary.plot(ax=a, color=C["navy"], linewidth=lw_poly, zorder=6)
    a.set_axis_off()


def scalebar(a, km, frac=(0.06, 0.06)):
    x0, x1 = a.get_xlim()
    y0, y1 = a.get_ylim()
    xs, ys = x0 + frac[0] * (x1 - x0), y0 + frac[1] * (y1 - y0)
    a.plot([xs, xs + km * 1000], [ys, ys], color=INK, lw=1.6, solid_capstyle="butt", zorder=8)
    a.text(xs + km * 500, ys + 0.025 * (y1 - y0), f"{km} km", ha="center", fontsize=6.5, color=INK, path_effects=HALO, zorder=8)


fig = plt.figure(figsize=(7.4, 6.9))
gs = fig.add_gridspec(2, 3, height_ratios=[3.6, 2.2], hspace=0.04, wspace=0.05)
ax = fig.add_subplot(gs[0, :])
draw(ax, 0.6, 0.45)
ax.set_xlim(M.total_bounds[0] + 2000, M.total_bounds[2] - 2000)
ax.set_ylim(M.total_bounds[1] - 500, M.total_bounds[3] + 500)
ax.set_aspect("equal")
for k, ((x0, x1), (y0, y1)) in EXT.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.8, ls="--", zorder=9))
    ax.text(x0 + 400, y1 - 2600, k, fontsize=8, fontweight="bold", color=INK, path_effects=HALO, zorder=9)
for nm, (x, y) in LABELS.items():
    ax.text(x, y, nm, fontsize=6.3, color=INK, ha="center", path_effects=HALO, zorder=9)
ax.text(0.30, 0.12, "Sea of Marmara", transform=ax.transAxes, fontsize=7, color=MUTED, style="italic")
ax.text(0.47, 0.94, "Black Sea", transform=ax.transAxes, fontsize=7, color=MUTED, style="italic")
ax.text(0.0, 1.0, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
scalebar(ax, 10, (0.80, 0.10))
xa, ya = ax.get_xlim()[1] - 0.04 * np.ptp(ax.get_xlim()), ax.get_ylim()[0] + 0.12 * np.ptp(ax.get_ylim())
ax.annotate("N", xy=(xa, ya + 7000), xytext=(xa, ya), ha="center", fontsize=8,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1), color=INK)
for j, (k, ((x0, x1), (y0, y1))) in enumerate(EXT.items()):
    az = fig.add_subplot(gs[1, j])
    draw(az, 1.0, 0.8)
    az.set_xlim(x0, x1)
    az.set_ylim(y0, y1)
    az.set_aspect("equal")
    az.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.8, ls="--", zorder=9))
    az.text(0.03, 0.97, f"{k}  {TITLES[k]}", transform=az.transAxes, fontsize=7, fontweight="bold", va="top",
            color=INK, path_effects=HALO, zorder=9)
    scalebar(az, 2)
h = [Patch(color=cols[k], label=f"{q[k]:.1f}–{q[k + 1]:.1f}") for k in range(5)]
h += [Patch(facecolor="#d9d9d9", label="Neighbourhood without matched boundary"),
      Patch(facecolor=C["sky"], alpha=0.5, edgecolor=C["navy"], label="Designated risky area"),
      Line2D([], [], color="#4d4d4d", lw=0.8, label="District boundary"),
      Line2D([], [], marker="o", ls="", color="#8a8a8a", markersize=2.5, label="Rail station (2025 dataset)")]
fig.legend(handles=h, title="Heavily or very heavily damaged buildings per 100 buildings, Mw 7.5 scenario (neighbourhood quintiles)",
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=7.4, title_fontsize=7.8,
           handlelength=1.4, columnspacing=0.9)
fig.subplots_adjust(bottom=0.13, top=0.99, left=0.01, right=0.99)
save(fig, "fig1_map")

# ---------------------------------------------------------------- Fig. 2 shares of scenario damage
T = pd.read_csv(RES / "targeting_by_set.csv").set_index("set")
marks = [("share_captured", "Designated areas", C["blue"], "D"), ("share_random", "Random allocation", C["grey"], "o"),
         ("ideal_dist", "District-constrained benchmark", C["orange"], "^"),
         ("ideal_contig", "Cluster benchmark", C["green"], "s"),
         ("ideal_unc", "Unconstrained benchmark", C["vermillion"], "v")]
fig, (aa, ab) = plt.subplots(2, 1, figsize=(7.2, 5.6), gridspec_kw={"height_ratios": [1, 2.6]})
t = T.loc["all"]
for i, (m, l, c, mk) in enumerate(marks):
    v = 100 * t[m]
    aa.barh(i, v, color=c, height=0.62, alpha=0.9)
    aa.text(v + 0.12, i, f"{v:.2f}%", va="center", fontsize=7.5, color=INK)
aa.set_yticks(range(len(marks)))
aa.set_yticklabels([l for _, l, *_ in marks])
aa.invert_yaxis()
aa.set_xlim(0, 12.5)
aa.set_xlabel("Share of citywide heavily damaged buildings, all designations (%)")
aa.grid(axis="x", color="#eeeeee", lw=0.6)
aa.set_axisbelow(True)
aa.set_title("a", loc="left", fontsize=9, fontweight="bold", x=-0.34)
order = [("all", "All designations"), ("pre6704", "Before Law 6704"), ("post6704", "After Law 6704"),
         ("cohort2017plus", "Published 2017 or later"), ("basis_art2_only", "Article 2 only"),
         ("basis_with_ek1", "Additional Article 1 cited"), ("basis_ek1_only", "Additional Article 1 only")]
dodge = {"share_captured": 0, "share_random": 0, "ideal_dist": 0, "ideal_contig": 0.17, "ideal_unc": -0.17}
for i, (k, lab) in enumerate(order):
    tt = T.loc[k]
    ab.plot([100 * tt.share_captured, 100 * tt.ideal_contig], [i, i], color="#d0dce5", lw=5, zorder=1,
            solid_capstyle="round")
    for m, l, c, mk in marks:
        ab.scatter(100 * tt[m], i + dodge[m], color=c, marker=mk, s=30, zorder=3, label=l if i == 0 else None,
                   edgecolor="white", linewidth=0.5)
    ab.text(12.4, i, f"n = {int(tt.n_decisions)}", va="center", ha="right", fontsize=6.5, color=MUTED)
ab.set_yticks(range(len(order)))
ab.set_yticklabels([l for _, l in order])
ab.invert_yaxis()
ab.set_xlim(0, 12.5)
ab.set_xlabel("Share of citywide heavily damaged buildings (%)")
ab.grid(axis="x", color="#eeeeee", lw=0.6)
ab.set_axisbelow(True)
hb, lb = ab.get_legend_handles_labels()
hb.append(Line2D([], [], color="#d0dce5", lw=5, solid_capstyle="round")); lb.append("Range: designated share to cluster benchmark")
ab.legend(hb, lb, loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=3, frameon=False, fontsize=6.6)
ab.set_title("b", loc="left", fontsize=9, fontweight="bold", x=-0.34)
fig.tight_layout(h_pad=1.8)
save(fig, "fig2_capture")

# ---------------------------------------------------------------- Fig. 3 decision percentiles
P = pd.read_csv(RES / "decision_risk_percentiles.csv", parse_dates=["date"])
DI = D.set_index("karar")
lab = {"art2": ("Article 2 only", C["blue"], "o"), "both": ("Articles 2 and Additional 1", C["orange"], "s"),
       "ek1": ("Additional Article 1 only", C["vermillion"], "v"), "unknown": ("Provision not legible", INK, "o")}
size = lambda n: 14 + 1.9 * np.sqrt(n)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.axhspan(80, 105, color=C["orange"], alpha=0.07, zorder=0)
ax.text(pd.Timestamp("2012-07-01"), 101.5, "top fifth of the city distribution", fontsize=6.3, color=MUTED, va="center")
ax.axhline(50, color="#bbbbbb", lw=0.7, ls=":", zorder=0)
ax.text(pd.Timestamp("2012-07-01"), 47.5, "city median", fontsize=6.3, color=MUTED, ha="left")
cut = pd.Timestamp("2016-04-26")
for (t0, t1), sub in (((P.date.min(), cut), P[~P.post6704]), ((cut, P.date.max()), P[P.post6704])):
    med = sub.pct.median()
    ax.plot([t0, t1], [med, med], color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.text(t1 - pd.Timedelta(days=20), med + 1.8, f"median {med:.0f}", fontsize=6.3, color=MUTED, ha="right")
for b, (l, c, mk) in lab.items():
    s = P[P.basis.fillna("unknown") == b]
    if b == "unknown":
        ax.scatter(s.date, s.pct, s=size(s.n_bld), facecolor="none", edgecolor=c, marker=mk, lw=1.1, label=l, zorder=3)
    else:
        ax.scatter(s.date, s.pct, s=size(s.n_bld), color=c, marker=mk, alpha=0.85, label=l, edgecolor="white",
                   linewidth=0.5, zorder=3)
ax.axvline(cut, color=MUTED, lw=0.8, ls="--")
ax.text(cut + pd.Timedelta(days=25), 96, "Law 6704", fontsize=7, color=MUTED)
notes = {"2013/4577": ("revoked in 2026", (10, 6)), "2012/4099": ("Gaziosmanpaşa 2012/4099", (12, -14)),
         "2012/4125": ("Sarıyer 2012/4125", (-6, -16)), "2016/9526": ("Sarıyer 2016/9526", (14, 10))}
for k, (txt, off) in notes.items():
    r_ = P[P.karar == k]
    if len(r_):
        ax.annotate(txt, (r_.date.iloc[0], r_.pct.iloc[0]), xytext=off, textcoords="offset points", fontsize=6.3,
                    color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6), path_effects=HALO)
rv_ = P[P.karar == "2013/4577"]
ax.scatter(rv_.date, rv_.pct, s=size(rv_.n_bld) + 90, facecolor="none", edgecolor=INK, lw=0.8, zorder=4)
ax.set_ylim(0, 105)
ax.set_xlim(pd.Timestamp("2012-06-01"), pd.Timestamp("2021-07-01"))
ax.set_ylabel("Percentile of scenario damage rate")
ax.set_xlabel("Official Gazette date of the designation")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=7, ncol=4, handletextpad=0.3,
          columnspacing=1.2, markerscale=0.8)
ax.text(0.62, -0.2, "Mapped buildings:", transform=ax.transAxes, ha="right", va="center", fontsize=6.5, color=MUTED)
for n_, x_ in ((10, 0.65), (200, 0.73), (1000, 0.82), (4000, 0.92)):
    ax.scatter([x_], [-0.2], s=size(n_), transform=ax.transAxes, color=MUTED, clip_on=False)
    ax.text(x_ + 0.022, -0.2, f"{n_:,}", transform=ax.transAxes, fontsize=6.5, va="center", color=MUTED)
save(fig, "fig3_decisions")

# ---------------------------------------------------------------- Fig. S2 concentration curve (two panels)
CC = pd.read_csv(RES / "concentration_curve.csv")
fig, (ax, ins) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
for a in (ax, ins):
    a.plot(CC.bld * 100, CC.dmg * 100, color=INK, lw=1.2, label="Buildings ranked by neighbourhood rate")
    a.plot([0, 100], [0, 100], color=C["grey"], lw=0.9, ls="--", label="Random allocation")
    a.set_xlabel("Cumulative share of buildings (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_ylabel("Heavily damaged buildings, cumulative (%)")
ins.set_ylabel("Heavily damaged buildings, cumulative (%)")
ax.add_patch(Rectangle((0, 0), 4, 16, fill=False, ec=MUTED, lw=0.8))
ax.text(5, 17, "b", fontsize=7, color=MUTED)
ax.set_title("a", loc="left", fontsize=9, fontweight="bold")
NT = 1165936
for k, mk, lab in (("all", "D", "All designations"), ("pre6704", "o", "Before Law 6704"),
                   ("post6704", "s", "After Law 6704"), ("basis_ek1_only", "v", "Additional Article 1 only")):
    ins.scatter(T.loc[k, "budget_bld"] / NT * 100, T.loc[k, "share_captured"] * 100, marker=mk, s=22,
                color=C["blue"], zorder=4, label=lab)
ins.scatter(T.loc["all", "budget_bld"] / NT * 100, T.loc["all", "ideal_contig"] * 100, marker="s", s=22,
            color=C["green"], zorder=4, label="Cluster benchmark, all designations")
ins.set_xlim(0, 4)
ins.set_ylim(0, 16)
ins.set_title("b", loc="left", fontsize=9, fontweight="bold")
hh, ll = ins.get_legend_handles_labels()
fig.legend(hh, ll, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(w_pad=2.0, rect=(0, 0.12, 1, 1))
save(fig, "figS2_concentration")

# ---------------------------------------------------------------- Fig. S3 sketch maps and reconstructions
EX = [("2016/8949", "2016_8949/20160628-18_p2.png"), ("2016/9617", "2016_9617/20170103-2_p2.png"),
      ("2016/9192", "2016_9192/20161003-27_p2.png")]
Q = pd.read_csv(R / "out/polygon_final_quality.csv").drop_duplicates("karar").set_index("karar")
fig, axs = plt.subplots(2, 3, figsize=(7.2, 6.4), gridspec_kw={"height_ratios": [1.25, 1]})
for j, (k, img) in enumerate(EX):
    a0, a1 = axs[0, j], axs[1, j]
    p = R / "data/raw/annex" / img
    if p.exists():
        a0.imshow(plt.imread(p), cmap="gray")
    a0.set_axis_off()
    a0.set_title(f"{k}: sketch map", fontsize=7)
    g = F[F.karar == k]
    if len(g):
        x0, y0, x1, y1 = g.total_bounds
        pad = 0.15 * max(x1 - x0, y1 - y0)
        M.plot(ax=a1, color="#f2f2f2", edgecolor="#bbbbbb", linewidth=0.4)
        g.plot(ax=a1, facecolor=C["sky"], alpha=0.4, edgecolor=C["navy"], linewidth=0.9)
        a1.set_xlim(x0 - pad, x1 + pad)
        a1.set_ylim(y0 - pad, y1 + pad)
        a1.set_aspect("equal")
        qq = Q.loc[k]
        a1.set_title(f"reconstruction: {qq.area_ha:.1f} ha (stated {qq.printed_ha:.1f} ha)", fontsize=7)
    a1.set_xticks([])
    a1.set_yticks([])
fig.tight_layout()
save(fig, "figS3_sketch")

# ---------------------------------------------------------------- Fig. S4 decision 2012/4099: eleven sketch maps and the reconstruction
from PIL import Image
pages = [R / "data/raw/annex/2012_4099" / f"20130126-7-1_p{i}.png" for i in range(1, 22, 2)]
ims = [Image.open(q).convert("L") for q in pages if q.exists()]
if ims:
    fig = plt.figure(figsize=(7.2, 9.6))
    gs = fig.add_gridspec(4, 6, height_ratios=[1, 1, 0.08, 2.3])
    for i, im in enumerate(ims):
        ax = fig.add_subplot(gs[i // 6, i % 6])
        ax.imshow(np.asarray(im.resize((im.size[0] // 3, im.size[1] // 3))), cmap="gray")
        ax.set_axis_off()
        ax.set_title(f"{i + 1}", fontsize=8, fontweight="bold")
    a1 = fig.add_subplot(gs[3, :])
    g = F[F.karar == "2012/4099"].explode(index_parts=False).reset_index(drop=True)
    x0, y0, x1, y1 = g.total_bounds
    pad = 0.06 * max(x1 - x0, y1 - y0)
    M.plot(ax=a1, color="#f2f2f2", edgecolor="#bbbbbb", linewidth=0.4)
    g.plot(ax=a1, facecolor=C["sky"], alpha=0.45, edgecolor=C["navy"], linewidth=0.9)
    # number the rings in the order of their coordinate tables (pages 2, 4, ..., 22 of the annex)
    G6 = gpd.read_file(R / "out/riskli_alan_polygons_seq.gpkg")
    G6 = G6[G6.karar == "2012/4099"].sort_values("part").reset_index(drop=True)
    for n, geom in enumerate(G6.geometry):
        pt = geom.representative_point()
        a1.text(pt.x, pt.y, str(n + 1), fontsize=7, fontweight="bold", ha="center", va="center", color=INK)
    a1.set_xlim(x0 - pad, x1 + pad)
    a1.set_ylim(y0 - pad, y1 + pad)
    a1.set_aspect("equal")
    a1.set_xticks([]); a1.set_yticks([])
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.plot([x1 - 1000, x1], [y0 - pad * 0.5] * 2, color=INK, lw=2)
    a1.text(x1 - 500, y0 - pad * 0.3, "1 km", ha="center", fontsize=6)
    a1.set_title("rings used in the analysis, numbered by coordinate table", fontsize=7)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
    save(fig, "figS4_4099")
print("figures written")
