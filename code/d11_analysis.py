"""Main analysis: how well did risky-area declarations target expected earthquake damage in Istanbul?

Inputs (all built earlier in src/): IBB neighbourhood building stock (2017) and Mw 7.5 scenario; neighbourhood
polygons (d09); final decision polygons with quality flags (d08); legal basis (d10); Overture building footprints
(centroids) for coverage weights; IBB rail stations.

Definitions (fixed in MAKALE_TANIMI.md):
  risk r_m         expected very heavy + heavy damaged buildings per building in neighbourhood m (scenario / MAKS 2017)
  coverage c_m(S)  share of the neighbourhood's footprint buildings inside the union of the polygons of decision set S
  budget B(S)      sum_m c_m * N_m  (N_m = MAKS building count)
  captured D(S)    sum_m c_m * H_m  (H_m = expected heavily damaged buildings; risk assumed uniform inside m)
  random           B/N_tot * H_tot
  ideal            the same budget filled in descending order of r_m (fractional knapsack), three versions:
                   unconstrained; within district (each district keeps its own budget); contiguous clusters
                   (one cluster per declaration, grown greedily from the highest-risk free neighbourhood through
                   adjacent neighbourhoods until the declaration's building budget is filled)
  targeting efficiency TE = (D - random) / (ideal - random)   (0 = random, 1 = ideal)
  AUC              declared (c_m > 0) vs not, scored by r_m; partial AUC for false-positive rate <= 0.2
                   (McClish standardisation, sklearn)
  decision risk percentile: building-weighted percentile of the mean r of the buildings a decision covers, within the
                   city distribution of r over buildings
Uncertainty: district block bootstrap (B=1000) for AUC and TE; permutation test (10,000) for differences in decision
risk percentiles between groups.
Outputs: out/results/*.csv, out/results/summary.json"""
import json, warnings
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
O = R / "out/results"
O.mkdir(exist_ok=True)
rng = np.random.default_rng(20261109)
CUT_6704 = pd.Timestamp("2016-04-26")

# ---------------------------------------------------------------- neighbourhood panel
B = pd.read_csv(R / "data/raw/ibb_mahalle_bina_2017.csv", sep=";", encoding="cp1254")
S = pd.read_csv(R / "data/raw/ibb_deprem_senaryosu.csv", sep=None, engine="python", encoding="cp1254")
X = B.merge(S.drop(columns=["ilce_adi", "mahalle_adi"]), left_on="mahalle_uavt", right_on="mahalle_koy_uavt")
X = X.rename(columns={"mahalle_uavt": "uavt"})
X["N"] = X[["1980_oncesi", "1980-2000_arasi", "2000_sonrasi"]].sum(axis=1)
X["H"] = X.cok_agir_hasarli_bina_sayisi + X.agir_hasarli_bina_sayisi
X = X[X.N > 0].copy()
X["r"] = X.H / X.N
X["pre80"] = X["1980_oncesi"] / X.N
X["pre00"] = (X["1980_oncesi"] + X["1980-2000_arasi"]) / X.N
X["death_rate"] = X.can_kaybi_sayisi / X.N
M = gpd.read_file(R / "out/mahalle_polygons.gpkg")[["uavt", "geometry"]]
X = X.merge(M, on="uavt", how="left")
X = gpd.GeoDataFrame(X, geometry="geometry", crs=5254)
X["has_poly"] = X.geometry.notna()

# ---------------------------------------------------------------- decisions
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
D = D[D.kind == "declared"].copy()
D["date"] = pd.to_datetime(D.rg_date)
LB = pd.read_csv(R / "out/legal_basis.csv").drop_duplicates("karar").set_index("karar")
D["basis"] = D.karar.map(LB.basis)
D["post6704"] = D.date >= CUT_6704
D["cohort17"] = D.date >= "2017-01-01"
F = gpd.read_file(R / "out/riskli_alan_final.gpkg")
Q = pd.read_csv(R / "out/polygon_final_quality.csv").drop_duplicates("karar").set_index("karar")
F["hiconf"] = F.karar.map(Q.quality).isin(["area_ok_2pct", "area_ok_10pct", "no_printed_area_valid_ring"])
F = F[F.karar.isin(D.karar)]
F["geometry"] = F.geometry.make_valid()

# ---------------------------------------------------------------- building centroids
tiles = sorted((R / "data/raw/bld_tiles").glob("*.parquet"))
bl = pd.concat([gpd.read_parquet(t, columns=["id", "geometry"]) for t in tiles]).drop_duplicates("id")
bl = gpd.GeoDataFrame(bl[["id"]], geometry=gpd.GeoSeries(bl.geometry.values).set_crs(4326, allow_override=True)
                      .to_crs(5254).centroid.values, crs=5254)
bm = gpd.sjoin(bl, X[X.has_poly][["uavt", "geometry"]], predicate="within", how="inner")[["id", "uavt", "geometry"]]
bm = bm.drop_duplicates("id")
nb_osm = bm.groupby("uavt").size()
X["N_osm"] = X.uavt.map(nb_osm).fillna(0)
X["completeness"] = X.N_osm / X.N
inpoly = gpd.sjoin(bm, F[["karar", "hiconf", "geometry"]], predicate="within", how="inner")
inpoly = inpoly[["id", "uavt", "karar", "hiconf"]]


def coverage(decisions, hiconf_only=False, exclude=None):
    """c_m for a set of decisions: share of footprint buildings of m inside the union of their polygons;
    exclude: decisions whose buildings are removed (e.g. areas already declared in an earlier period)"""
    p = inpoly[inpoly.karar.isin(decisions)]
    if hiconf_only:
        p = p[p.hiconf]
    if exclude is not None:
        p = p[~p.id.isin(inpoly[inpoly.karar.isin(exclude)].id)]
    n = p.drop_duplicates("id").groupby("uavt").size()
    return (X.uavt.map(n).fillna(0) / X.N_osm.replace(0, np.nan)).fillna(0).clip(0, 1).to_numpy()


# ---------------------------------------------------------------- adjacency for contiguous benchmark
Xp = X[X.has_poly].reset_index(drop=True)
idx = {u: i for i, u in enumerate(X.uavt)}
nbr = {u: [] for u in X.uavt}
sj = gpd.sjoin(Xp[["uavt", "geometry"]], Xp[["uavt", "geometry"]].assign(geometry=Xp.buffer(5)),
               predicate="intersects")
for a, b in zip(sj.uavt_left, sj.uavt_right):
    if a != b:
        nbr[a].append(b)

Nv, Hv, rv, dv = X.N.to_numpy(float), X.H.to_numpy(float), X.r.to_numpy(float), X.ilce_adi.to_numpy()
uv = X.uavt.to_numpy()


def fill(order, budget, cap):
    """fractional knapsack: take buildings in the given order until budget is used; return damage captured"""
    got, left = 0.0, budget
    for i in order:
        if left <= 0:
            break
        take = min(cap[i], left)
        got += take * rv[i]
        left -= take
    return got


def ideal_unconstrained(c, sel=None):
    sel = np.arange(len(X)) if sel is None else sel
    budget = (c[sel] * Nv[sel]).sum()
    order = sel[np.argsort(-rv[sel], kind="stable")]
    return fill(order, budget, Nv.copy())


def ideal_within_district(c, sel=None):
    sel = np.arange(len(X)) if sel is None else sel
    got = 0.0
    for d in np.unique(dv[sel]):
        s = sel[dv[sel] == d]
        got += fill(s[np.argsort(-rv[s], kind="stable")], (c[s] * Nv[s]).sum(), Nv.copy())
    return got


HASP = X.has_poly.to_numpy()
# rook adjacency (shared boundary of at least 1 m) for the sensitivity of the contiguous benchmark
nbr_rook = {u: [] for u in X.uavt}
_g = dict(zip(Xp.uavt, Xp.geometry))
for a, b in zip(sj.uavt_left, sj.uavt_right):
    if a != b and _g[a].boundary.intersection(_g[b].buffer(5)).length >= 1:
        nbr_rook[a].append(b)
DATE = D.set_index("karar").date


def ideal_contiguous(decisions, order="size", adj=None, info=False):
    """Contiguous neighbourhood benchmark. Each declaration is replaced by a cluster of adjacent mapped
    neighbourhoods holding the same number of buildings. Budgets of overlapping declarations are scaled so that
    they sum to the budget of their union. A cluster starts at the free mapped neighbourhood with the highest
    damage rate and annexes the adjacent free neighbourhood with the highest rate; the last one may be used in
    part, and no building is used twice. If a cluster cannot grow (island or exhausted surroundings), the rest of
    its budget starts a new cluster. order: 'size' (largest budget first), 'size_asc' or 'date'."""
    adj = nbr if adj is None else adj
    cap = np.where(HASP, Nv, 0.0)
    got, used, reseeds, split = 0.0, 0.0, 0, {}
    raw = [(k, (coverage([k]) * Nv).sum()) for k in decisions]
    tot = sum(b for _, b in raw)
    union_budget = (coverage(decisions) * Nv).sum()
    raw = [(k, b * union_budget / tot) for k, b in raw if b > 0] if tot > 0 else []
    if order == "size":
        raw.sort(key=lambda t: -t[1])
    elif order == "size_asc":
        raw.sort(key=lambda t: t[1])
    else:
        raw.sort(key=lambda t: DATE[t[0]])
    for kk, b in raw:
        left, first = b, True
        while left > 1e-9:
            free = np.where(cap > 0)[0]
            if len(free) == 0:
                break
            if not first:
                reseeds += 1
                split[kk] = split.get(kk, 1) + 1
            first = False
            i, frontier = free[np.argmax(rv[free])], set()
            while left > 1e-9:
                take = min(cap[i], left)
                got += take * rv[i]
                used += take
                cap[i] -= take
                left -= take
                frontier |= {idx[n] for n in adj[uv[i]]}
                cand = [j for j in frontier if cap[j] > 0]
                if not cand or left <= 1e-9:
                    break
                i = max(cand, key=lambda j: rv[j])
    if info:
        return got, dict(union_budget=union_budget, allocated=used, reseeds=reseeds, n_decl=len(raw), split=split)
    return got


def metrics(c, sel=None, decisions=None):
    sel = np.arange(len(X)) if sel is None else sel
    budget = (c[sel] * Nv[sel]).sum()
    cap = (c[sel] * Hv[sel]).sum()
    rand = budget / Nv[sel].sum() * Hv[sel].sum()
    out = dict(budget_bld=budget, captured=cap, random=rand,
               share_captured=cap / Hv[sel].sum(), share_random=rand / Hv[sel].sum())
    # relative risk of the covered buildings: against the city mean, and against the mean of their own districts
    out["rr_city"] = (cap / budget) / (Hv[sel].sum() / Nv[sel].sum()) if budget > 0 else np.nan
    exp_d = 0.0
    for d in np.unique(dv[sel]):
        s_ = sel[dv[sel] == d]
        exp_d += (c[s_] * Nv[s_]).sum() * Hv[s_].sum() / Nv[s_].sum()
    out["rr_district"] = cap / exp_d if exp_d > 0 else np.nan
    for name, f in (("unc", lambda: ideal_unconstrained(c, sel)), ("dist", lambda: ideal_within_district(c, sel))):
        ide = f()
        out[f"ideal_{name}"] = ide / Hv[sel].sum()
        out[f"TE_{name}"] = (cap - rand) / (ide - rand) if ide > rand else np.nan
    if decisions is not None:
        ide = ideal_contiguous(decisions)
        out["ideal_contig"] = ide / Hv.sum()
        out["TE_contig"] = (cap - rand) / (ide - rand) if ide > rand else np.nan
    y = c[sel] > 0
    if 0 < y.sum() < len(sel):
        out["AUC"] = roc_auc_score(y, rv[sel])
        out["pAUC20"] = roc_auc_score(y, rv[sel], max_fpr=0.2)
        out["AUC_pre80"] = roc_auc_score(y, X.pre80.to_numpy()[sel])
    out["n_declared_nbhd"] = int(y.sum())
    return out


def boot(c, B=1000, base=None):
    """district block bootstrap; base: optional subset of neighbourhoods kept in every resample"""
    dist = np.unique(dv)
    keep = np.ones(len(dv), bool) if base is None else np.isin(np.arange(len(dv)), base)
    res = []
    for _ in range(B):
        pick = rng.choice(dist, len(dist), replace=True)
        sel = np.concatenate([np.where((dv == d) & keep)[0] for d in pick])
        m = metrics(c, sel)
        res.append({k: m.get(k, np.nan) for k in ("AUC", "pAUC20", "TE_unc", "rr_city", "rr_district", "share_captured")})
    return pd.DataFrame(res)


# ---------------------------------------------------------------- decision sets
sets = {
    "all": D.karar.tolist(),
    "pre6704": D[~D.post6704].karar.tolist(),
    "post6704": D[D.post6704].karar.tolist(),
    "cohort2017plus": D[D.cohort17].karar.tolist(),
    "basis_art2_only": D[D.basis == "art2"].karar.tolist(),
    "basis_with_ek1": D[D.basis.isin(["ek1", "both"])].karar.tolist(),
    "basis_ek1_only": D[D.basis == "ek1"].karar.tolist(),
}
rows, bootrows = [], []
for name, ks in sets.items():
    c = coverage(ks)
    m = metrics(c, decisions=ks)
    m.update(set=name, n_decisions=len(ks), n_with_polygon=int(F[F.karar.isin(ks)].karar.nunique()))
    bs = boot(c, 1000)
    for k in ("AUC", "pAUC20", "TE_unc", "rr_city", "rr_district", "share_captured"):
        m[f"{k}_lo"], m[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])
    bs["set"] = name
    bootrows.append(bs)
    rows.append(m)
    print(name, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, flush=True)
T = pd.DataFrame(rows)
T.to_csv(O / "targeting_by_set.csv", index=False)
BS = pd.concat(bootrows)
BS.to_csv(O / "bootstrap_draws.csv", index=False)
# paired difference post - pre: both periods evaluated on the same district resample in every draw
c_pre, c_post = coverage(sets["pre6704"]), coverage(sets["post6704"])
KEYS = ["AUC", "TE_unc", "rr_city", "rr_district"]
dd, dist_ids = [], np.unique(dv)
for _ in range(1000):
    pick = rng.choice(dist_ids, len(dist_ids), replace=True)
    sel = np.concatenate([np.where(dv == q_)[0] for q_ in pick])
    a, b = metrics(c_pre, sel), metrics(c_post, sel)
    dd.append({k: b.get(k, np.nan) - a.get(k, np.nan) for k in KEYS})
d = pd.DataFrame(dd)
period_diff = {k: dict(point=float(T.set_index("set").loc["post6704", k] - T.set_index("set").loc["pre6704", k]),
                       lo=float(np.nanpercentile(d[k], 2.5)), hi=float(np.nanpercentile(d[k], 97.5)),
                       share_below_0=float((d[k] < 0).mean())) for k in KEYS}

# ---------------------------------------------------------------- robustness
def add_ci(m, bs):
    for k in ("TE_unc", "rr_city", "rr_district", "AUC"):
        m[f"{k}_lo"], m[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])


rob = []
for label, c in (("high-confidence polygons only", coverage(sets["all"], hiconf_only=True)),
                 ("neighbourhood indicator (all 72 declarations, c=1)",
                  X.uavt.isin(pd.read_csv(R / "out/istanbul_decl_mahalle.csv").query("kind=='declared'").uavt
                              .dropna().astype(int)).astype(float).to_numpy()),
                 ("footprint completeness 0.7-1.3 only", None)):
    if c is None:
        sel = np.where((X.completeness >= 0.7) & (X.completeness <= 1.3))[0]
        m = metrics(coverage(sets["all"]), sel)
        add_ci(m, boot(coverage(sets["all"]), 1000, base=sel))
    else:
        m = metrics(c)
        add_ci(m, boot(c, 1000))
    m["spec"] = label
    rob.append(m)
for col, lab in (("pre80", "risk = pre-1980 share"), ("pre00", "risk = pre-2000 share"),
                 ("death_rate", "risk = expected deaths per building")):
    keep = rv.copy()
    rv[:] = X[col].to_numpy(float)
    Hv_keep = Hv.copy()
    Hv[:] = rv * Nv
    m = metrics(coverage(sets["all"]))
    add_ci(m, boot(coverage(sets["all"]), 1000))
    m["spec"] = lab
    rob.append(m)
    rv[:], Hv[:] = keep, Hv_keep
# without the 2013 declaration revoked in 2026; and with every polygon buffered by 100 m (OCR and edge effects)
for lab, ks in (("excluding declaration revoked in 2026", [k for k in sets["all"] if k != "2013/4577"]),
                ("pre-6704 excluding declaration revoked in 2026", [k for k in sets["pre6704"] if k != "2013/4577"])):
    m = metrics(coverage(ks))
    add_ci(m, boot(coverage(ks), 1000))
    m["spec"] = lab
    rob.append(m)
_inpoly = inpoly
inpoly = gpd.sjoin(bm, F.assign(geometry=F.buffer(100))[["karar", "hiconf", "geometry"]], predicate="within",
                   how="inner")[["id", "uavt", "karar", "hiconf"]]
for lab, ks in (("polygons buffered by 100 m", sets["all"]), ("polygons buffered by 100 m, before 6704", sets["pre6704"]),
                ("polygons buffered by 100 m, after 6704", sets["post6704"])):
    m = metrics(coverage(ks))
    add_ci(m, boot(coverage(ks), 1000))
    m["spec"] = lab
    rob.append(m)
inpoly = _inpoly
# uncertain polygons replaced by the convex hull of their points (an upper envelope of their extent)
Fh = F.dissolve("karar", aggfunc={"hiconf": "max"}).reset_index()
Fh["geometry"] = [g if h else g.convex_hull for g, h in zip(Fh.geometry, Fh.hiconf)]
inpoly = gpd.sjoin(bm, Fh[["karar", "hiconf", "geometry"]], predicate="within", how="inner")[["id", "uavt", "karar", "hiconf"]]
for lab, ks in (("uncertain polygons as convex hulls", sets["all"]), ("convex hulls, before 6704", sets["pre6704"]),
                ("convex hulls, after 6704", sets["post6704"])):
    m = metrics(coverage(ks))
    add_ci(m, boot(coverage(ks), 1000))
    m["spec"] = lab
    rob.append(m)
inpoly = _inpoly
pd.DataFrame(rob).to_csv(O / "robustness.csv", index=False)

# ---------------------------------------------------------------- decision-level risk percentiles
wr = np.repeat(rv, Nv.astype(int))
wr.sort()


def pct(v):
    return 100 * np.searchsorted(wr, v, side="right") / len(wr)


dec = []
for _, r in D.iterrows():
    p = inpoly[inpoly.karar == r.karar].drop_duplicates("id")
    if len(p) == 0:
        continue
    w = p.groupby("uavt").size()
    rr = X.set_index("uavt").r.reindex(w.index)
    mean_r = float((rr * w).sum() / w.sum())
    dec.append(dict(karar=r.karar, date=r.date, basis=r.basis, post6704=r.post6704, cohort17=r.cohort17,
                    n_bld=int(w.sum()), mean_r=mean_r, pct=pct(mean_r),
                    hiconf=bool(F[F.karar == r.karar].hiconf.any())))
DEC = pd.DataFrame(dec)
DEC.to_csv(O / "decision_risk_percentiles.csv", index=False)


def perm(a, b, n=10000):
    a, b = np.asarray(a), np.asarray(b)
    obs = b.mean() - a.mean()
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        cnt += abs(pool[len(a):].mean() - pool[:len(a)].mean()) >= abs(obs)
    return obs, (cnt + 1) / (n + 1)


tests = {}
for lab, g1, g2 in (("post6704 - pre6704", DEC[~DEC.post6704].pct, DEC[DEC.post6704].pct),
                    ("ek1 involved - art2 only", DEC[DEC.basis == "art2"].pct, DEC[DEC.basis.isin(["ek1", "both"])].pct),
                    ("2017+ - before 2017", DEC[~DEC.cohort17].pct, DEC[DEC.cohort17].pct)):
    obs, p = perm(g1, g2)
    tests[lab] = dict(diff=float(obs), p=float(p), n1=int(len(g1)), n2=int(len(g2)),
                      median1=float(np.median(g1)), median2=float(np.median(g2)))

# ---------------------------------------------------------------- selection model (neighbourhood level)
import statsmodels.formula.api as smf

st = gpd.read_file(R / "data/raw/ibb_rayli_istasyon.geojson").to_crs(5254)
st = st[st.PROJE_ASAMA.astype(str).str.contains("Mevcut|İşletme|Isletme|Hizmet", case=False, regex=True)] \
    if st.PROJE_ASAMA.astype(str).str.contains("Mevcut|İşletme|Isletme|Hizmet", case=False, regex=True).any() else st
cbd = gpd.GeoSeries.from_xy([28.9744], [41.0082], crs=4326).to_crs(5254).iloc[0]  # historic peninsula (Eminönü)
ctr = X.geometry.representative_point()
Z = X[X.has_poly].copy()
Z["c_all"] = coverage(sets["all"])[X.has_poly.to_numpy()]
Z["declared"] = (Z.c_all > 0).astype(int)
Z["ln_d_cbd"] = np.log1p(ctr[X.has_poly].distance(cbd) / 1000)
Z["ln_d_rail"] = np.log1p(ctr[X.has_poly].apply(lambda p: st.distance(p).min()) / 1000)
Z["ln_N"] = np.log(Z.N)
for v in ("r", "pre80", "ln_d_cbd", "ln_d_rail", "ln_N"):
    Z[f"z_{v}"] = (Z[v] - Z[v].mean()) / Z[v].std()
fits = {}
for lab, f in (("risk only", "declared ~ z_r"),
               ("with controls", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N"),
               ("district fixed effects", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N + C(ilce_adi)"),
               ("rail x risk interaction", "declared ~ z_r * z_ln_d_rail + z_pre80 + z_ln_d_cbd + z_ln_N")):
    # with district fixed effects, districts without any declaration are perfectly predicted and carry no
    # information; the model is fitted on districts with at least one declared neighbourhood
    data = Z[Z.groupby("ilce_adi").declared.transform("max") == 1] if "C(ilce_adi)" in f else Z
    try:
        mdl = smf.logit(f, data=data).fit(disp=0, maxiter=200, cov_type="cluster",
                                          cov_kwds={"groups": data.ilce_adi.astype("category").cat.codes})
        fits[lab] = mdl
    except Exception as e:
        print("model failed", lab, e)
coef = []
for lab, mdl in fits.items():
    for v in [p for p in mdl.params.index if not p.startswith("C(")]:
        ci = mdl.conf_int().loc[v]
        coef.append(dict(model=lab, term=v, OR=np.exp(mdl.params[v]), lo=np.exp(ci[0]), hi=np.exp(ci[1]),
                         p=mdl.pvalues[v], n=int(mdl.nobs), pseudoR2=mdl.prsquared))
pd.DataFrame(coef).to_csv(O / "selection_model.csv", index=False)

# ---------------------------------------------------------------- spatial autocorrelation and district level
from libpysal.weights import Queen
from esda.moran import Moran

w = Queen.from_dataframe(Z.reset_index(drop=True), silence_warnings=True)
w.transform = "r"
mi_decl = Moran(Z.declared.to_numpy(), w, permutations=999)
mi_r = Moran(Z.r.to_numpy(), w, permutations=999)
cd = coverage(sets["all"])
DI = X.assign(cov_b=cd * X.N, cov_h=cd * X.H).groupby("ilce_adi").agg(N=("N", "sum"), H=("H", "sum"),
                                                                       cov_b=("cov_b", "sum"), cov_h=("cov_h", "sum"))
DI["r"] = DI.H / DI.N
DI["declared"] = DI.cov_b > 0
district_auc = roc_auc_score(DI.declared, DI.r) if 0 < DI.declared.sum() < len(DI) else None
from scipy.stats import mannwhitneyu
district_auc_p = float(mannwhitneyu(DI.r[DI.declared], DI.r[~DI.declared], alternative="two-sided").pvalue)
bs_d = []
for _ in range(2000):
    s_ = DI.sample(len(DI), replace=True, random_state=int(rng.integers(1e9)))
    if 0 < s_.declared.sum() < len(s_):
        bs_d.append(roc_auc_score(s_.declared, s_.r))
district_auc_ci = [float(np.percentile(bs_d, 2.5)), float(np.percentile(bs_d, 97.5))]
# overlap between periods and the post-2016 declarations restricted to areas not declared before
B_pre, B_post, B_all = ((coverage(sets[k]) * X.N).sum() for k in ("pre6704", "post6704", "all"))
overlap_bld = float(B_pre + B_post - B_all)
m_new = metrics(coverage(sets["post6704"], exclude=sets["pre6704"]), decisions=None)
bs_new = boot(coverage(sets["post6704"], exclude=sets["pre6704"]), 1000)
post_new = {k: float(m_new[k]) for k in ("budget_bld", "share_captured", "share_random", "rr_city", "rr_district", "TE_unc", "AUC")}
for k in ("rr_city", "rr_district", "TE_unc", "AUC"):
    post_new[f"{k}_ci"] = [float(np.nanpercentile(bs_new[k], 2.5)), float(np.nanpercentile(bs_new[k], 97.5))]

# profile of the covered stock against the city: age, height band, damage rate (covered-building weights)
X["low14"] = X["1-4 kat_arasi"] / X[["1-4 kat_arasi", "5-9 kat_arasi", "9-19 kat_arasi"]].sum(axis=1).replace(0, np.nan)
X["mid59"] = X["5-9 kat_arasi"] / X[["1-4 kat_arasi", "5-9 kat_arasi", "9-19 kat_arasi"]].sum(axis=1).replace(0, np.nan)
wcov = cd * X.N
profile = {}
for v in ("r", "pre80", "pre00", "low14", "mid59", "death_rate"):
    ok = X[v].notna()
    profile[v] = dict(covered=float(np.average(X.loc[ok, v], weights=wcov[ok])) if wcov[ok].sum() > 0 else None,
                      city=float(np.average(X.loc[ok, v], weights=X.N[ok])))
pd.DataFrame(profile).T.to_csv(O / "covered_stock_profile.csv")

# ---------------------------------------------------------------- additional checks written to additional_checks.json
RC = {}
# (1) analysis universe: municipal tables (959) against neighbourhoods with mapped boundaries (938)
mi = np.where(HASP)[0]
RC["universe"] = dict(n_all=int(len(X)), n_mapped=int(HASP.sum()), N_all=float(Nv.sum()), H_all=float(Hv.sum()),
                      N_mapped=float(Nv[mi].sum()), H_mapped=float(Hv[mi].sum()),
                      unmatched_named_in_titles=int(X[~X.has_poly].uavt.isin(
                          pd.read_csv(R / "out/istanbul_decl_mahalle.csv").uavt.dropna().astype(int)).sum()))
RC["mapped_universe"] = {}
for k in ("all", "pre6704", "post6704"):
    m = metrics(coverage(sets[k]), mi)
    RC["mapped_universe"][k] = {q: float(m[q]) for q in ("share_captured", "share_random", "ideal_unc", "ideal_dist",
                                                          "rr_city", "rr_district", "TE_unc", "AUC")}
# (2) contiguous benchmark: budget conservation, cluster order and adjacency rule
RC["contiguous"] = {}
for k in ("all", "pre6704", "post6704"):
    for order in ("size", "date", "size_asc"):
        for an, adj in (("queen", nbr), ("rook", nbr_rook)):
            g, inf = ideal_contiguous(sets[k], order=order, adj=adj, info=True)
            RC["contiguous"][f"{k}|{order}|{an}"] = dict(share=g / Hv.sum(), **{q: (v if q == "split" else float(v))
                                                                                  for q, v in inf.items()})
# (3) influence of single declarations and single districts
infl = {}
for k in ("all", "pre6704", "post6704"):
    vals = []
    for q in sets[k]:
        m = metrics(coverage([x for x in sets[k] if x != q]))
        vals.append(dict(karar=q, rr_city=m["rr_city"], rr_district=m["rr_district"], share=m["share_captured"]))
    v = pd.DataFrame(vals)
    infl[k] = dict(rr_city=[float(v.rr_city.min()), float(v.rr_city.max())],
                   rr_district=[float(v.rr_district.min()), float(v.rr_district.max())],
                   named={q: v.set_index("karar").loc[q].to_dict() for q in ("2012/4099", "2012/4125", "2016/9526")
                          if q in set(v.karar)})
c_p = coverage([x for x in sets["post6704"] if x != "2016/9526"])
c_q = coverage([x for x in sets["pre6704"] if x != "2012/4125"])
infl["both_sariyer_removed"] = dict(pre=float(metrics(c_q)["rr_district"]), post=float(metrics(c_p)["rr_district"]))
ek1 = sets["basis_ek1_only"]
infl["ek1_only_drop_one"] = [float(metrics(coverage([x for x in ek1 if x != q]))["rr_city"]) for q in ek1]
infl["ek1_only_buildings"] = {q: float((coverage([q]) * Nv).sum()) for q in ek1}
lodo = []
for dd_ in np.unique(dv):
    sel = np.where(dv != dd_)[0]
    lodo.append(dict(district=dd_, diff=metrics(c_post, sel)["rr_district"] - metrics(c_pre, sel)["rr_district"]))
lodo = pd.DataFrame(lodo)
infl["period_diff_leave_one_district_out"] = dict(min=float(lodo["diff"].min()), max=float(lodo["diff"].max()),
                                                   argmax=str(lodo.loc[lodo["diff"].idxmax(), "district"]))
RC["influence"] = infl
# (11) BCa sensitivity: district bootstrap draws with acceleration from leave-one-district-out jackknife
from scipy.stats import norm
def bca(theta, draws, jack, level=0.95):
    draws = np.asarray(draws, float); draws = draws[np.isfinite(draws)]
    jack = np.asarray(jack, float)
    z0 = norm.ppf(np.clip((draws < theta).mean() + 0.5 * (draws == theta).mean(), 1e-6, 1 - 1e-6))
    u = jack.mean() - jack
    a = (u ** 3).sum() / (6 * ((u ** 2).sum()) ** 1.5)
    out = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        zq = z0 + norm.ppf(q)
        out.append(float(np.percentile(draws, 100 * norm.cdf(z0 + zq / (1 - a * zq)))))
    return dict(point=float(theta), lo=out[0], hi=out[1], z0=float(z0), a=float(a), n_draws=int(len(draws)))
BCA = {}
_TS = T.set_index("set")
for nm in ("all", "pre6704", "post6704"):
    cc = coverage(sets[nm])
    jk = [metrics(cc, np.where(dv != q_)[0]) for q_ in np.unique(dv)]
    for k in ("rr_city", "rr_district"):
        BCA[f"{nm}_{k}"] = bca(_TS.loc[nm, k], BS[BS.set == nm][k], [j[k] for j in jk])
for k in ("rr_city", "rr_district"):
    jk = [metrics(c_post, np.where(dv != q_)[0])[k] - metrics(c_pre, np.where(dv != q_)[0])[k] for q_ in np.unique(dv)]
    BCA[f"diff_{k}"] = bca(period_diff[k]["point"], d[k], jk)
RC["bca"] = BCA
# (12) weight of 2012/4099 among uncertain boundaries; leave-out row; resampling bookkeeping
_rng_main = rng
rng = np.random.default_rng(20261110)  # separate stream so earlier intervals are unchanged
unc = inpoly[~inpoly.hiconf]
hic_ids = set(inpoly[inpoly.hiconf].id)
U = dict(gross_footprints_uncertain=int(unc.groupby("karar").id.nunique().sum()),
         unique_footprints_uncertain=int(unc.id.nunique()),
         unique_uncertain_not_in_hiconf=int(len(set(unc.id) - hic_ids)),
         footprints_4099=int(inpoly[inpoly.karar == "2012/4099"].id.nunique()),
         unique_4099_not_in_other=int(len(set(inpoly[inpoly.karar == "2012/4099"].id) - set(inpoly[inpoly.karar != "2012/4099"].id))),
         quality_4099=str(Q.quality.get("2012/4099")),
         uncertain_unread=[k for k in D.karar if Q.quality.get(k) == "no_points"],
         inventory_scaled_uncertain=float((coverage([k for k in sets["all"] if not F[F.karar == k].hiconf.any()]) * Nv).sum()),
         inventory_scaled_4099=float((coverage(["2012/4099"]) * Nv).sum()))
X4099 = {}
for nm in ("all", "pre6704"):
    ks = [k for k in sets[nm] if k != "2012/4099"]
    cc = coverage(ks)
    m = metrics(cc)
    bs = boot(cc, 1000)
    X4099[nm] = dict(budget=float(m["budget_bld"]), share=float(m["share_captured"]),
                     **{k: float(m[k]) for k in ("rr_city", "rr_district", "TE_unc")},
                     **{f"{k}_ci": [float(x) for x in np.nanpercentile(bs[k], [2.5, 97.5])] for k in ("rr_city", "rr_district", "TE_unc")})
X4099["diff_rr_district"] = float(metrics(c_post)["rr_district"] - X4099["pre6704"]["rr_district"])
U["without_4099"] = X4099
dpos = lambda cc: int(len(np.unique(dv[np.asarray(cc) > 0])))
U["districts_positive"] = dict(all=dpos(coverage(sets["all"])), pre=dpos(c_pre), post=dpos(c_post))
U["paired_draws"] = dict(planned=1000, nan={k: int(d[k].isna().sum()) for k in d.columns})
U["set_draws_nan"] = {nm: int(BS[BS.set == nm].rr_district.isna().sum()) for nm in BS.set.unique()}
RC["round5"] = U
rng = _rng_main
# (4) bounding within-neighbourhood selection: covered buildings carry alpha times their neighbourhood rate
c_all = coverage(sets["all"])
bnd = {}
for a in (1.5, 2.0, 3.0):
    cap_a = (c_all * Nv * np.minimum(a * rv, 1)).sum()
    bnd[str(a)] = dict(share=float(cap_a / Hv.sum()), rr_city=float(cap_a / (c_all * Nv).sum() / (Hv.sum() / Nv.sum())))
m_all = T.set_index("set").loc["all"]
bnd["alpha_to_random"] = float(1 / m_all.rr_city)
bnd["alpha_to_contiguous"] = float(m_all.ideal_contig / m_all.share_captured)


def cap_constrained(a):
    """damage assigned to covered buildings at alpha times the neighbourhood rate, limited by the number of covered
    buildings and by the neighbourhood's own scenario total H_m"""
    return np.minimum.reduce([c_all * Nv * a * rv, c_all * Nv, Hv]).sum()


for a in (1.5, 2.0, 3.0):
    bnd[f"{a}_constrained_share"] = float(cap_constrained(a) / Hv.sum())


def solve(target):
    lo, hi = 1.0, 1000.0
    if cap_constrained(hi) < target:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cap_constrained(mid) < target else (lo, mid)
    return float(hi)


bnd["constrained_alpha_to_random"] = solve(m_all.share_random * Hv.sum())
bnd["constrained_alpha_to_contiguous"] = solve(m_all.ideal_contig * Hv.sum())
bnd["constrained_max_share"] = float(np.minimum(c_all * Nv, Hv).sum() / Hv.sum())
RC["within_neighbourhood_bound"] = bnd
# (5) subsets: large declarations, slope districts excluded, active inventory, first-time 2017+ declarations
nb_dec = {q: float((coverage([q]) * Nv).sum()) for q in sets["all"]}
DIST = D.set_index("karar").ilce
subsets = {"large_100plus": [q for q in sets["all"] if nb_dec[q] >= 100],
           "excl_bosphorus_slope": [q for q in sets["all"] if DIST[q] not in ("Sarıyer", "Beykoz", "Beşiktaş", "Üsküdar")],
           "active_2026": [q for q in sets["all"] if q != "2013/4577"]}
sub = {}
for k, ks in subsets.items():
    c = coverage(ks)
    m = metrics(c)
    bs = boot(c, 1000)
    sub[k] = dict(n=len(ks), budget=float(m["budget_bld"]), share=float(m["share_captured"]), rr_city=float(m["rr_city"]),
                  rr_district=float(m["rr_district"]), TE=float(m["TE_unc"]),
                  TE_ci=[float(x) for x in np.nanpercentile(bs.TE_unc, [2.5, 97.5])],
                  rr_city_ci=[float(x) for x in np.nanpercentile(bs.rr_city, [2.5, 97.5])],
                  rr_district_ci=[float(x) for x in np.nanpercentile(bs.rr_district, [2.5, 97.5])])
c17 = coverage(sets["cohort2017plus"], exclude=D[~D.cohort17].karar.tolist())
m17 = metrics(c17)
sub["first_time_2017plus"] = dict(budget=float(m17["budget_bld"]), rr_city=float(m17["rr_city"]),
                                  rr_district=float(m17["rr_district"]))
RC["subsets"] = sub
# overlap of the two Sariyer designations (2012 and 2016) and their unique contributions to the union
g1, g2 = (F[F.karar == q].geometry.union_all() for q in ("2012/4125", "2016/9526"))
RC["sariyer_pair"] = dict(area_2012_ha=g1.area / 1e4, area_2016_ha=g2.area / 1e4, overlap_ha=g1.intersection(g2).area / 1e4,
                          bld_2016_scaled=float((coverage(["2016/9526"]) * Nv).sum()),
                          unique_2016_in_ek1_union=float((coverage(sets["basis_ek1_only"]) * Nv).sum()
                                                         - (coverage([q for q in sets["basis_ek1_only"] if q != "2016/9526"]) * Nv).sum()),
                          revoked_scaled=float((coverage(["2013/4577"]) * Nv).sum()),
                          revoked_unique=float((coverage(sets["all"]) * Nv).sum()
                                               - (coverage([q for q in sets["all"] if q != "2013/4577"]) * Nv).sum()))
# (6) location check: share of each decision's polygon area inside the neighbourhoods named in its title, inside
# those neighbourhoods widened by 250 m (renamed or redrawn boundaries), and inside their district
DM = pd.read_csv(R / "out/istanbul_decl_mahalle.csv")
Xg = X[X.has_poly].set_index("uavt")
pos = []
for k, f in F.dissolve("karar").iterrows():
    named = [u for u in DM[DM.karar == k].uavt.dropna().astype(int) if u in Xg.index]
    a = f.geometry.area
    if not named or a == 0:
        pos.append(dict(karar=k, share_in_named=np.nan, share_in_named250=np.nan, share_in_district=np.nan))
        continue
    ng = Xg.loc[named].geometry.union_all()
    dg = Xg[Xg.ilce_adi.isin(Xg.loc[named].ilce_adi)].geometry.union_all()
    pos.append(dict(karar=k, share_in_named=float(f.geometry.intersection(ng).area / a),
                    share_in_named250=float(f.geometry.intersection(ng.buffer(250)).area / a),
                    share_in_district=float(f.geometry.intersection(dg).area / a)))
pos = pd.DataFrame(pos)
pos.to_csv(O / "polygon_location_check.csv", index=False)
RC["location"] = dict(n=int(len(pos)), n_named=int(pos.share_in_named.notna().sum()),
                      district_ge95=int((pos.share_in_district >= .95).sum()),
                      named_ge80=int((pos.share_in_named >= .8).sum()), named250_ge80=int((pos.share_in_named250 >= .8).sum()),
                      median_named=float(pos.share_in_named.median()),
                      low=pos[(pos.share_in_named250 < .8) | (pos.share_in_district < .95)].round(2).to_dict("records"))
# (7) polygons without mapped buildings
zb = {}
for q in [q for q in F.karar.unique() if q not in set(inpoly.karar)]:
    g = F[F.karar == q].geometry.union_all()
    zb[q] = dict(area_ha=float(g.area / 1e4), centroids_within_50m=int(bm.within(g.buffer(50)).sum()),
                 nearest_m=float(bm.distance(g).min()))
RC["zero_building_polygons"] = zb
# (8) area agreement by quality class
RC["area_ratio"] = {q: float(Q.loc[q, "area_ha"] / Q.loc[q, "printed_ha"]) for q in ("2015/7563", "2017/11001") if q in Q.index}
# (9) selection model variants
nm = st.ISTASYON.astype(str)
pa = st.PROJE_ADI.astype(str)
ln = pa.str.split().str[0]


def has(*keys):
    return nm.apply(lambda t: any(k in t for k in keys))


subn = pa.str.startswith("Halkal")  # Halkali-Gebze suburban line (Marmaray B1)
old_lines = ln.isin(["F1", "F2", "TF1", "TF2", "T1", "T3", "T4", "M1A", "M2"]) | subn | pa.str.startswith("Sirkeci")
st2012 = st[(old_lines & ~(ln.isin(["M1A", "M2"]) & has("Yenikap", "Hali", "Vezneciler")) & ~(subn & has("sk", "Ayr")))
            | ((ln == "M1B") & has("Esenler"))]
m3_2013 = (ln == "M3") & has("Metrokent", "kitelli", "Kirazl", "Mahmutbey", "Turgut", "sto", "Siteler", "Konutlar",
                              "Yeni Mahalle") & ~has("Toplu")
m4_2016 = (ln == "M4") & ~has("Pendik", "Yakac", "Tav", "Fevzi", "Kurtk", "Yayalar", "Sabiha")
marm = subn & has("sk", "Ayr", "Yenikap", "Sirkeci", "Kazl")
st2016 = st[ln.isin(["F1", "F2", "TF1", "TF2", "T1", "T3", "T4", "M1A", "M1B", "M2", "M6"]) | m3_2013 | m4_2016 | marm]
for lab, s_ in (("2012", st2012), ("2016", st2016)):
    Z[f"ln_d_rail{lab}"] = np.log1p(ctr[X.has_poly].apply(lambda p: s_.distance(p).min()) / 1000)
    Z[f"z_ln_d_rail{lab}"] = (Z[f"ln_d_rail{lab}"] - Z[f"ln_d_rail{lab}"].mean()) / Z[f"ln_d_rail{lab}"].std()
Z["ln_dens"] = np.log(Z.N / (Z.geometry.area / 1e4))
Z["z_ln_dens"] = (Z.ln_dens - Z.ln_dens.mean()) / Z.ln_dens.std()
Z["declared5"] = (Z.c_all >= 0.05).astype(int)
fe = Z[Z.groupby("ilce_adi").declared.transform("max") == 1]


def grp(d_):
    return {"groups": d_.ilce_adi.astype("category").cat.codes}


import statsmodels.api as sm

var = {}
specs = (("rail network 2012", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail2012 + z_ln_N", Z, "logit"),
         ("rail network 2016", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail2016 + z_ln_N", Z, "logit"),
         ("with building density", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N + z_ln_dens", Z, "logit"),
         ("coverage at least 5%", "declared5 ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N", Z, "logit"),
         ("FE with centre distance", "declared ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N + C(ilce_adi)", fe, "logit"),
         ("FE linear probability", "declared ~ z_r + z_pre80 + z_ln_d_rail + z_ln_N + C(ilce_adi)", fe, "ols"),
         ("fractional logit (coverage share)", "c_all ~ z_r + z_pre80 + z_ln_d_cbd + z_ln_d_rail + z_ln_N", Z, "frac"))
for lab, f, dat, kind in specs:
    try:
        if kind == "logit":
            mdl = smf.logit(f, data=dat).fit(disp=0, maxiter=300, cov_type="cluster", cov_kwds=grp(dat))
        elif kind == "ols":
            mdl = smf.ols(f, data=dat).fit(cov_type="cluster", cov_kwds=grp(dat))
        else:
            mdl = smf.glm(f, data=dat, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=grp(dat))
        ci_ = mdl.conf_int()
        tr = (lambda x: float(x)) if kind == "ols" else (lambda x: float(np.exp(x)))
        var[lab] = {t: dict(est=tr(mdl.params[t]), lo=tr(ci_.loc[t, 0]), hi=tr(ci_.loc[t, 1]), p=float(mdl.pvalues[t]))
                    for t in mdl.params.index if not t.startswith("C(") and t != "Intercept"}
        var[lab]["n"] = int(mdl.nobs)
    except Exception as e:
        var[lab] = dict(error=str(e))
RC["selection_variants"] = var
RC["n_stations"] = dict(y2026=int(len(st)), y2012=int(len(st2012)), y2016=int(len(st2016)))
RC["corr"] = Z[["r", "pre80", "ln_d_cbd", "ln_d_rail", "ln_N", "ln_dens"]].corr().round(2).to_dict()
mres = Moran(fits["with controls"].resid_pearson.to_numpy(), w, permutations=999)
RC["moran_residual_logit"] = dict(I=float(mres.I), p=float(mres.p_sim))
RC["positives"] = dict(declared=int(Z.declared.sum()), declared5=int(Z.declared5.sum()))
# (10) concentration curve of expected heavy damage over buildings ranked by neighbourhood rate
o = np.argsort(-rv, kind="stable")
pd.DataFrame(dict(bld=np.cumsum(Nv[o]) / Nv.sum(), dmg=np.cumsum(Hv[o]) / Hv.sum())).to_csv(
    O / "concentration_curve.csv", index=False)
(O / "additional_checks.json").write_text(json.dumps(RC, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
print(json.dumps(RC, indent=1, default=str, ensure_ascii=False), flush=True)

summary = dict(covered_stock_profile=profile, district_auc_p=district_auc_p, district_auc_ci=district_auc_ci,
    overlap_buildings_pre_post=overlap_bld, post6704_new_areas_only=post_new,
    n_nbhd=int(len(X)), n_nbhd_poly=int(X.has_poly.sum()), n_buildings_osm=int(len(bm)),
    completeness_median=float(X.completeness[X.has_poly].median()),
    completeness_iqr=[float(X.completeness[X.has_poly].quantile(.25)), float(X.completeness[X.has_poly].quantile(.75))],
    n_decisions=int(len(D)), n_decisions_with_coverage=int(DEC.shape[0]),
    period_diff_bootstrap=period_diff, decision_level_tests=tests,
    moran_declared=dict(I=float(mi_decl.I), p=float(mi_decl.p_sim)), moran_risk=dict(I=float(mi_r.I), p=float(mi_r.p_sim)),
    district_auc=district_auc, n_districts=int(len(DI)), n_districts_declared=int(DI.declared.sum()),
    decision_pct_median=float(DEC.pct.median()), decision_pct_share_top20=float((DEC.pct >= 80).mean()),
    decision_pct_share_below50=float((DEC.pct < 50).mean()))
(O / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
print(json.dumps(summary, indent=1, default=str))
