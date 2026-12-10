"""Exploratory within-neighbourhood comparison of building form inside and outside designated areas.

Inputs: Overture building tiles (data/raw/bld_tiles, release 2026-10-21.0), neighbourhood polygons
(out/mahalle_polygons.gpkg), final designation polygons (out/riskli_alan_final.gpkg), decision list.
Unit: building footprint (Overture id, duplicates across tiles dropped). Inside/outside: footprint centroid within the
union of designated polygons, the rule of the main analysis. Universe: neighbourhoods with at least one centroid inside.
Measures (EPSG:5254, metres): log footprint area; number of other footprint centroids within 50 m (density, the
building itself excluded, computed on all buildings so that neighbourhood edges are not cut); num_floors and height
where reported and > 0. Estimand: difference inside minus outside within the same neighbourhood, from OLS with
neighbourhood fixed effects and standard errors clustered by neighbourhood. Descriptive only: Overture form does not
measure construction year or structural vulnerability, and 2026 footprints postdate the designations.
Output: out/results/morphology_within.csv, out/results/morphology_within.json"""
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
O = R / "out/results"
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
D = D[D.kind == "declared"]
F = gpd.read_file(R / "out/riskli_alan_final.gpkg")
F = F[F.karar.isin(D.karar)].to_crs(5254)
U = F.geometry.make_valid().union_all()
M = gpd.read_file(R / "out/mahalle_polygons.gpkg")[["uavt", "geometry"]].to_crs(5254)

tiles = sorted((R / "data/raw/bld_tiles").glob("*.parquet"))
cols = ["id", "height", "num_floors", "geometry"]
b = pd.concat([gpd.read_parquet(t, columns=cols) for t in tiles]).drop_duplicates("id")
b = gpd.GeoDataFrame(b, geometry=gpd.GeoSeries(b.geometry.values).set_crs(4326, allow_override=True).to_crs(5254).values,
                     crs=5254)
b["fp_area"] = b.geometry.area
b["geometry"] = b.geometry.centroid
xy = np.c_[b.geometry.x.values, b.geometry.y.values]
tree = cKDTree(xy)
b["dens50"] = np.array([len(v) - 1 for v in tree.query_ball_point(xy, r=50.0)])
b = gpd.sjoin(b, M, predicate="within", how="inner").drop(columns="index_right").drop_duplicates("id")
b["inside"] = b.geometry.within(U).astype(int)
pos = b.groupby("uavt").inside.max()
B = b[b.uavt.isin(pos[pos == 1].index)].copy()
B["ln_area"] = np.log(B.fp_area.clip(lower=1))
B["floors"] = B.num_floors.where(B.num_floors > 0)
B["hgt"] = B.height.where(B.height > 0)

miss = dict(n_buildings=int(len(B)), n_nbhd=int(B.uavt.nunique()), n_inside=int(B.inside.sum()),
            floors_reported=dict(all=float(B.floors.notna().mean()), inside=float(B[B.inside == 1].floors.notna().mean()),
                                 outside=float(B[B.inside == 0].floors.notna().mean())),
            height_reported=dict(all=float(B.hgt.notna().mean()), inside=float(B[B.inside == 1].hgt.notna().mean()),
                                 outside=float(B[B.inside == 0].hgt.notna().mean())))
rows = []
for y, lab in (("ln_area", "log footprint area"), ("dens50", "footprints within 50 m"), ("floors", "floors (reported)"),
               ("hgt", "height in m (reported)")):
    d = B[["uavt", "inside", y]].dropna()
    g = d.groupby("uavt").inside.agg(["min", "max"])
    d = d[d.uavt.isin(g[(g["min"] == 0) & (g["max"] == 1)].index)]  # neighbourhoods with buildings on both sides
    if d.inside.sum() < 30:
        rows.append(dict(measure=lab, n_bld=int(len(d)), n_nbhd=int(d.uavt.nunique()), note="too few inside"))
        continue
    f = smf.ols(f"{y} ~ inside + C(uavt)", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.uavt)[0]})
    ci = f.conf_int().loc["inside"]
    rows.append(dict(measure=lab, n_bld=int(len(d)), n_inside=int(d.inside.sum()), n_nbhd=int(d.uavt.nunique()),
                     mean_inside=float(d[d.inside == 1][y].mean()), mean_outside=float(d[d.inside == 0][y].mean()),
                     diff=float(f.params["inside"]), lo=float(ci[0]), hi=float(ci[1]), p=float(f.pvalues["inside"])))
T = pd.DataFrame(rows)
T.to_csv(O / "morphology_within.csv", index=False)
(O / "morphology_within.json").write_text(json.dumps(dict(missingness=miss, models=rows), indent=1), encoding="utf-8")
print(json.dumps(miss, indent=1))
print(T.to_string())

