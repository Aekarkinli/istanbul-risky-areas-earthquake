"""Neighbourhood polygons for the 959 IBB neighbourhoods (UAVT code), from Overture division areas (2026-10-21).

Overture neighbourhood/macrohood polygons are assigned to a district by the largest overlap with the Overture county
polygons, then matched to the IBB 2017 neighbourhood list by district + folded name (exact, then close match >= 0.9).
Output: out/mahalle_polygons.gpkg (uavt, ilce, mahalle, match, geometry; EPSG:5254), out/mahalle_match_report.txt"""
import difflib, re
from pathlib import Path
import geopandas as gpd
import pandas as pd

R = Path(__file__).resolve().parents[1]
TR = str.maketrans("ÇĞİIÖŞÜçğıiöşüÂâÎî", "CGIIOSUcgiiosuAaIi")


def fold(s):
    s = re.sub(r"\(.*?\)", " ", str(s)).translate(TR).upper()
    s = re.sub(r"\b(MAHALLESI|MAHALLE|MAH)\b\.?", " ", s)
    return re.sub(r"[^A-Z0-9]", "", s)


A = gpd.read_parquet(R / "data/raw/overture_division_area_ist_2026-10-21.0.parquet").set_crs(4326, allow_override=True)
A["nm"] = A["names"].map(lambda n: (n or {}).get("primary") or "")
A = A.to_crs(5254)
cty = A[A.subtype == "county"][["nm", "geometry"]].rename(columns={"nm": "ilce_ov"})
cty["i"] = cty.ilce_ov.map(fold).replace({"EYUP": "EYUPSULTAN"})
H = A[A.subtype.isin(["neighborhood", "macrohood"])][["nm", "subtype", "geometry"]].copy()
H["geometry"] = H.geometry.make_valid()
ov = gpd.overlay(H.reset_index(names="hid"), cty, how="intersection", keep_geom_type=True)
ov["a"] = ov.area
best = ov.sort_values("a", ascending=False).drop_duplicates("hid").set_index("hid")
H["i"] = best["i"]
H["m"] = H.nm.map(fold)
H = H.dropna(subset=["i"])

B = pd.read_csv(R / "data/raw/ibb_mahalle_bina_2017.csv", sep=";", encoding="cp1254")
B["i"] = B.ilce_adi.map(fold).replace({"EYUP": "EYUPSULTAN"})
B["m"] = B.mahalle_adi.map(fold)
rows, rep = [], []
for _, b in B.iterrows():
    c = H[H.i == b.i]
    hit = c[c.m == b.m]
    how = "exact"
    if hit.empty:
        close = difflib.get_close_matches(b.m, c.m.tolist(), n=1, cutoff=0.9)
        hit = c[c.m.isin(close)]
        how = "close" if len(hit) else "none"
    if len(hit) > 1:  # prefer neighbourhood over macrohood, then the largest
        hit = hit.assign(o=(hit.subtype != "neighborhood").astype(int), a=hit.area).sort_values(["o", "a"],
                                                                                              ascending=[True, False])
    if len(hit):
        rows.append(dict(uavt=int(b.mahalle_uavt), ilce=b.ilce_adi, mahalle=b.mahalle_adi, match=how,
                         ov_name=hit.nm.iloc[0], geometry=hit.geometry.iloc[0]))
        if how == "close":
            rep.append(f"close: {b.ilce_adi}/{b.mahalle_adi} -> {hit.nm.iloc[0]}")
    else:
        rep.append(f"none: {b.ilce_adi}/{b.mahalle_adi}")
M = gpd.GeoDataFrame(rows, crs=5254)
M.to_file(R / "out/mahalle_polygons.gpkg", driver="GPKG")
dup = M.geometry.to_wkb().duplicated().sum()
txt = (f"IBB neighbourhoods: {len(B)}; matched: {len(M)} (exact {(M.match == 'exact').sum()}, close "
       f"{(M.match == 'close').sum()}); unmatched: {len(B) - len(M)}; duplicate geometries: {dup}\n" + "\n".join(rep))
(R / "out/mahalle_match_report.txt").write_text(txt, encoding="utf-8")
print(txt[:600])
