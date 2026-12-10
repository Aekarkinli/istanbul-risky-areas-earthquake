"""Risky-area polygons that do not depend on the order of OCR'd points, checked against the area printed on the
decision's sketch map (kroki).

1. Boundary points of a decision (EPSG:5254) are clustered with DBSCAN (eps 150 m, min 3 points): a cluster is one
   area; isolated points (single misread digits put them hundreds of metres away) are dropped as noise.
2. Each cluster's polygon is its concave hull (shapely.concave_hull, ratio RATIO fixed before looking at the
   printed areas; 0.1 and 0.3 reported as sensitivity).
3. Printed area: 'ALAN BÜYÜKLÜĞÜ: 62.503,08 m²' or 'Alan büyüklüğü: 1,77 Ha' read from the OCR text of the
   annex pages (all mentions summed per decision).
Outputs: out/riskli_alan_hull.gpkg, out/hull_area_check.csv"""
import json, re
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from sklearn.cluster import DBSCAN

R = Path(__file__).resolve().parents[1]
P = pd.read_csv(R / "out/annex_points.csv")
DEC = pd.read_csv(R / "out/istanbul_decisions_raw.csv").set_index("karar")
RATIO = 0.2


def printed_area(karar, pat=r"_p\d+\.ocr\.json$"):
    """default: the 200 dpi reading; pat=r'_p\\d+_300\\.ocr\\.json$' for the 300 dpi one"""
    folder = R / "data/raw/annex" / re.sub(r"[^\w]", "_", str(karar))
    tot, found = 0.0, []
    for f in sorted(x for x in folder.glob("*.ocr.json") if re.search(pat, x.name)):
        text = " ".join(t[1] for t in json.loads(f.read_text(encoding="utf-8")))
        T = text.upper().replace("İ", "I").replace("Ü", "U").replace("Ğ", "G")
        for m in re.finditer(r"B\w{2}UKL\w*\s*[:=]?\s*([\d.,]+)\s*(M2|M²|HEKTAR|MEKTAR|HA|M)", T):
            s, unit = m.group(1).strip(".,"), m.group(2)
            if "." in s and "," in s:  # the last separator is the decimal one
                dec = max(s.rfind("."), s.rfind(","))
                v = float(re.sub(r"[.,]", "", s[:dec]) + "." + s[dec + 1:])
            elif "," in s:
                v = float(s.replace(",", "."))
            elif "." in s and unit.startswith("M") and unit != "MEKTAR" and re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
                v = float(s.replace(".", ""))
            elif s.count(".") > 1:  # a decimal comma read as a dot: 22.627.78
                dec = s.rfind(".")
                v = float(s[:dec].replace(".", "") + "." + s[dec + 1:])
            else:
                v = float(s)
            ha = v if unit in ("HA", "HEKTAR", "MEKTAR") else v / 1e4
            found.append(round(ha, 3))
    return sum(found), found


def hulls(g, ratio):
    xy = g[["y", "x"]].to_numpy()
    lab = DBSCAN(eps=150, min_samples=3).fit_predict(xy)
    out = []
    for k in sorted(set(lab) - {-1}):
        pts = shapely.multipoints(xy[lab == k])
        out.append(shapely.concave_hull(pts, ratio=ratio))
    return out, int((lab == -1).sum())


if __name__ == "__main__":
    rows, geoms = [], []
    for k, g in P.groupby("karar"):
        pa, plist = printed_area(k)
        rec = dict(karar=k, rg_date=DEC.loc[k, "rg_date"] if k in DEC.index else "", n_pts=len(g),
                   printed_ha=round(pa, 3) if plist else None, printed_list=plist)
        for ratio in (0.1, RATIO, 0.3):
            hs, noise = hulls(g, ratio)
            rec[f"hull_ha_{ratio}"] = round(sum(h.area for h in hs) / 1e4, 3)
            if ratio == RATIO:
                rec["parts"], rec["noise_pts"] = len(hs), noise
                for j, h in enumerate(hs):
                    geoms.append(dict(karar=k, part=j, area_ha=h.area / 1e4, geometry=h))
        rows.append(rec)
    C = pd.DataFrame(rows)
    C["ratio_to_printed"] = (C[f"hull_ha_{RATIO}"] / C.printed_ha).round(3)
    # ordered-ring polygons from d06 for comparison
    RG = gpd.read_file(R / "out/riskli_alan_polygons.gpkg")
    C["ring_ha"] = C.karar.map(RG.groupby("karar").geometry.apply(lambda s: s.union_all().area / 1e4)).round(3)
    C.to_csv(R / "out/hull_area_check.csv", index=False, encoding="utf-8")
    gpd.GeoDataFrame(geoms, crs=5254).to_file(R / "out/riskli_alan_hull.gpkg", driver="GPKG")
    v = C.dropna(subset=["printed_ha"])
    v = v[v.printed_ha > 0]
    for ratio in (0.1, RATIO, 0.3):
        r = v[f"hull_ha_{ratio}"] / v.printed_ha
        print(f"ratio {ratio}: decisions with printed area {len(v)}; hull/printed median {r.median():.3f}, "
              f"within ±10%: {(r.sub(1).abs() <= 0.10).mean():.0%}, within ±25%: {(r.sub(1).abs() <= 0.25).mean():.0%}")
    r = v.ring_ha / v.printed_ha
    print(f"ordered rings: hull/printed median {r.median():.3f}, within ±2%: {(r.sub(1).abs() <= 0.02).mean():.0%}, "
          f"within ±10%: {(r.sub(1).abs() <= 0.10).mean():.0%}, within ±25%: {(r.sub(1).abs() <= 0.25).mean():.0%}")
    print(f"union of hulls (ha): {gpd.GeoDataFrame(geoms, crs=5254).union_all().area / 1e4:.0f}")
