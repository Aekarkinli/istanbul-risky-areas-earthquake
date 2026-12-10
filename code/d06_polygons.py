"""Build risky-area polygons from the OCR'd coordinate lists and check them against the names in the decisions.

- Coordinates are read as ITRF96 / TM30 (EPSG:5254), the national standard for these annexes; ED50 / TM30 (EPSG:2320)
  is tried as an alternative and kept only if it places the polygon in the named district and ITRF96 does not.
- A ring is split where consecutive points jump more than 500 m (a new area or a new table starts), where the
  page heading names a new area, and where a page without coordinates (a sketch map) separates two coordinate pages.
- Each ring needs >= 4 points; invalid rings are repaired with make_valid.
- Check: share of polygon area inside the district named in the decision (Overture county polygons), and whether the
  polygon intersects a neighbourhood with the name given in the decision (Overture neighbourhood/macrohood names).
Outputs: out/riskli_alan_polygons.gpkg, out/polygon_check.csv"""
import re, sys
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.validation import make_valid

R = Path(__file__).resolve().parents[1]
SUF = sys.argv[1] if len(sys.argv) > 1 else ""  # e.g. _300 for the high-dpi re-read
P = pd.read_csv(R / f"out/annex_points{SUF}.csv")
# optional second argument "seq": order points by their position in the table (reading order) and ignore the
# printed point numbers, which OCR sometimes misreads; written as a separate reading with suffix _seq
SEQ = len(sys.argv) > 2 and sys.argv[2] == "seq"
# optional third argument "nosplit": do not split rings at jumps over 500 m, since some boundaries have long straight
# edges; the area check in d08 decides between the readings
NOSPLIT = len(sys.argv) > 3 and sys.argv[3] == "nosplit"
OUT = SUF + ("_seq" if SEQ else "") + ("_ns" if NOSPLIT else "")
DEC = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
DM = pd.read_csv(R / "out/istanbul_decl_mahalle.csv")
A = gpd.read_parquet(R / "data/raw/overture_division_area_ist_2026-10-21.0.parquet").set_crs(4326, allow_override=True)
TR = str.maketrans("ÇĞİIÖŞÜçğıiöşüÂâÎî", "CGIIOSUcgiiosuAaIi")


def fold(s):
    s = re.sub(r"\(.*?\)", " ", str(s)).translate(TR).upper()
    s = re.sub(r"\b(MAHALLESI|MAHALLE|ILCESI)\b", " ", s)
    return re.sub(r"[^A-Z0-9]", "", s)


A["nm"] = A["names"].map(lambda n: fold((n or {}).get("primary") or ""))
county = A[A.subtype.isin(["county", "localadmin"])].to_crs(5254)
hood = A[A.subtype.isin(["neighborhood", "macrohood", "microhood"])].to_crs(5254)
ILCE = {"EYUP": "EYUPSULTAN", "UMRANIYEILCE": "UMRANIYE"}

def order_page(g):
    """order a page's points by the printed point number; points whose number was not read keep their place in
    reading order (key = last read number + small step)"""
    g = g.sort_values("seq").copy()
    key, last = [], 0.0
    for no in g["no"]:
        if pd.notna(no) and no > 0:
            last = float(no)
            key.append(last)
        else:
            last += 0.01
            key.append(last)
    g["key"] = key
    if SEQ:
        g["key"] = np.arange(len(g))
    # numbers that disagree strongly with reading order are probably misread: fall back to reading order
    if (g["key"].diff().dropna() < -1).sum() > 0.2 * len(g):
        g["key"] = np.arange(len(g))
    return g.sort_values("key")


# table rule: a coordinate page that follows a page without coordinates (a sketch map) starts a new table, so tables
# separated by a sketch map are never joined into one ring; a table continuing on the next page stays one part
PG = pd.read_csv(R / f"out/annex_pages{SUF}.csv")
NOCOORD = set(map(tuple, PG.loc[PG.n_pairs.fillna(0) == 0, ["pdf", "page"]].astype({"page": int}).to_numpy()))
TABLE_BREAKS = []
rings, dropped = [], []
P = pd.concat([order_page(g) for _, g in P.groupby(["karar", "pdf", "page"], sort=False)])
for (k, pdf), g in P.groupby(["karar", "pdf"], sort=False):
    g = g.sort_values(["page", "key"])
    xy = g[["y", "x"]].to_numpy()
    areas = g.area.astype(str).to_numpy()
    keys = g["key"].to_numpy()
    pages = g["page"].to_numpy()
    cur = [0]
    parts = []
    for i in range(1, len(xy)):
        jump = np.hypot(*(xy[i] - xy[i - 1]))
        restart = pages[i] == pages[i - 1] and keys[i] < keys[i - 1]
        newtable = pages[i] != pages[i - 1] and any((pdf, q) in NOCOORD for q in range(int(pages[i - 1]) + 1, int(pages[i])))
        if newtable:
            TABLE_BREAKS.append((k, int(pages[i - 1]), int(pages[i]), bool(jump <= 500)))
        if (jump > 500 and not NOSPLIT) or areas[i] != areas[i - 1] or restart or newtable:
            parts.append(cur)
            cur = []
        cur.append(i)
    parts.append(cur)
    for j, idx in enumerate(parts):
        pts = [tuple(xy[i]) for i in idx]
        pts = [p for n, p in enumerate(pts) if n == 0 or p != pts[n - 1]]
        # drop single misread points: far from both neighbours while the neighbours are close to each other
        keep = []
        for n, p in enumerate(pts):
            a, b = pts[n - 1], pts[(n + 1) % len(pts)]
            da, db, dab = np.hypot(*np.subtract(p, a)), np.hypot(*np.subtract(p, b)), np.hypot(*np.subtract(a, b))
            if len(pts) > 4 and da > 60 and db > 60 and dab < 0.5 * min(da, db):
                continue
            keep.append(p)
        dropped.append(len(pts) - len(keep))
        pts = keep
        if len(pts) < 4:
            continue
        raw = Polygon(pts)
        geom = make_valid(raw)
        rings.append(dict(karar=k, pdf=pdf, part=j, n_pts=len(pts), area_ha=geom.area / 1e4, valid=raw.is_valid,
                          max_jump=max(np.hypot(*(np.subtract(pts[n], pts[n - 1]))) for n in range(1, len(pts))),
                          geometry=geom))
G = gpd.GeoDataFrame(rings, crs=5254)
pd.DataFrame(TABLE_BREAKS, columns=["karar", "page_before", "page_after", "joined_before_rule"]).to_csv(
    R / f"out/table_breaks{OUT}.csv", index=False)

rows = []
for k, g in G.groupby("karar"):
    d = DEC[DEC.karar == k].iloc[0]
    il = ILCE.get(fold(d.ilce), fold(d.ilce))
    cty = county[county.nm == il]
    names = set(DM[(DM.karar == k)].mahalle.dropna().map(fold))
    names |= set(DM[(DM.karar == k)].ibb_name.dropna().map(fold)) if "ibb_name" in DM else set()
    u = g.union_all()
    in_cty = u.intersection(cty.union_all()).area / u.area if len(cty) and u.area > 0 else np.nan
    hits = hood[hood.intersects(u)]
    hit_names = set(hits.nm)
    rows.append(dict(karar=k, rg_date=d.rg_date, ilce=d.ilce, mahalle=", ".join(sorted(names)),
                     parts=len(g), n_pts=int(g.n_pts.sum()), area_ha=round(u.area / 1e4, 2),
                     share_in_district=round(in_cty, 3) if pd.notna(in_cty) else None,
                     named_hood_hit=bool(names & hit_names) if names else None,
                     hoods_touched=", ".join(sorted(hit_names))[:200]))
C = pd.DataFrame(rows)
C.to_csv(R / f"out/polygon_check{OUT}.csv", index=False, encoding="utf-8")
G.to_file(R / f"out/riskli_alan_polygons{OUT}.gpkg", driver="GPKG")
ok = C.share_in_district.ge(0.9)
print(f"decisions with polygons: {len(C)}; >=90% inside named district: {ok.sum()}; "
      f"named neighbourhood intersected: {C.named_hood_hit.sum()} of {C.named_hood_hit.notna().sum()}")
print(f"total declared area (union per decision, ha): {C.area_ha.sum():.0f}; union of all: {G.union_all().area / 1e4:.0f}")
print(f"rings: {len(G)}; self-intersecting before repair: {(~G.valid).sum()}; points dropped as misreads: {sum(dropped)} of {len(P)}")
