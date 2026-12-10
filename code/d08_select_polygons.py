"""Choose, per decision, between the 200 dpi and the 300 dpi reading of the annex, and flag quality.

Readings: 200 and 300 dpi, each with points ordered by the printed point number or by their position in the table, and
each with or without splitting rings at jumps over 500 m (eight versions); versions without splitting are
admissible only if no edge is longer than 1.5 km.
Rule (fixed before comparing): the area printed on the sketch map is the reference where it exists.
  1. a version whose area is within ±10% of the printed area wins; if both are, the closer one;
  2. otherwise (no printed area, or neither within 10%), a version whose rings are all valid (no self-intersection)
     wins; if both or neither, the one with more points.
Printed area: read from the OCR text of both readings (first one found).
Quality flags: area_ok_2pct, area_ok_10pct, area_mismatch, no_printed_area_valid_ring, no_printed_area_invalid_ring.
Outputs: out/riskli_alan_final.gpkg (EPSG:5254), out/polygon_final_quality.csv"""
import json, re, sys
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).parent))
from d07_hull_polygons import printed_area  # noqa: E402  (runs d07 once; cheap)

# four readings per decision: 200 or 300 dpi, points ordered by printed number or by table position (_seq)
SUFS = [s for s in ("", "_300", "_seq", "_300_seq", "_ns", "_300_ns", "_seq_ns", "_300_seq_ns")
        if (R / f"out/riskli_alan_polygons{s}.gpkg").exists()]
V = {s: gpd.read_file(R / f"out/riskli_alan_polygons{s}.gpkg") for s in SUFS}
NP = {s: pd.read_csv(R / f"out/annex_points{s.replace('_seq', '').replace('_ns', '')}.csv").groupby("karar").size() for s in SUFS}
DEC = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
DEC = DEC[DEC.kind.isin(["declared", "revoked", "excluded"])]


def max_edge(g):
    m = 0.0
    for geom in g.geometry:
        for p in getattr(geom, "geoms", [geom]):
            if p.geom_type == "Polygon":
                c = np.asarray(p.exterior.coords)
                m = max(m, float(np.hypot(*np.diff(c, axis=0).T).max()))
    return m


def printed_300(karar):
    folder = R / "data/raw/annex" / re.sub(r"[^\w]", "_", str(karar))
    out = []
    for f in sorted(folder.glob("*_300.ocr.json")):
        text = " ".join(t[1] for t in json.loads(f.read_text(encoding="utf-8")))
        T = text.upper().replace("İ", "I").replace("Ü", "U").replace("Ğ", "G")
        m = re.search(r"B\w{2}UKL\w*\s*[:=]?\s*([\d.,]+)\s*(M2|M²|HEKTAR|MEKTAR|HA|M)", T)
        if m:
            out.append(m.group(0))
    return out


rows, keep = [], []
for k in DEC.karar.astype(str):
    pa, plist = printed_area(k)
    if not plist:
        pa, plist = printed_area(k, r"_p\d+_300\.ocr\.json$")
    cand = []
    for s, G in V.items():
        g = G[G.karar.astype(str) == k]
        if len(g) == 0:
            continue
        # a version assembled without splitting is admissible only if no edge exceeds 1.5 km: longer edges come from
        # misread coordinates joined into one ring, and such a sliver can match the stated area by chance
        if "_ns" in s and max_edge(g) > 1500:
            continue
        a = g.union_all().area / 1e4
        dev = abs(a / pa - 1) if plist and pa > 0 else None
        cand.append(dict(suf=s or "_200", area=a, dev=dev, valid=bool(g.valid.all()), n=int(NP[s].get(k, 0)), g=g))
    if not cand:
        rows.append(dict(karar=k, chosen=None, quality="no_points", printed_ha=pa if plist else None))
        continue
    ok = [c for c in cand if c["dev"] is not None and c["dev"] <= 0.10]
    if ok:
        best = min(ok, key=lambda c: c["dev"])
    else:
        best = sorted(cand, key=lambda c: (not c["valid"], -c["n"]))[0]
    if best["dev"] is not None:
        q = "area_ok_2pct" if best["dev"] <= 0.02 else "area_ok_10pct" if best["dev"] <= 0.10 else "area_mismatch"
    else:
        q = "no_printed_area_valid_ring" if best["valid"] else "no_printed_area_invalid_ring"
    rows.append(dict(karar=k, chosen=best["suf"], quality=q, area_ha=round(best["area"], 3),
                     printed_ha=round(pa, 3) if plist else None, n_pts=best["n"],
                     alt=";".join(f"{c['suf']}:{c['area']:.2f}ha/{'valid' if c['valid'] else 'invalid'}" for c in cand),
                     printed_300=" | ".join(printed_300(k))[:120]))
    keep.append(best["g"].assign(karar=k, source=best["suf"], quality=q))
Q = pd.DataFrame(rows)
Q.to_csv(R / "out/polygon_final_quality.csv", index=False, encoding="utf-8")
F = gpd.GeoDataFrame(pd.concat(keep, ignore_index=True), crs=5254)
F.to_file(R / "out/riskli_alan_final.gpkg", driver="GPKG")
print(Q.quality.value_counts().to_string())
print("chosen source:", Q.chosen.value_counts().to_dict())
print(f"union area of final polygons: {F.union_all().area / 1e4:.0f} ha")
