"""One row per (declaration x neighbourhood), matched to IBB 2017 neighbourhood tables by district + normalised name.
Inputs: istanbul_decisions_raw.csv (parse_ist.py), ../ibb/ibb.csv, ../ibb2/senaryo.csv.
Outputs: istanbul_decl_mahalle.csv, match_report.txt"""
import difflib, re
from pathlib import Path
import pandas as pd

H = Path(__file__).parent
D = pd.read_csv(H / "istanbul_decisions_raw.csv")

# titles whose split letters the cleaner could not repair (read from the Resmi Gazete titles)
FIX = {"2013/4442": ("Esenler", "Oruçreis"),
       "2013/4655": ("Bayrampaşa", "Vatan"),
       "2013/4689": ("Bağcılar", "Göztepe, Kemalpaşa, Demirkapı ve Evren"),
       "2012/4099": ("Gaziosmanpaşa", ""),   # district only in title; neighbourhoods only in scanned annex
       "2013/4749": ("Kadıköy", "")}          # same
for k, (i, m) in FIX.items():
    D.loc[D.karar == k, ["ilce", "mah_raw", "kind"]] = [i, m, "declared"]
# neighbourhoods that lie in another district in the 2017 tables (boundary changes); district taken from IBB 2017
MOVE = {("BESIKTAS", "RUMELIHISARI"): "SARIYER", ("ATASEHIR", "YUKARIDUDULLU"): "UMRANIYE"}

TR = str.maketrans("ÇĞİIÖŞÜçğıiöşüÂâÎî", "CGIIOSUcgiiosuAaIi")


def norm(s):
    s = re.sub(r"\(.*?\)", " ", str(s))
    s = s.translate(TR).upper()
    s = re.sub(r"\bMAHALLE(SI|LERI)?\b", " ", s)
    return re.sub(r"[^A-Z0-9]", "", s)


ALIAS = {("ESENLER", "ATISALANHAVAALANI"): "HAVAALANI", ("ESENLER", "ATISALANTUNA"): "TUNA",
         ("USKUDAR", "CENGELFERAH"): "FERAH", ("USKUDAR", "CENGELKUPLUCE"): "KUPLUCE",
         ("KUCUKCEKMECE", "IKITELLI"): "ATATURK", ("BUYUKCEKMECE", "MIMARSINAN"): "MIMARSINANMERKEZ"}
ILCE = {"EYUP": "EYUPSULTAN", "UMRANIYEILCE": "UMRANIYE"}

B = pd.read_csv(H.parent / "ibb/ibb.csv", sep=";", encoding="cp1254")
B["i"] = B.ilce_adi.map(norm).replace(ILCE)
B["m"] = B.mahalle_adi.map(norm)

rows, rep = [], []
for _, r in D[D.kind.isin(["declared", "revoked", "excluded"])].iterrows():
    il = ILCE.get(norm(r.ilce), norm(r.ilce))
    names = [x for x in re.split(r",| ve ", str(r.mah_raw) if pd.notna(r.mah_raw) else "") if x.strip()]
    if not names:
        rows.append(dict(r, mahalle="", uavt=None, match="district_only"))
        continue
    for n in names:
        key = ALIAS.get((il, norm(n)), norm(n))
        cand = B[B.i == MOVE.get((il, key), il)]
        hit = cand[cand.m == key]
        how = "exact"
        if hit.empty:
            close = difflib.get_close_matches(key, cand.m.tolist(), n=1, cutoff=0.8)
            hit = cand[cand.m.isin(close)]
            how = "fuzzy" if len(hit) else "none"
        u = int(hit.mahalle_uavt.iloc[0]) if len(hit) else None
        rows.append(dict(r, mahalle=n.strip(), uavt=u, match=how,
                         ibb_name=hit.mahalle_adi.iloc[0] if len(hit) else ""))
        if how != "exact":
            rep.append(f"{r.karar} {r.ilce} / {n.strip()} -> {how} {hit.mahalle_adi.tolist()} (candidates in district: {len(cand)})")
O = pd.DataFrame(rows)
O.to_csv(H / "istanbul_decl_mahalle.csv", index=False, encoding="utf-8")
with open(H / "match_report.txt", "w", encoding="utf-8") as f:
    f.write(O.match.value_counts().to_string() + "\n\n" + "\n".join(rep) + "\n")
    f.write(f"\ndeclarations: {D.kind.eq('declared').sum()}, unique matched neighbourhoods (declared): "
            f"{O[(O.kind == 'declared') & O.uavt.notna()].uavt.nunique()}\n")
