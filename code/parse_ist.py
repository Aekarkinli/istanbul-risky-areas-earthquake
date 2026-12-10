"""Parse Istanbul risky-area decisions from the Resmi Gazete index hits into one row per decision x neighbourhood,
and match neighbourhoods to the IBB 2017 neighbourhood tables (UAVT code)."""
import csv, re, unicodedata
from pathlib import Path
import pandas as pd

H = Path(__file__).parent
S = H.parent
rows = [r for r in csv.reader(open(H / "rg_riskli.csv", encoding="utf-8")) if r[0] != "#done"]


def clean(t):
    t = re.sub(r"[  \s]+", " ", t)
    if re.search(r" [ışğçöüİ] |İ [a-zçğıöşü]", t):  # some 2013 pages split words around Turkish letters
        t = re.sub(r" ?([ışğçöüİŞĞÇÖÜ]) ?", r"", t)
        t = re.sub(r"(?<=[a-zçğıöşü,])(?=[A-ZÇĞÖŞÜİ])", " ", t)
    return re.sub(r"\s+", " ", t).strip(" –—-")


def kind(t):
    tl = t.replace("İ", "i").replace("I", "ı").lower()
    if "yürürlükten kaldırılması" in tl:
        return "revoked"
    if "kapsamından çıkarılması" in tl:
        return "excluded"
    if "kamulaştırılması" in tl or "tahsis" in tl or "tasfiye" in tl or "devredilmesi" in tl:
        return "other"
    if "riskli alan" in tl and ("ilan edilmesi" in tl or "olarak belirlenmesi" in tl or "riskli alan edilmesi" in tl):
        return "declared"
    return "other"


out = []
for d, page, t, href in rows:
    t0 = clean(t)
    if "stanbul" not in t0:
        continue
    no = re.search(r"(20\d\d/\d+)|Karar Sayısı: ?(\d+)", t0)
    karar = (no.group(1) or no.group(2)) if no else ""
    m = re.search(r"İstanbul İli, ?(.+?) İlçe(?:si|sinde)?[ ,]+(.*?)(?:Mahalle(?:si|leri|sinde)?|Sınırları|İçerisinde|$)", t0)
    ilce = m.group(1).strip() if m else ""
    mah = m.group(2).strip(" ,") if m else ""
    out.append(dict(rg_date=d, karar=karar, kind=kind(t0), ilce=ilce, mah_raw=mah, title=t0, url=href))
D = pd.DataFrame(out)
D.to_csv(H / "istanbul_decisions_raw.csv", index=False, encoding="utf-8")
print(D.kind.value_counts().to_string())
print(D[["rg_date", "karar", "kind", "ilce", "mah_raw"]].to_string())
