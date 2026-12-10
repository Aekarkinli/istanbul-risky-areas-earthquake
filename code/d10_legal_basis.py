"""Legal basis cited by each Istanbul risky-area decision.

Text sources: the decision page itself (Official Gazette .htm for 2012-2016 decisions; first page of the .pdf for later
ones, read from the OCR cache of the annex step) .
Classes:
  art2   - cites Article 2 of Law 6306 only (risk from ground conditions or structures)
  ek1    - cites Additional Article 1 (inserted by Law 6704, 2016): non-hazard grounds such as unlicensed building stock
  both / unknown
Also flags phrases: 'zemin yapısı' (ground), 'imar mevzuatına aykırı' or 'ruhsat' (unlicensed stock).
Output: out/legal_basis.csv"""
import json, re, html
from pathlib import Path
import pandas as pd
import requests

R = Path(__file__).resolve().parents[1]
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
D = D[D.kind.isin(["declared", "revoked", "excluded"])]
H = {"User-Agent": "Mozilla/5.0 (academic research)"}


def text_for(r):
    folder = R / "data/raw/annex" / re.sub(r"[^\w]", "_", str(r.karar))
    parts = []
    if str(r.url).lower().endswith(".htm"):
        cache = folder / "decision.txt"
        if not cache.exists():
            b = requests.get(r.url, headers=H, timeout=90).content
            t = b.decode("cp1254", errors="replace")
            t = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))
            cache.write_text(t, encoding="utf-8")
        parts.append(cache.read_text(encoding="utf-8"))
    for f in sorted(folder.glob("*_p1.ocr.json")) + sorted(folder.glob("*_p1_300.ocr.json")):
        parts.append(" ".join(t[1] for t in json.loads(f.read_text(encoding="utf-8"))))
    return " ".join(parts)


def norm(t):
    t = t.replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", t)


rows = []
for _, r in D.iterrows():
    t = norm(text_for(r))
    # OCR variants: 'inci' read as 'inei'; 'maddelerine' after '2 nci ve ek 1 inci'
    ek1 = bool(re.search(r"ek ?[-–]? ?1 ?(inci|inei|nci|\.)? ?madde|ek birinci madde", t))
    art2 = bool(re.search(r"\b2 ?(nci|\.|’nci|'nci)? ?(ve ek ?[-–]? ?1 ?(inci|inei|nci|\.)? ?)?madde", t))
    basis = "both" if ek1 and art2 else "ek1" if ek1 else "art2" if art2 else "unknown"
    rows.append(dict(karar=r.karar, rg_date=r.rg_date, kind=r.kind, basis=basis,
                     ground=bool(re.search(r"zemin yap", t)),
                     unlicensed=bool(re.search(r"imar mevzuatına aykırı|ruhsat", t)),
                     snippet=(re.search(r".{0,120}(ek ?[-–]? ?1|2 ?nci madde).{0,80}", t) or [""])[0][:220]))
O = pd.DataFrame(rows)
O.to_csv(R / "out/legal_basis.csv", index=False, encoding="utf-8")
O["post"] = pd.to_datetime(O.rg_date) >= "2016-04-26"
print(pd.crosstab(O.basis, O.post))
