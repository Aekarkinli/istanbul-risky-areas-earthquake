"""Fetch BibTeX for every cited DOI from doi.org (content negotiation) and check the title against Crossref.
Output: manuscript/refs.bib, manuscript/refs_check.csv"""
import csv, re, time, sys
from pathlib import Path
import requests
R = Path(__file__).resolve().parents[1]
DOIS = {
 "Tunc2022": "10.3390/land11122150", "Bektas2020": "10.14744/planlama.2020.95914", "Agin2022": "10.35674/kent.1023195",
 "Arslanli2026lup": "10.1016/j.landusepol.2026.108356", "Arslanli2026us": "10.3390/urbansci10070358",
 "Ababio2026": "10.1016/j.ijdrr.2026.106177", "Hananel2024": "10.1016/j.habitatint.2024.103193",
 "Mach2019": "10.1126/sciadv.aax8995", "Elliott2020": "10.1177/2378023120905439",
 "KuyucuUnsal2010": "10.1177/0042098009353629", "Kuyucu2014": "10.1111/1468-2427.12026",
 "Elicin2014": "10.1016/j.habitatint.2013.07.006", "Lovering2011": "10.1080/13563475.2011.552477",
 "Balaban2012": "10.1016/j.habitatint.2011.05.003", "Angell2014": "10.1080/13604813.2014.962881",
 "KurtOzman2025": "10.1177/00420980251345701", "Gotham2012": "10.1017/s153759271200165x",
 "Pelling2010": "10.1177/0309132509105004", "ErdikDurukal2007": "10.1007/s11069-007-9110-9",
 "Erdik2003": "10.1007/bf02857534", "Coady2004": "10.1093/wbro/lkh016", "Kakwani1977": "10.2307/2231833",
 "Wagstaff1991": "10.1016/0277-9536(91)90212-u", "Hanley1982": "10.1148/radiology.143.1.7063747",
 "Fawcett2006": "10.1016/j.patrec.2005.10.010", "McBride2016": "10.1093/wber/lhw056",
 "Aiken2022": "10.1038/s41586-022-04484-9", "Garrett2003": "10.1093/ei/cbg023", "Robinson1950": "10.2307/2087176",
 "Marschall2016": "10.1016/j.electstud.2016.02.010", "Karaman2013": "10.1177/0042098013482505",
 "Turkun2011": "10.1080/13563475.2011.552473", "Sucuoglu2007": "10.1193/1.2720931",
 "Zolfaghari2015": "10.1111/risa.12321", "McClish1989": "10.1177/0272989X8900900307",
 "Moran1950": "10.1093/biomet/37.1-2.17", "Field2007": "10.1111/j.1467-9868.2007.00593.x",
 "Highfield2014": "10.1177/0739456x14531828",
}
H = {"User-Agent": "academic-bibliography-check/1.0"}
out, chk = [], []
for key, doi in DOIS.items():
    b = None
    for k in range(3):
        try:
            r = requests.get(f"https://doi.org/{doi}", headers={**H, "Accept": "application/x-bibtex"}, timeout=60)
            if r.status_code == 200 and r.text.strip().startswith("@"):
                b = r.content.decode("utf-8", errors="replace").strip(); break
        except Exception:
            pass
        time.sleep(3)
    try:
        m = requests.get(f"https://api.crossref.org/works/{doi}", headers=H, timeout=60).json()["message"]
        title = (m.get("title") or [""])[0]
        cont = (m.get("container-title") or [""])[0]
        year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
    except Exception:
        title, cont, year = "", "", None
    if b:
        b = re.sub(r"^@(\w+)\{[^,]*,", lambda m_: f"@{m_.group(1)}{{{key},", b, count=1)
        out.append(b)
    chk.append(dict(key=key, doi=doi, bibtex_ok=bool(b), crossref_title=title, journal=cont, year=year))
    print(key, bool(b), year, title[:70], flush=True)
(R / "manuscript/refs.bib").write_text("\n\n".join(out) + "\n", encoding="utf-8")
with open(R / "manuscript/refs_check.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=chk[0].keys()); w.writeheader(); w.writerows(chk)
