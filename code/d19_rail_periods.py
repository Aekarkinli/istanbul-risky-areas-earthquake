"""List the rail stations of the 2025 municipal dataset by the period in which their line or section was in service.
The rules are the same as in d11_analysis.py (section 9 of the additional checks); opening dates of lines and sections
were taken from published records of line openings (see Supplementary Section S3).
Output: out/results/rail_stations_by_period.csv"""
from pathlib import Path
import geopandas as gpd
import pandas as pd

R = Path(__file__).resolve().parents[1]
st = gpd.read_file(R / "data/raw/ibb_rayli_istasyon.geojson").to_crs(5254)
st = st[st.PROJE_ASAMA.astype(str).str.contains("Mevcut")].copy()
nm, pa = st.ISTASYON.astype(str), st.PROJE_ADI.astype(str)
ln = pa.str.split().str[0]


def has(*keys):
    return nm.apply(lambda t: any(k in t for k in keys))


subn = pa.str.startswith("Halkal")
old_lines = ln.isin(["F1", "F2", "TF1", "TF2", "T1", "T3", "T4", "M1A", "M2"]) | subn | pa.str.startswith("Sirkeci")
in2012 = (old_lines & ~(ln.isin(["M1A", "M2"]) & has("Yenikap", "Hali", "Vezneciler")) & ~(subn & has("sk", "Ayr"))) | \
         ((ln == "M1B") & has("Esenler"))
m3_2013 = (ln == "M3") & has("Metrokent", "kitelli", "Kirazl", "Mahmutbey", "Turgut", "sto", "Siteler", "Konutlar",
                              "Yeni Mahalle") & ~has("Toplu")
m4_2016 = (ln == "M4") & ~has("Pendik", "Yakac", "Tav", "Fevzi", "Kurtk", "Yayalar", "Sabiha")
marm = subn & has("sk", "Ayr", "Yenikap", "Sirkeci", "Kazl")
in2016 = ln.isin(["F1", "F2", "TF1", "TF2", "T1", "T3", "T4", "M1A", "M1B", "M2", "M6"]) | m3_2013 | m4_2016 | marm
xy = st.to_crs(4326).geometry
out = pd.DataFrame(dict(station=nm, line=pa, type=st.HAT_TURU, in_service_2012_05=in2012, in_service_2016_04=in2016,
                        lon=xy.x.round(6), lat=xy.y.round(6)))
out.to_csv(R / "out/results/rail_stations_by_period.csv", index=False, encoding="utf-8")
print(len(out), int(in2012.sum()), int(in2016.sum()))
