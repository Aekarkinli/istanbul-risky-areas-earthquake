"""Download the annexes of the Istanbul risky-area decisions and OCR their coordinate lists.

For each decision in out/istanbul_decisions_raw.csv (kind declared/revoked/excluded):
  - .htm decisions (2012-2016): the annex is a linked PDF; .pdf decisions (2016-): annex pages follow the decision.
  - every page is rendered at 200 dpi and read with RapidOCR;
  - coordinate tokens are recognised by shape: Y (easting) 6 digits 300000-700000, X (northing) 7 digits
    4400000-4700000, with optional thousands separators; each Y is paired with the X on the same text row;
  - table order: tokens are grouped into column blocks by horizontal position, read top to bottom, left block first,
    which follows the point numbering of the printed tables;
  - the page heading gives the area label (ALAN-1, ALAN-2 ...); points are accumulated per (decision, area).
Output: out/annex_points.csv (karar, page, area, seq, y, x, conf), out/annex_pages.csv (page log)
Raw files: data/raw/annex/<decision>/... (PDF and page PNG)"""
import csv, json, re, sys, time
from pathlib import Path
import fitz
import pandas as pd
import requests
from rapidocr_onnxruntime import RapidOCR

R = Path(__file__).resolve().parents[1]
RAW = R / "data/raw/annex"
RAW.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (academic research; risky-area annexes)"}
D = pd.read_csv(R / "out/istanbul_decisions_raw.csv")
D = D[D.kind.isin(["declared", "revoked", "excluded"])]
# optional: python d05_annex_ocr.py --dpi 300 --only out/redo.txt  (re-read selected decisions at a higher dpi;
# pixel thresholds scale with dpi; output goes to out/annex_points_<dpi>.csv)
DPI = int(sys.argv[sys.argv.index("--dpi") + 1]) if "--dpi" in sys.argv else 200
if "--only" in sys.argv:
    only = (R / sys.argv[sys.argv.index("--only") + 1]).read_text(encoding="utf-8").split()
    D = D[D.karar.astype(str).isin(only)]
SC = DPI / 200
SUF = "" if DPI == 200 else f"_{DPI}"
ocr = RapidOCR()
NUM = re.compile(r"^[\d.,\s]+$")


def num(s):
    """parse printed coordinates -> float. Fractions have 3 digits like thousands groups, so the integer length is
    fixed by the coordinate type: easting 6 digits (420,441.325), northing 7 digits (4,540,987.245).
    The first group tells which: 1 digit -> northing; 3 digits -> easting; no separators -> digits before the dot."""
    s = s.replace(" ", "")
    if not NUM.match(s):
        return None
    g = re.split(r"[.,]", s)
    if any(x == "" for x in g):
        return None
    digits = "".join(g)
    if len(g) == 1:
        L = len(digits)
    elif len(g) == 2:
        L = len(g[0])
    elif len(g[0]) == 1:
        L = 7
    elif len(g[0]) == 3:
        L = 6
    else:
        L = len(g[0])
    if L > len(digits):
        return None
    return float(digits[:L] + ("." + digits[L:] if len(digits) > L else ""))


def get(url):
    for k in range(3):
        try:
            r = requests.get(url, headers=H, timeout=120)
            r.raise_for_status()
            return r.content
        except Exception:
            time.sleep(5 * (k + 1))
    return None


def pdfs_for(url, folder):
    out = []
    b = get(url)
    if b is None:
        return out
    if url.lower().endswith(".pdf"):
        f = folder / url.rsplit("/", 1)[1]
        f.write_bytes(b)
        out.append(f)
    else:
        t = b.decode("cp1254", errors="replace")
        for l in re.findall(r'href="([^"]+\.pdf)"', t, re.I):
            u2 = requests.compat.urljoin(url, l)
            bb = get(u2)
            if bb:
                f = folder / u2.rsplit("/", 1)[1]
                f.write_bytes(bb)
                out.append(f)
    return out


def read_page(png):
    cache = png.with_suffix(".ocr.json")
    if cache.exists():
        toks = json.loads(cache.read_text(encoding="utf-8"))
    else:
        res, _ = ocr(str(png))
        toks = [([[float(v) for v in pt] for pt in r[0]], r[1].strip(), float(r[2])) for r in (res or [])]
        cache.write_text(json.dumps(toks, ensure_ascii=False), encoding="utf-8")
    text = " ".join(t[1] for t in toks)
    area = re.search(r"ALAN[\s\-–]*(\d+)", text.upper().replace("İ", "I"))
    ys, xs = [], []
    for box, s, c in toks:
        v = num(s)
        if v is None:
            continue
        cx = (box[0][0] + box[1][0]) / 2
        cy = (box[0][1] + box[2][1]) / 2
        h = abs(box[2][1] - box[0][1])
        if 300000 <= v <= 700000:
            ys.append((cx, cy, h, v, c))
        elif 4400000 <= v <= 4700000:
            xs.append((cx, cy, h, v, c))
    ints = []
    for box, s, c in toks:
        if re.fullmatch(r"\d{1,4}", s):
            ints.append(((box[0][0] + box[1][0]) / 2, (box[0][1] + box[2][1]) / 2, int(s)))
    pairs = []
    for cx, cy, h, v, c in ys:
        # the northing printed on the same row: to the right, within 450 px, closest in vertical position
        right = [x for x in xs if 0 < x[0] - cx < 450 * SC and abs(x[1] - cy) < max(h, 12 * SC) * 0.6]
        if right:
            x = min(right, key=lambda z: abs(z[1] - cy))
            # point number: the nearest small integer on the same row to the left of the easting
            left = [t for t in ints if t[0] < cx and cx - t[0] < 250 * SC and abs(t[1] - cy) < max(h, 12 * SC) * 0.8]
            no = min(left, key=lambda t: cx - t[0])[2] if left else None
            pairs.append((cx, cy, v, x[3], min(c, x[4]), no))
    # column blocks by gaps in horizontal position of Y tokens
    pairs.sort(key=lambda p: p[0])
    blocks, cur = [], []
    for p in pairs:
        if cur and p[0] - cur[-1][0] > 120 * SC:
            blocks.append(cur)
            cur = []
        cur.append(p)
    if cur:
        blocks.append(cur)
    ordered = [p for b in blocks for p in sorted(b, key=lambda q: q[1])]
    return (area.group(1) if area else ""), ordered, text[:200]


pts = open(R / f"out/annex_points{SUF}.csv", "w", newline="", encoding="utf-8")
log = open(R / f"out/annex_pages{SUF}.csv", "w", newline="", encoding="utf-8")
wp, wl = csv.writer(pts), csv.writer(log)
wp.writerow(["karar", "rg_date", "pdf", "page", "area", "seq", "no", "y", "x", "conf"])
wl.writerow(["karar", "pdf", "page", "area", "n_pairs", "head"])
for _, r in D.iterrows():
    key = re.sub(r"[^\w]", "_", str(r.karar))
    folder = RAW / key
    folder.mkdir(exist_ok=True)
    files = sorted(folder.glob("*.pdf")) or pdfs_for(r.url, folder)
    last_area = "1"
    for f in files:
        doc = fitz.open(f)
        for i, p in enumerate(doc):
            png = folder / f"{f.stem}_p{i + 1}{SUF}.png"
            if not png.exists():
                p.get_pixmap(dpi=DPI).save(png)
            area, ordered, head = read_page(png)
            if ordered:
                area = area or last_area
                last_area = area
                for k, (cx, cy, y, x, c, no) in enumerate(ordered):
                    wp.writerow([r.karar, r.rg_date, f.name, i + 1, area, k, no, y, x, round(c, 3)])
            wl.writerow([r.karar, f.name, i + 1, area, len(ordered), head])
        pts.flush(); log.flush()
    print(r.karar, len(files), flush=True)
pts.close(); log.close()
print("finished")
