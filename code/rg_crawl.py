"""Scan Resmi Gazete daily index pages (2012-05-31 .. today) for items whose title mentions 'riskli alan'.
Polite: one request at a time, 0.3 s pause. Output: rg_riskli.csv (rg_date, page, title, href)."""
import csv, html, re, sys, time
from datetime import date, timedelta
from pathlib import Path
import requests

OUT = Path(__file__).with_name("rg_riskli.csv")
H = {"User-Agent": "Mozilla/5.0 (academic research; risky-area decisions index)"}
BASE = "https://www.resmigazete.gov.tr/eskiler"
pat = re.compile(r"riskli\s+alan", re.I)
s = requests.Session()


def get(url):
    for k in range(3):
        try:
            r = s.get(url, headers=H, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            b = r.content
            try:
                return b.decode("utf-8")
            except UnicodeDecodeError:
                return b.decode("cp1254", errors="replace")
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def items(t, base):
    # each index entry is an <a href=...>title</a>; keep entries whose anchor text mentions riskli alan
    out = []
    for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', t, re.S | re.I):
        txt = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(2)))).strip()
        if pat.search(txt.replace("İ", "i").replace("I", "ı")) or pat.search(txt):
            out.append((txt, requests.compat.urljoin(base, m.group(1))))
    # fallback: plain-text mention without anchor
    if not out:
        plain = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))
        for m in pat.finditer(plain.replace("İ", "i")):
            out.append((plain[max(0, m.start() - 250): m.end() + 150], ""))
    return out


start = date(2012, 5, 31)
done = set()
if OUT.exists():
    with open(OUT, encoding="utf-8") as f:
        for r in csv.reader(f):
            if r and r[0] == "#done":
                done.add(r[1])
f = open(OUT, "a", newline="", encoding="utf-8")
w = csv.writer(f)
d = start
while d <= date.today():
    key = d.strftime("%Y%m%d")
    if key not in done:
        url = f"{BASE}/{d:%Y}/{d:%m}/{key}.htm"
        t = get(url)
        pages = [(url, t)] if t else []
        if t:
            for mm in sorted(set(re.findall(rf'{key}M\d\.htm', t))):
                u2 = f"{BASE}/{d:%Y}/{d:%m}/{mm}"
                pages.append((u2, get(u2)))
                time.sleep(0.3)
        for u, tt in pages:
            if tt:
                for txt, href in items(tt, u):
                    w.writerow([d.isoformat(), u, txt, href])
        w.writerow(["#done", key, "ok" if t else "none"])
        f.flush()
        time.sleep(0.3)
    if d.day == 1:
        print(d, flush=True)
    d += timedelta(days=1)
f.close()
print("finished")
