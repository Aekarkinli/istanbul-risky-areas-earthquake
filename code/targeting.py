"""Exploratory neighbourhood-level check: do risky-area declarations cover neighbourhoods with high expected earthquake damage?
Unit: IBB neighbourhood (959). Risk: IBB scenario (Mw 7.5, night) very heavy + heavy damaged buildings.
Declared: neighbourhood named in at least one declaration (Resmi Gazete). Period split at Law 6704 (RG 26.04.2016)."""
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).parent
B = pd.read_csv(H.parent / "ibb/ibb.csv", sep=";", encoding="cp1254")
S = pd.read_csv(H.parent / "ibb2/senaryo.csv", sep=None, engine="python", encoding="cp1254")
X = B.merge(S.drop(columns=["ilce_adi", "mahalle_adi"]), left_on="mahalle_uavt", right_on="mahalle_koy_uavt")
X["bld"] = X[["1980_oncesi", "1980-2000_arasi", "2000_sonrasi"]].sum(axis=1)
X["heavy"] = X.cok_agir_hasarli_bina_sayisi + X.agir_hasarli_bina_sayisi
X["heavy_rate"] = X.heavy / X.bld.where(X.bld > 0)
X["pre80"] = X["1980_oncesi"] / X.bld.where(X.bld > 0)
O = pd.read_csv(H / "istanbul_decl_mahalle.csv")
O = O[(O.kind == "declared") & O.uavt.notna()]
O["post"] = pd.to_datetime(O.rg_date) >= "2016-04-26"
first = O.groupby("uavt").agg(first=("rg_date", "min"), any_pre=("post", lambda s: (~s).any()), any_post=("post", "any"))
X = X.merge(first, left_on="mahalle_uavt", right_index=True, how="left")
X["decl"] = X["first"].notna()
X = X[X.bld > 0].copy()


def auc(score, y):
    """probability that a declared neighbourhood ranks above an undeclared one (Mann-Whitney)"""
    r = score.rank()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def capture(score, y, w):
    """share of total expected heavy damage held by declared neighbourhoods, and by the same number of
    top-ranked neighbourhoods (ideal targeting under this risk measure)"""
    k = int(y.sum())
    top = w[score.sort_values(ascending=False).index[:k]].sum()
    return w[y].sum() / w.sum(), top / w.sum()


lines = [f"neighbourhoods with buildings: {len(X)}; declared at least once: {int(X.decl.sum())}"]
for lab, y in (("all declarations", X.decl), ("before Law 6704", X.any_pre.eq(True)), ("after Law 6704", X.any_post.eq(True))):
    y = y.fillna(False).astype(bool)
    lines.append(f"\n{lab}: n={int(y.sum())}")
    for col in ("heavy", "heavy_rate", "pre80", "bld"):
        a = auc(X[col], y)
        lines.append(f"  {col:10s} declared median {X.loc[y, col].median():.3f}  other median {X.loc[~y, col].median():.3f}  AUC {a:.2f}")
    got, ideal = capture(X.heavy, y, X.heavy)
    lines.append(f"  expected heavy-damage buildings in declared neighbourhoods: {got:.1%} of city total; "
                 f"same number of top-risk neighbourhoods: {ideal:.1%}; random expectation {y.mean():.1%}")
# bootstrap interval for AUC of heavy_rate (all declarations)
rng = np.random.default_rng(1)
y = X.decl.astype(bool).values
v = X.heavy_rate.values
bs = []
for _ in range(2000):
    i = rng.integers(0, len(X), len(X))
    yy, vv = y[i], pd.Series(v[i])
    if yy.sum() > 0:
        bs.append(auc(vv, pd.Series(yy)))
lines.append(f"\nAUC heavy_rate, all declarations, bootstrap 95% interval: {np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}")
open(H / "targeting_result.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
X.to_csv(H / "mahalle_panel.csv", index=False, encoding="utf-8")
print("\n".join(lines))
