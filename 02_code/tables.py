"""
Robustness, components and reporter sub-sample tables.

    python tables.py

Writes ../03_results/report/.
"""
import os
import numpy as np
import pandas as pd

from report_numbers import series, t_nw, ann
from window import clip

REPORT = "../03_results/report"
ROB = "../03_results/robustness"
MARKETS = {"oslo": "Norway", "stockholm": "Sweden", "copenhagen": "Denmark"}
ORDER = ["Norway", "Sweden", "Denmark"]
IFRS_START = pd.Period("2006-07", freq="M")
COVERAGE_THRESHOLD = 0.50
MIN_POOL_MONTHS = 120


def rob_read(m, spec, k):
    path = f"{ROB}/{m}_{spec}_{k}.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, comment="#")
    return clip(d.set_index(pd.PeriodIndex(d.iloc[:, 0].astype(str), freq="M")).iloc[:, 1].dropna())


def coverage_years():
    c = pd.concat({m: pd.read_csv(f"{ROB}/{m}_coverage.csv", index_col=0)["sga_share"]
                   for m in MARKETS}, axis=1)
    ok = (c >= COVERAGE_THRESHOLD).all(axis=1)
    return sorted(int(y) for y in ok[ok].index)


def stats_pair(h, hm, i, months=None):
    """HML mean/t and Delta mean/t, optionally on a subset of months."""
    out = {}
    if h is not None:
        hh = h if months is None else h[h.index.isin(months)]
        out |= {"hml": ann(hh), "hml_t": t_nw(hh), "n": len(hh)}
    if hm is not None and i is not None:
        d = (i - hm).dropna()
        d = d if months is None else d[d.index.isin(months)]
        out |= {"delta": ann(d), "delta_t": t_nw(d), "n_d": len(d)}
    return out


def robustness_table():
    import robustness as rb
    cov = coverage_years()
    rows = []
    for m, lab in MARKETS.items():
        base = {k: rob_read(m, "baseline", k) for k in ["hml", "hml_matched", "ihml"]}
        allm = base["hml"].index.union(base["ihml"].index)
        pre = allm[allm < IFRS_START]
        post = allm[allm >= IFRS_START]
        covm = allm[np.isin(np.where(allm.month >= 7, allm.year, allm.year - 1), cov)]
        for name, label, settings, conv in rb.SPECS:
            s = {k: rob_read(m, name, k) for k in ["hml", "hml_matched", "ihml"]}
            if s["hml"] is None:
                continue
            r = stats_pair(s["hml"] if conv else None, s["hml_matched"], s["ihml"])
            rows.append({"market": lab, "spec": name} | r)
        for name, months in [("pre_ifrs", pre), ("ifrs", post), ("coverage", covm)]:
            r = stats_pair(base["hml"], base["hml_matched"], base["ihml"], months)
            rows.append({"market": lab, "spec": name} | r)
        sy = lambda idx: np.where(idx.month >= 7, idx.year, idx.year - 1)
        for ded, htag in [("none", "book_equity"), ("goodwill", "book_equity_matched_dgoodwill"),
                          ("all", "book_equity_matched_dall")]:
            d = (series(m, f"ibook_equity_d{ded}") - series(m, htag)).dropna()
            for a, b in [(1990, 1997), (1998, 2005), (2006, 2026)]:
                x = d[(sy(d.index) >= a) & (sy(d.index) <= b)]
                rows.append({"market": lab, "spec": f"fy{a}_{b}_{ded}", "delta": ann(x),
                             "delta_t": t_nw(x), "n_d": len(x)})
        for name, tag in [("ptbv", "ptbv"), ("ff_book_equity", "ff_book_equity")]:
            path = f"../03_results/sweep/hml_{m}_{tag}_monthly.csv"
            if os.path.exists(path):
                rows.append({"market": lab, "spec": name} | stats_pair(series(m, tag), None, None))
    out = pd.DataFrame(rows)
    out.to_csv(f"{REPORT}/table_robustness.csv", index=False)
    return out


def components_table():
    """Delta when the adjustment uses one component at a time (goodwill deducted)."""
    specs = ["gdwl_only", "k_only", "o_only", "baseline", "ekp_stock"]
    rows = []
    for name in specs:
        d = pd.concat({MARKETS[m]: rob_read(m, name, "ihml") - rob_read(m, name, "hml_matched")
                       for m in MARKETS}, axis=1)
        r = {"spec": name}
        for mk in ORDER:
            x = d[mk].dropna()
            r[mk], r[f"{mk}_t"], r[f"{mk}_n"] = ann(x), t_nw(x), len(x)
        p = d.dropna().mean(axis=1)
        r["Pooled"], r["Pooled_t"], r["Pooled_n"] = ann(p), t_nw(p), len(p)
        for tag, x in [("pre", p[p.index < IFRS_START]), ("post", p[p.index >= IFRS_START])]:
            r[f"Pooled_{tag}"], r[f"Pooled_{tag}_t"] = ann(x), t_nw(x)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(f"{REPORT}/table_components.csv", index=False)
    return t


def reporters_table():
    """Delta among firms that report R&D and/or SG&A."""
    specs = ["rd_ever", "rd_current", "sga_ever", "rd_sga"]
    base = pd.concat({MARKETS[m]: rob_read(m, "baseline", "ihml") - rob_read(m, "baseline", "hml_matched")
                      for m in MARKETS}, axis=1)
    shares = {MARKETS[m]: pd.read_csv(f"{ROB}/{m}_reporter_shares.csv").set_index("spec")["share"]
              for m in MARKETS}
    rows = []
    for name in specs:
        d = {}
        for m in MARKETS:
            i, hm = rob_read(m, name, "ihml"), rob_read(m, name, "hml_matched")
            d[MARKETS[m]] = (i - hm).dropna() if len(i) and len(hm) else pd.Series(dtype=float)
        r = {"spec": name}
        for mk in ORDER:
            x = d[mk]
            r[mk] = ann(x) if len(x) >= 24 else np.nan
            r[f"{mk}_t"] = t_nw(x) if len(x) >= 24 else np.nan
            r[f"{mk}_n"], r[f"{mk}_share"] = len(x), shares[mk][name]
        pool = [mk for mk in ORDER if len(d[mk]) >= MIN_POOL_MONTHS]
        c = pd.concat({mk: d[mk] for mk in pool}, axis=1).dropna()
        p = c.mean(axis=1)
        b = base[pool].loc[c.index].mean(axis=1)
        r |= {"pool_markets": "+".join(pool), "Pooled": ann(p), "Pooled_t": t_nw(p),
              "Pooled_n": len(p), "Pooled_se": ann(p) / t_nw(p), "start": str(p.index.min()),
              "All": ann(b), "All_t": t_nw(b)}
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(f"{REPORT}/table_reporters.csv", index=False)
    return t


if __name__ == "__main__":
    os.makedirs(REPORT, exist_ok=True)
    print(robustness_table().round(2).to_string(index=False))
    print(components_table().round(2).to_string(index=False))
    print(reporters_table().round(2).to_string(index=False))
