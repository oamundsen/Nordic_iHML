"""
Summary statistics, pooled estimates, power, sample counts and appendix tables.

    python report_numbers.py [results pooled concentration data extras appendix]

Writes ../03_results/report/.
"""
import io
import os
import sys
import json
import contextlib
import numpy as np
import pandas as pd

import hml as h
from window import clip, clip_years, clip_fiscal, clip_ym, START_ID, END_ID

SWEEP = "../03_results/sweep"
BENCH = "../01_data/benchmarks"
OUT = "../03_results/report"
MARKETS = {"oslo": "OSLO", "stockholm": "STOCKHOLM", "copenhagen": "COPENHAGEN"}
LABEL = {"oslo": "Norway", "stockholm": "Sweden", "copenhagen": "Denmark"}
NUMBERS = {}


def note(key, value):
    NUMBERS[key] = value if not isinstance(value, (np.floating, np.integer)) else value.item()


def series(market, tag):
    d = pd.read_csv(f"{SWEEP}/hml_{market}_{tag}_monthly.csv", comment="#")
    d.columns = ["date", "ret"]
    return clip(d.set_index(pd.PeriodIndex(d["date"], freq="M"))["ret"].dropna())


def t_nw(x, lags=6):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def ols_nw(y, x, lags=6):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += (1 - k / (lags + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi
    return b, b / np.sqrt(np.diag(V)), e


def ann(x):
    return float(np.mean(x) * 1200)


def compound(s, k):
    g = (s.index.year * 12 + s.index.month - 1) // k
    c = s.groupby(g).count()
    r = (1 + s).groupby(g).prod() - 1
    return r[c == k]


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **kw)


def setup(market):
    h.MARKET = MARKETS[market]
    h.DATA = f"../01_data/{MARKETS[market]}_core_raw_data.xlsx"
    h.BM_SOURCE, h.ADD_INTANGIBLE, h.MATCH_DEDUCTION = "book_equity", False, None
    return quiet(h.prepare)


def results():
    os.makedirs(OUT, exist_ok=True)
    periods = [("early", 1990, 1999), ("2000s", 2000, 2009), ("post2010", 2010, 2026)]

    rows = []
    for m in MARKETS:
        s = series(m, "book_equity")
        r = {"market": LABEL[m], "start": str(s.index.min()), "end": str(s.index.max()),
             "months": len(s), "mean": ann(s), "t_nw": t_nw(s),
             "sd": s.std() * np.sqrt(12) * 100, "sharpe": s.mean() / s.std() * np.sqrt(12),
             "skew": s.skew(), "worst": s.min() * 100, "worst_month": str(s.idxmin())}
        for lab, a, b in periods:
            r[f"mean_{lab}"] = ann(s[(s.index.year >= a) & (s.index.year <= b)])
        r["mean_from2000"] = ann(s[s.index.year >= 2000])
        rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(f"{OUT}/table_hml.csv", index=False)

    be, pt = series("stockholm", "book_equity"), series("stockholm", "ptbv")
    sw = []
    for a, b in [(1990, 1993), (1994, 1999), (2000, 2026)]:
        j = pd.concat([be, pt], axis=1, keys=["be", "pt"]).dropna()
        j = j[(j.index.year >= a) & (j.index.year <= b)]
        sw.append({"period": f"{a}-{b}", "months": len(j), "be": ann(j.be), "ptbv": ann(j.pt)})
    pd.DataFrame(sw).to_csv(f"{OUT}/sweden_be_vs_ptbv.csv", index=False)

    rows = []
    for m in MARKETS:
        for ded, base_tag in [("none", "book_equity"),
                              ("goodwill", "book_equity_matched_dgoodwill"),
                              ("all", "book_equity_matched_dall")]:
            i = series(m, f"ibook_equity_d{ded}")
            hb = series(m, base_tag)
            j = pd.concat([hb, i], axis=1, keys=["h", "i"]).dropna()
            d = j.i - j.h
            b, tb, e = ols_nw(j.i.values, j.h.values)
            r = {"market": LABEL[m], "deduction": ded, "ihml_months": len(i),
                 "ihml": ann(i), "ihml_t_nw": t_nw(i),
                 "ihml_common": ann(j.i), "ihml_common_t_nw": t_nw(j.i),
                 "hml_matched_t_nw": t_nw(j.h),
                 "common_months": len(j), "hml_matched": ann(j.h),
                 "delta": ann(d), "delta_t_nw": t_nw(d),
                 "delta_se_nw": ann(d) / t_nw(d) if t_nw(d) else np.nan,
                 "delta_sd": d.std() * np.sqrt(12) * 100,
                 "alpha": b[0] * 1200, "alpha_t_nw": tb[0], "beta": b[1],
                 "appraisal": b[0] * 12 / (e.std(ddof=2) * np.sqrt(12)),
                 "rho": j.h.corr(j.i)}
            for lab, a, bb in periods:
                k = j[(j.index.year >= a) & (j.index.year <= bb)]
                r[f"hml_{lab}"], r[f"ihml_{lab}"] = ann(k.h), ann(k.i)
            rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(f"{OUT}/table_ihml.csv", index=False)

    od = pd.read_csv(f"{BENCH}/odegaard_norway_pricing_factors_monthly.csv")
    od = od.set_index(pd.to_datetime(od["date"].astype(str)).dt.to_period("M"))["HML"].dropna()
    aug = pd.Period("2010-08", "M")
    note("odegaard_aug2010_pct", od[aug] * 100)
    note("odegaard_aug2010_sd_units", (od[aug] - od.mean()) / od.std())
    rest = od.drop(aug)
    note("odegaard_next_largest_pct", rest.max() * 100)
    note("odegaard_largest_abs_other_pct", rest.abs().max() * 100)

    def jkp(c):
        x = pd.read_csv(f"{BENCH}/jkp_{c}_be_me_monthly_vw.csv")
        return x.set_index(pd.to_datetime(x["date"]).dt.to_period("M"))["ret"]

    bench = [("oslo", "book_equity", "Odegaard", od),
             ("oslo", "book_equity", "Odegaard excl. Aug 2010", od.drop(aug)),
             ("oslo", "book_equity", "JKP", jkp("nor")),
             ("stockholm", "book_equity", "JKP", jkp("swe")),
             ("copenhagen", "book_equity", "JKP", jkp("dnk")),
             ("oslo", "ptbv", "Odegaard", od),
             ("oslo", "ptbv", "JKP", jkp("nor")),
             ("stockholm", "ptbv", "JKP", jkp("swe"))]
    rows = []
    for m, tag, name, b in bench:
        s = series(m, tag)
        j = pd.concat([s, b], axis=1, keys=["o", "b"]).dropna()
        r = {"market": LABEL[m], "signal": tag, "benchmark": name,
             "start": str(j.index.min()), "end": str(j.index.max()), "months": len(j),
             "ours": ann(j.o), "bench": ann(j.b), "corr_m": j.o.corr(j.b)}
        for k, lab in [(3, "q"), (6, "s")]:
            a, c = compound(j.o, k), compound(j.b, k)
            r[f"corr_{lab}"] = a.corr(c)
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT}/table_benchmarks.csv", index=False)

    for f in ["table_hml", "table_ihml", "table_benchmarks", "sweden_be_vs_ptbv"]:
        print(f"\n== {f}")
        print(pd.read_csv(f"{OUT}/{f}.csv").round(3).to_string(index=False))


def concentration():
    """Swedish Delta with the largest firms removed one at a time."""
    p0 = setup("stockholm")
    m = p0["master"]
    cap = (p0["june_all"].merge(m[["symbol", "company"]], on="symbol")
             .groupby(["sort_year", "company"])["market_value"].sum().unstack(fill_value=0))
    share = cap.div(cap.sum(1), axis=0).mean().sort_values(ascending=False)
    orig = h.prepare

    def run(excl, ai, ded, match):
        def prep():
            p = orig()
            p["master"] = p["master"][~p["master"]["company"].isin(excl)]
            p["june_cap"] = p["june_cap"][p["june_cap"]["symbol"].isin(set(p["master"]["symbol"]))]
            return p
        h.prepare = prep
        h.ADD_INTANGIBLE, h.INTANGIBLE_DEDUCTION, h.MATCH_DEDUCTION = ai, ded, match
        try:
            return clip(quiet(h.build))
        finally:
            h.prepare = orig

    rows = []
    for lab, ex in [("all", []), ("excl. Ericsson", ["ERICSSON"]),
                    ("excl. five largest", list(share.index[:5]))]:
        for ded in ["none", "goodwill"]:
            i = run(ex, True, ded, None)
            b = run(ex, False, None, None if ded == "none" else ded)
            j = pd.concat([b, i], axis=1, keys=["h", "i"]).dropna()
            d = j.i - j.h
            rows.append({"sample": lab, "deduction": ded, "delta": ann(d), "t_nw": t_nw(d)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/sweden_concentration.csv", index=False)
    note("sweden_ericsson_cap_share_pct", share["ERICSSON"] * 100)
    note("sweden_five_largest", list(share.index[:5]))
    print("\n== sweden_concentration\n" + out.round(3).to_string(index=False))


def data():
    os.makedirs(OUT, exist_ok=True)
    funnel, multi, cover, desc, sect = [], [], [], [], []
    for m in MARKETS:
        p = setup(m)
        s, full, master = p["sheets"], p["full"], p["master"]
        s0 = s
        s = dict(s)
        for k in ["book_equity_annual", "sga_annual", "rd_annual", "intangible_assets_annual",
                  "goodwill_annual"]:
            if k in s:
                s[k] = clip_fiscal(s[k])
        s["market_value_monthly"] = clip_ym(s["market_value_monthly"])
        june_full, alive = p["june_all"], set(p["window"].index)
        p = dict(p, sheets=s, june_all=clip_years(p["june_all"]), june_cap=clip_years(p["june_cap"]))
        be = s["book_equity_annual"]

        cur = set(full["symbol"])
        row = {"market": LABEL[m], "initial": len(cur)}

        def drop(keep, key):
            nonlocal cur
            row[key] = len(cur) - len(cur & keep)
            cur = cur & keep

        drop(set(full.loc[full["category"].astype(str) == "Equities", "symbol"]), "non_equity")
        row["absent_from_master"] = 0
        drop(set(master["symbol"]), "financial")
        before = set(cur)
        drop(set(p["june_all"]["symbol"]), "no_live_market_cap")
        none = before - set(june_full["symbol"])
        ri = s0["return_index_monthly"].dropna(subset=["return_index"])
        no_ri = none - set(ri["symbol"])
        never = (none - no_ri) - alive
        note(f"{m}_nolive_total", len(none))
        note(f"{m}_nolive_no_ri", len(no_ri))
        note(f"{m}_nolive_never_live", len(never))
        note(f"{m}_nolive_other", len(none) - len(no_ri) - len(never))
        j = p["june_all"][p["june_all"]["symbol"].isin(cur)]
        prim = set(h.keep_primary_line(j, master, p["window"]["last_alive"])["symbol"])
        drop(prim, "secondary_class")
        drop(set(be["symbol"]), "no_accounting")
        drop(set(be.loc[be["book_equity"] > 0, "symbol"]), "negative_be")
        drop(set(p["june_cap"]["symbol"]), "listing_history")
        row["securities_entering"] = len(cur)
        firm = clip_years(quiet(h.bm_from_book_equity, be.assign(sort_year=lambda d: d["fiscal_year"] + 1),
                                p["june_cap"], master, p["dec_cap"], size_cap=p["june_all"]))
        row["firms_entering"] = firm["company"].nunique()
        per_year = firm.groupby("sort_year")["company"].nunique()
        row["median_firms_per_year"] = int(per_year.median())
        row["min_firms_per_year"] = int(per_year.min())
        row["firm_years"] = len(firm)
        row["months_defined"] = len(series(m, "book_equity"))
        note(f"{m}_hml_months_lost_inside", END_ID - START_ID + 1 - row["months_defined"])
        funnel.append(row)

        g = full.groupby("company")["symbol"].nunique()
        multi.append({"market": LABEL[m], "companies": len(g), "multi_line": int((g > 1).sum()),
                      "lines_in_multi": int(g[g > 1].sum()),
                      "split_name_groups": int(full["company"].str.contains(r" \|").sum())})

        sortable = set(be.loc[(be["book_equity"] > 0) & be["symbol"].isin(master["symbol"]), "symbol"])
        c = {"market": LABEL[m], "sortable_securities": len(sortable)}
        for sh, col, k in [("sga_annual", "sga_expense", "sga"), ("rd_annual", "rd_expense", "rd")]:
            x = s[sh]
            c[f"{k}_securities"] = x.loc[(x[col] > 0) & x["symbol"].isin(sortable), "symbol"].nunique()
        ic = clip_fiscal(quiet(h.intangible_capital, s0))
        b2 = be[be["symbol"].isin(master["symbol"]) & (be["book_equity"] > 0)]
        mm = b2.merge(ic, on=["symbol", "fiscal_year"], how="left")
        c["share_firm_years_ic_pos"] = float((mm["ic"].fillna(0) > 0).mean())
        rd = s["rd_annual"][["symbol", "fiscal_year", "rd_expense"]]
        sg = s["sga_annual"].merge(rd, on=["symbol", "fiscal_year"], how="left")
        net = sg["sga_expense"] - sg["rd_expense"].fillna(0)
        c["sga_net_firm_years"] = int((sg["rd_expense"].fillna(0) > 0).sum())
        c["sga_net_to_zero"] = int(((sg["rd_expense"].fillna(0) > 0) & (net <= 0)).sum())
        cover.append(c)

        mv = s["market_value_monthly"].sort_values(["symbol", "year", "month"])
        rep = mv["market_value"] == mv.groupby("symbol")["market_value"].shift(1)
        d = {"market": LABEL[m], "mv_repeat_share": float(rep[mv.groupby("symbol").cumcount() > 0].mean())}
        jc = firm.merge(p["june_cap"].merge(master[["symbol", "company"]], on="symbol")
                        [["sort_year", "company"]].drop_duplicates(), on=["sort_year", "company"])
        d |= {"size_median": float(jc["size"].median()),
              "size_p25": float(jc["size"].quantile(.25)), "size_p75": float(jc["size"].quantile(.75)),
              "bm_median": float(jc["bm"].median()),
              "bm_p10": float(jc["bm"].quantile(.1)), "bm_p90": float(jc["bm"].quantile(.9))}
        desc.append(d)

        f2 = firm.merge(master[["company", "sector"]].drop_duplicates("company"), on="company")
        f2 = clip_years(f2)
        f2["ind"] = f2["sector"].map(ICB)
        n = f2.groupby(["sort_year", "ind"]).size().unstack(fill_value=0)
        v = f2.groupby(["sort_year", "ind"])["size"].sum().unstack(fill_value=0)
        sect.append(pd.DataFrame({(LABEL[m], "firms"): n.div(n.sum(1), axis=0).mean() * 100,
                                  (LABEL[m], "value"): v.div(v.sum(1), axis=0).mean() * 100}))
        note(f"sector_years_{m}", f"{f2.sort_year.min()}-{f2.sort_year.max()}")

    for name, rows in [("funnel", funnel), ("share_classes", multi),
                       ("coverage", cover), ("descriptives", desc)]:
        pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)
        print(f"\n== {name}\n" + pd.DataFrame(rows).round(3).T.to_string())
    st = pd.concat(sect, axis=1).fillna(0).reindex(list(ICB_ORDER)).round(1)
    st.to_csv(f"{OUT}/sector_table.csv")
    print("\n== sector_table\n" + st.to_string())


ICB_ORDER = ["Technology", "Telecommunications", "Health Care", "Industrials", "Energy",
             "Basic Materials", "Consumer Discretionary", "Consumer Staples", "Utilities",
             "Unclassified"]
ICB = {}
for ind, secs in {
        "Technology": ["Software and Computer Services", "Technology Hardware and Equipment"],
        "Telecommunications": ["Telecommunications Equipment", "Telecommunications Service Providers"],
        "Health Care": ["Health Care Providers", "Medical Equipment and Services",
                        "Pharmaceuticals and Biotechnology"],
        "Consumer Discretionary": ["Automobiles and Parts", "Consumer Services",
                                   "Household Goods and Home Construction", "Leisure Goods",
                                   "Personal Goods", "Media", "Retailers", "Travel and Leisure"],
        "Consumer Staples": ["Beverages", "Food Producers", "Tobacco",
                             "Personal Care, Drug and Grocery Stores"],
        "Industrials": ["Construction and Materials", "Aerospace and Defense",
                        "Electronic and Electrical Equipment", "General Industrials",
                        "Industrial Engineering", "Industrial Support Services",
                        "Industrial Transportation"],
        "Basic Materials": ["Industrial Materials", "Industrial Metals and Mining",
                            "Precious Metals and Mining", "Chemicals"],
        "Energy": ["Oil, Gas and Coal", "Alternative Energy"],
        "Utilities": ["Electricity", "Gas, Water and Multi-utilities", "Waste and Disposal Services"],
        "Unclassified": ["Unclassified"]}.items():
    for s_ in secs:
        ICB[s_] = ind


IFRS_START = pd.Period("2006-07", freq="M")
US_EFFECT = 2.11
PAIRS = [("none", "book_equity"), ("goodwill", "book_equity_matched_dgoodwill"),
         ("all", "book_equity_matched_dall")]


def _phi(z):
    import math
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def power(effect, se, crit=1.96):
    """Probability that a two-sided 5% test rejects when the true mean is `effect`."""
    return _phi(-crit + effect / se) + _phi(-crit - effect / se)


def pooled():
    """Equal-weighted average of the three markets on common months."""
    rows, prow = [], []
    delta = {}
    for ded, base in PAIRS:
        d = pd.concat({LABEL[m]: series(m, f"ibook_equity_d{ded}") - series(m, base)
                       for m in MARKETS}, axis=1)
        delta[ded] = d
        for lab in d:
            x = d[lab].dropna()
            se = ann(x) / t_nw(x)
            prow.append({"series": f"delta_{ded}", "market": lab, "months": len(x),
                         "mean": ann(x), "se": se, "t_nw": t_nw(x),
                         "power_us_effect": power(US_EFFECT, se),
                         "mde_80": (1.96 + 0.8416) * se})
    gaps = {"gap_none_all": ("none", "all"), "gap_goodwill_all": ("goodwill", "all"),
            "gap_none_goodwill": ("none", "goodwill")}
    frames = {f"delta_{k}": v for k, v in delta.items()}
    frames["hml"] = pd.concat({LABEL[m]: series(m, "book_equity") for m in MARKETS}, axis=1)
    for name, (a, b) in gaps.items():
        frames[name] = pd.concat({LABEL[m]: series(m, f"ibook_equity_d{a}")
                                  - series(m, f"ibook_equity_d{b}") for m in MARKETS}, axis=1)
    for name, d in frames.items():
        c = d.dropna()
        p = c.mean(axis=1)
        for lab, x in [("full", p), ("pre_ifrs", p[p.index < IFRS_START]),
                       ("ifrs", p[p.index >= IFRS_START])]:
            se = ann(x) / t_nw(x)
            r = {"series": name, "sample": lab, "start": str(x.index.min()),
                 "end": str(x.index.max()), "months": len(x), "mean": ann(x),
                 "se": se, "t_nw": t_nw(x)}
            if name.startswith("delta") and lab == "full":
                r |= {"power_us_effect": power(US_EFFECT, se), "mde_80": (1.96 + 0.8416) * se}
                cc = c.corr().values
                r |= {"corr_min": float(cc[np.triu_indices(3, 1)].min()),
                      "corr_max": float(cc[np.triu_indices(3, 1)].max())}
                prow.append({"series": name, "market": "Pooled", "months": len(x),
                             "mean": ann(x), "se": se, "t_nw": t_nw(x),
                             "power_us_effect": power(US_EFFECT, se),
                             "mde_80": (1.96 + 0.8416) * se})
            rows.append(r)
        for mk in d:
            own = d[mk].dropna()
            for lab, x in [("full", own), ("pre_ifrs", own[own.index < IFRS_START]),
                           ("ifrs", own[own.index >= IFRS_START])]:
                rows.append({"series": f"{name}_{mk}", "sample": lab,
                             "start": str(x.index.min()), "end": str(x.index.max()),
                             "months": len(x), "mean": ann(x),
                             "se": ann(x) / t_nw(x), "t_nw": t_nw(x)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/table_pooled.csv", index=False)
    pw = pd.DataFrame(prow)
    pw.to_csv(f"{OUT}/table_power.csv", index=False)
    print("\n== pooled\n" + out.round(2).to_string(index=False))
    print("\n== power\n" + pw.round(2).to_string(index=False))


def appendix():
    import controls as ct
    import robustness as rb

    rows = []
    for m in MARKETS:
        c = ct.load(m)
        htag, itag = ct.PAIRS["goodwill"]
        d = pd.concat([pd.concat({"HML": series(m, htag), "iHML": series(m, itag)}, axis=1),
                       c[["MKT_RF", "SMB", "SMB5", "UMD", "RMW", "CMA"]]], axis=1).dropna()
        for f in ["MKT_RF", "SMB", "SMB5", "UMD", "RMW", "CMA"]:
            rows.append({"market": LABEL[m], "factor": f, "months": len(d), "mean": ann(d[f]),
                         "t_nw": t_nw(d[f]), "sd": d[f].std() * np.sqrt(12) * 100,
                         "corr_hml": d[f].corr(d["HML"]), "corr_ihml": d[f].corr(d["iHML"])})
    od = pd.read_csv(f"{BENCH}/odegaard_norway_pricing_factors_monthly.csv")
    od = od.set_index(pd.to_datetime(od["date"].astype(str)).dt.to_period("M"))
    c = ct.load("oslo")
    for f in ["SMB", "UMD"]:
        j = pd.concat({"mine": c[f], "bench": od[f]}, axis=1).dropna()
        q = lambda s, k: compound(s, k)
        rows.append({"market": "Norway", "factor": f"{f}_vs_odegaard", "months": len(j),
                     "mean": ann(j["mine"]), "bench_mean": ann(j["bench"]),
                     "corr_m": j["mine"].corr(j["bench"]),
                     "corr_q": q(j["mine"], 3).corr(q(j["bench"], 3)),
                     "corr_s": q(j["mine"], 6).corr(q(j["bench"], 6)),
                     "start": str(j.index.min()), "end": str(j.index.max())})
    htag, itag = ct.PAIRS["goodwill"]
    d = pd.concat([pd.concat({"HML": series("oslo", htag), "iHML": series("oslo", itag)}, axis=1),
                   c[["MKT_RF", "SMB", "UMD"]], od[["SMB", "UMD"]].add_suffix("_od")],
                  axis=1).dropna()
    for lab, regs in [("own", ["MKT_RF", "SMB", "UMD"]), ("odegaard", ["MKT_RF", "SMB_od", "UMD_od"])]:
        for lhs, other in [("iHML", "HML"), ("HML", "iHML")]:
            bb, tt, _, _ = ct.nw_ols(d[lhs].values, d[regs + [other]].values)
            rows.append({"market": "Norway", "factor": f"alpha_{lhs}_{lab}_controls",
                         "months": len(d), "mean": bb[0] * 1200, "t_nw": tt[0],
                         "start": str(d.index.min()), "end": str(d.index.max())})
    pd.DataFrame(rows).to_csv(f"{OUT}/table_control_factors.csv", index=False)
    print("\n== control factors\n" + pd.DataFrame(rows).round(2).to_string(index=False))

    rows = []
    for m in MARKETS:
        rb.set_market(MARKETS[m])
        rb.apply({})
        p = rb.prepared(MARKETS[m], {})
        _, matched, adj = rb.firms(p, "goodwill")
        matched, adj = clip_years(matched), clip_years(adj)
        a = h.assign_portfolios(matched).set_index(KEYS)["value_group"]
        b = h.assign_portfolios(adj).set_index(KEYS)["value_group"]
        g = pd.concat([a, b], axis=1, keys=["conv", "adj"]).dropna()
        tab = pd.crosstab(g["conv"], g["adj"], normalize="all") * 100
        order = {"Low": 0, "Mid": 1, "High": 2}
        up = (g["adj"].map(order) > g["conv"].map(order)).mean() * 100
        down = (g["adj"].map(order) < g["conv"].map(order)).mean() * 100
        r = {"market": LABEL[m], "firm_years": len(g), "same_pct": 100 - up - down,
             "toward_value_pct": up, "toward_growth_pct": down}
        ok = lambda f: int(((f["size"] > 0) & (f["bm"] > 0)).sum())
        plain, _, _ = rb.firms(p, "none")
        plain = clip_years(plain)
        r["firm_years_full"] = ok(plain)
        for ded, tag in [("goodwill", "goodwill"), ("intangible_assets", "all")]:
            _, mt, _ = rb.firms(p, ded)
            mt = clip_years(mt)
            r[f"firm_years_{tag}"] = ok(mt)
            r[f"lost_{tag}_pct"] = 100 * (1 - ok(mt) / ok(plain))
        for i in order:
            for j in order:
                r[f"{i}_to_{j}"] = float(tab.loc[i, j]) if (i in tab.index and j in tab.columns) else 0.0
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT}/table_reclassification.csv", index=False)
    print("\n== reclassification\n" + pd.DataFrame(rows).round(1).T.to_string())


KEYS = ["sort_year", "company"]


def be_vs_ptbv(hm=h):
    """HML from reported book equity against HML from price-to-book."""
    hm.MARKET, hm.DATA = "OSLO", "../01_data/OSLO_core_raw_data.xlsx"
    hm.BM_SOURCE, hm.ADD_INTANGIBLE, hm.MATCH_DEDUCTION = "book_equity", False, None
    p = quiet(hm.prepare)
    master, june_cap = p["master"], p["june_cap"]
    be = p["sheets"]["book_equity_annual"].assign(sort_year=lambda d: d["fiscal_year"] + 1)
    f_be = quiet(hm.bm_from_book_equity, be, june_cap, master, p["dec_cap"], size_cap=p["june_all"])
    f_pt = quiet(hm.bm_from_ptbv, p["sheets"]["ptbv_annual"], june_cap, master, size_cap=p["june_all"])
    f_be, f_pt = clip_years(f_be[f_be["bm"] > 0]), clip_years(f_pt[f_pt["bm"] > 0])
    c = f_be.merge(f_pt, on=KEYS, suffixes=("_be", "_pt"))
    ratio = c["bm_be"] / c["bm_pt"]
    a = hm.assign_portfolios(f_be.merge(c[KEYS], on=KEYS)).set_index(KEYS)["value_group"]
    b = hm.assign_portfolios(f_pt.merge(c[KEYS], on=KEYS)).set_index(KEYS)["value_group"]
    g = pd.concat([a, b], axis=1, keys=["be", "pt"]).dropna()
    out = {"nor_be_pt_firmyears": len(c), "nor_be_pt_median_ratio": float(ratio.median()),
           "nor_be_pt_within2": float(((ratio >= 0.5) & (ratio <= 2)).mean()),
           "nor_be_pt_diff_tercile": float((g["be"] != g["pt"]).mean()),
           "nor_be_pt_cross_extremes": int((((g["be"] == "Low") & (g["pt"] == "High"))
                                            | ((g["be"] == "High") & (g["pt"] == "Low"))).sum())}
    fac = {}
    for k, f in [("be", f_be), ("pt", f_pt)]:
        fac[k] = clip(hm.compute_hml(p["returns"], p["marketcap"],
                                     hm.assign_portfolios(f.merge(c[KEYS], on=KEYS)), june_cap, master))
    out["nor_common_be"], out["nor_common_pt"] = ann(fac["be"]), ann(fac["pt"])
    return out


def extras():
    import robustness as rb
    import controls as ct

    if os.path.exists(f"{SWEEP}/hml_oslo_ptbv_monthly.csv"):
        for k, v in be_vs_ptbv().items():
            note(k, v)
        full_be, full_pt = ann(series("oslo", "book_equity")), ann(series("oslo", "ptbv"))
        note("nor_full_be", full_be)
        note("nor_full_pt", full_pt)
        note("nor_gap_closed_share", 1 - (NUMBERS["nor_common_pt"] - NUMBERS["nor_common_be"])
             / (full_pt - full_be))

    s = series("stockholm", "book_equity")
    w = (1 + s).cumprod()
    trough = w[pd.Period("1997-01", "M"):pd.Period("2001-12", "M")].idxmin()
    peak = w[pd.Period("1994-01", "M"):trough].idxmax()
    note("swe_peak", str(peak))
    note("swe_trough", str(trough))
    note("swe_drawdown", float(w[trough] / w[peak] - 1))
    note("swe_val_2002_12_vs_peak", float(w[pd.Period("2002-12", "M")] / w[peak] - 1))

    rb.set_market("STOCKHOLM")
    rb.apply({})
    p = rb.prepared("STOCKHOLM", {})
    plain, _, adj = rb.firms(p, "none")
    a = h.assign_portfolios(plain).set_index(KEYS)["value_group"]
    b = h.assign_portfolios(adj).set_index(KEYS)["value_group"]
    a, b = (x[(x.index.get_level_values("sort_year") >= 1990)
              & (x.index.get_level_values("sort_year") <= 2025)] for x in (a, b))
    e = pd.concat([a, b], axis=1, keys=["conv", "adj"]).xs("ERICSSON", level="company").dropna()
    note("ericsson_conv_low_years", int((e.conv == "Low").sum()))
    note("ericsson_low_to_other", int(((e.conv == "Low") & (e.adj != "Low")).sum()))
    note("ericsson_conv_mid_years", int((e.conv == "Mid").sum()))
    note("ericsson_mid_to_high", int(((e.conv == "Mid") & (e.adj == "High")).sum()))
    note("ericsson_conv_high_years", int((e.conv == "High").sum()))

    for m in MARKETS:
        p = setup(m)
        px = p["sheets"]["return_index_monthly"].copy()
        px["month_id"] = px["year"] * 12 + px["month"]
        raw = h.monthly_returns(h.within(px, p["window"]))
        raw = raw[(raw["month_id"] >= START_ID) & (raw["month_id"] <= END_ID)]
        rev = h.drop_reversals(raw)
        d = raw.sort_values(["symbol", "month_id"]).copy()
        prev = d.groupby("symbol")["ret"].shift(1)
        adj = d.groupby("symbol")["month_id"].diff() == 1
        pair = adj & ((d["ret"] > h.REVERSAL_THRESHOLD) | (prev > h.REVERSAL_THRESHOLD)) \
            & ((1 + d["ret"]) * (1 + prev) - 1 < h.REVERSAL_RECOVERY)
        note(f"{m}_returns_raw", len(raw))
        note(f"{m}_reversal_pairs", int(pair.sum()))
        note(f"{m}_reversal_returns_removed", len(raw) - len(rev))
        note(f"{m}_returns_before_cap", len(rev))
        note(f"{m}_cap_removed", len(rev) - len(h.cap_returns(rev)))

    for m in MARKETS:
        p = setup(m)
        s, master = p["sheets"], p["master"]
        be, rd = s["book_equity_annual"], s["rd_annual"]
        sortable = set(be.loc[(be["book_equity"] > 0) & be["symbol"].isin(master["symbol"]), "symbol"])
        rds = set(rd.loc[(rd["rd_expense"] > 0) & rd["symbol"].isin(sortable), "symbol"])
        ind = master[master["symbol"].isin(rds)]["sector"].map(ICB).value_counts(normalize=True)
        note(f"{m}_rd_industries_pct", (ind * 100).round(1).head(5).to_dict())
        full, w = p["full"], p["window"]
        last = w["last_alive"]
        inwin = set(last[(last >= START_ID) & (last <= END_ID)].index)
        dead = full[(full["activity"].astype(str).str.title() == "Dead")
                    & full["symbol"].isin(inwin)]
        got = h.delisted(full, w)
        withheld = dead[~dead["symbol"].isin(got)]
        note(f"{m}_dead_lines", len(dead))
        note(f"{m}_delisting_withheld", len(withheld))
        note(f"{m}_withheld_1993", int(withheld["name"].astype(str).str.contains("04/01/93").sum()))

    fy = pd.read_csv(f"{OUT}/firms_per_year.csv").set_index("formation_year")
    for c in fy:
        note(f"firms_peak_{c}", [int(fy[c].idxmax()), int(fy[c].max())])
        note(f"firms_first_{c}", [int(fy[c].first_valid_index()), int(fy[c].dropna().iloc[0])])
    rb.set_market("OSLO")
    p = rb.prepared("OSLO", {})
    plain, _, _ = rb.firms(p, "goodwill")
    new = set(plain.loc[plain.sort_year == 2023, "company"]) - set(plain.loc[plain.sort_year == 2022, "company"])
    comp = p["full"].drop_duplicates("symbol").set_index("symbol")["company"]
    first = p["window"]["first_alive"]
    first_c = first.groupby(comp.reindex(first.index)).min()
    yrs = ((first_c.reindex(sorted(new)) - 1) // 12)
    note("oslo_new_2023", len(new))
    note("oslo_new_2023_listed_2020_21", int(yrs.isin([2020, 2021]).sum()))

    def _rob(m, spec):
        d = pd.read_csv(f"../03_results/robustness/{m}_{spec}_hml.csv", comment="#")
        return clip(d.set_index(pd.PeriodIndex(d.iloc[:, 0].astype(str), freq="M")).iloc[:, 1].dropna())
    for m in MARKETS:
        j = pd.concat({"dec": _rob(m, "baseline"), "june": _rob(m, "june"),
                       "umd": ct.load(m)["UMD"]}, axis=1).dropna()
        note(f"{m}_corr_hml_dec_umd", float(j["dec"].corr(j["umd"])))
        note(f"{m}_corr_hml_june_umd", float(j["june"].corr(j["umd"])))
        note(f"{m}_umd_mean_pct", float(j["umd"].mean() * 1200))

    rows = []
    for m in ["oslo", "stockholm", "copenhagen"]:
        c = ct.load(m)
        htag, itag = ct.PAIRS["goodwill"]
        d = pd.concat([pd.concat({"HML": series(m, htag), "iHML": series(m, itag)}, axis=1),
                       c[["MKT_RF", "SMB", "SMB5", "UMD", "RMW", "CMA"]]], axis=1).dropna()
        mu = d.mean() * 1200
        regs = ["MKT_RF", "SMB", "HML", "UMD"]
        b, _, _, _ = ct.nw_ols(d["iHML"].values, d[regs].values)
        r = {"market": LABEL[m], "mean_ihml": mu["iHML"], "mean_hml": mu["HML"],
             "beta_hml": b[3], "alpha": b[0] * 1200}
        for k, reg in enumerate(regs):
            r[f"mean_{reg}"] = mu[reg]
            r[f"contrib_{reg}"] = -b[k + 1] * mu[reg]
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT}/controls_decomposition.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1:] or ["results", "pooled", "concentration", "data", "extras", "appendix"]
    for w in what:
        {"results": results, "pooled": pooled, "concentration": concentration, "data": data,
         "extras": extras, "appendix": appendix}[w]()
    path = f"{OUT}/numbers.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(NUMBERS)
    json.dump(old, open(path, "w"), indent=2, default=str)
