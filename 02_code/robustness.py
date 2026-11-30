"""
Robustness specifications, reporter sub-samples and the firm and industry
decomposition.

    python robustness.py grid MARKET [SPEC ...]
    python robustness.py incidence MARKET
    python robustness.py shares MARKET

Writes ../03_results/robustness/.
"""
import io
import os
import sys
import json
import contextlib
import numpy as np
import pandas as pd

import hml as h

OUT = "../03_results/robustness"
REPORT = "../03_results/report"
LABEL = {"OSLO": "Norway", "STOCKHOLM": "Sweden", "COPENHAGEN": "Denmark"}
KEYS = ["sort_year", "company"]
IFRS_START = pd.Period("2006-07", freq="M")
from window import clip, clip_years, clip_dates
COVERAGE_THRESHOLD = 0.50

BASE = {k: getattr(h, k) for k in
        ["BM_MARKET_EQUITY", "DELTA_RD", "DELTA_SGA", "SGA_SHARE", "SGA_INCLUDES_RD",
         "MIN_FIRMS", "EXCLUDED_SECTORS", "DELISTING_RETURN"]}

SPECS = [
    ("baseline",        "Baseline",                                   {}, True),
    ("june",            "Market equity dated June $t$",               {"BM_MARKET_EQUITY": "june"}, True),
    ("delta_rd_010",    "$\\delta_R = 0.10$",                         {"DELTA_RD": 0.10}, False),
    ("delta_rd_030",    "$\\delta_R = 0.30$",                         {"DELTA_RD": 0.30}, False),
    ("delta_o_015",     "$\\delta_O = 0.15$",                         {"DELTA_SGA": 0.15}, False),
    ("delta_o_025",     "$\\delta_O = 0.25$",                         {"DELTA_SGA": 0.25}, False),
    ("theta_020",       "$\\theta = 0.20$",                           {"SGA_SHARE": 0.20}, False),
    ("theta_050",       "$\\theta = 0.50$",                           {"SGA_SHARE": 0.50}, False),
    ("sga_gross",       "SG\\&A not net of R\\&D",                    {"SGA_INCLUDES_RD": False}, False),
    ("k_only",          "Knowledge capital only",                     {"_IC": "knowledge"}, False),
    ("o_only",          "Organisational capital only",                {"_IC": "organisational"}, False),
    ("ekp_stock",       "All of SG\\&A, no knowledge capital",          {"_IC": "ekp", "SGA_SHARE": 1.0}, False),
    ("gdwl_only",       "Goodwill deducted, no capital added",        {"_IC": "none"}, False),
    ("min10",           "Ten firms per leg",                          {"MIN_FIRMS": 10}, True),
    ("big_breakpoints", "Breakpoints from big firms",                 {"_BREAKPOINTS": "big"}, True),
    ("financials",      "Financial firms included",                   {"EXCLUDED_SECTORS": set()}, True),
    ("firm_weights",    "Whole-firm portfolio weights",               {"_WEIGHTS": "firm"}, True),
    ("delist_0",        "Delisting return 0\\%",                      {"DELISTING_RETURN": 0.0}, True),
    ("delist_100",      "Delisting return $-100$\\%",                 {"DELISTING_RETURN": -1.0}, True),
    ("ex_ericsson",     "Excluding Ericsson",                         {"_EXCLUDE": ["ERICSSON"]}, True),
]
EXTRA = [
    ("rd_ever",    "Firms with R\\&D reported to date",         {"_REPORTERS": "rd_ever"}, True),
    ("rd_current", "Firms reporting R\\&D in year $t-1$",      {"_REPORTERS": "rd_current"}, True),
    ("sga_ever",   "Firms with SG\\&A reported to date",        {"_REPORTERS": "sga_ever"}, True),
    ("rd_sga",     "Firms with both reported to date",         {"_REPORTERS": "both_ever"}, True),
]
SPEC = {s[0]: s for s in SPECS + EXTRA}


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **kw)


def t_nw(x, lags=6):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def set_market(market):
    h.MARKET = market
    h.DATA = f"../01_data/{market}_core_raw_data.xlsx"
    h.BM_SOURCE, h.ADD_INTANGIBLE, h.MATCH_DEDUCTION = "book_equity", False, None


def apply(settings):
    for k, v in BASE.items():
        setattr(h, k, v)
    for k, v in settings.items():
        if not k.startswith("_"):
            setattr(h, k, v)


_prep = {}


def prepared(market, settings):
    """Cache prepare() on the settings it depends on."""
    key = (market, h.BM_MARKET_EQUITY, h.DELISTING_RETURN, len(h.EXCLUDED_SECTORS),
           tuple(settings.get("_EXCLUDE", [])))
    if key not in _prep:
        p = quiet(h.prepare)
        excl = settings.get("_EXCLUDE")
        if excl:
            p["master"] = p["master"][~p["master"]["company"].isin(excl)]
            p["june_cap"] = p["june_cap"][p["june_cap"]["symbol"].isin(set(p["master"]["symbol"]))]
        _prep[key] = p
    return _prep[key]


def assign_big(firm):
    """2x3 sort with B/M breakpoints from big firms only (the NYSE analogue)."""
    firm = firm[(firm["size"] > 0) & (firm["bm"] > 0)].copy()
    med = firm.groupby("sort_year")["size"].transform("median")
    firm["size_group"] = np.where(firm["size"] <= med, "Small", "Big")
    cuts = (firm[firm["size_group"] == "Big"].groupby("sort_year")["bm"]
            .quantile([h.BM_LOW, h.BM_HI]).unstack())
    cuts.columns = ["p30", "p70"]
    firm = firm.join(cuts, on="sort_year")
    firm["value_group"] = np.select([firm["bm"] <= firm["p30"], firm["bm"] <= firm["p70"]],
                                    ["Low", "Mid"], default="High")
    return firm[["sort_year", "company", "size_group", "value_group"]]


def ic_sheets(sheets, mode):
    """The sheets hml.intangible_capital() should see for a component variant."""
    if mode is None:
        return sheets
    s = dict(sheets)
    if mode == "knowledge":
        s.pop("sga_annual", None)
    elif mode == "organisational":
        k = ["symbol", "fiscal_year"]
        f = sheets["sga_annual"][k + ["sga_expense"]].dropna()
        f = f.merge(sheets["rd_annual"][k + ["rd_expense"]], on=k, how="left")
        f["sga_expense"] = (f["sga_expense"] - f["rd_expense"].fillna(0.0)).clip(lower=0.0)
        s["sga_annual"] = f.drop(columns="rd_expense")
        s.pop("rd_annual", None)
    elif mode == "ekp":
        s.pop("rd_annual", None)
    else:
        raise ValueError(mode)
    return s


def firms(p, deduction, ic=None):
    """Plain and adjusted firm-level B/M, as hml.build() forms them."""
    sheets, master, june_cap = p["sheets"], p["master"], p["june_cap"]
    raw = sheets["book_equity_annual"]

    def firm_from(r):
        be = r.assign(sort_year=lambda d: d["fiscal_year"] + 1)
        return h.bm_from_book_equity(be, june_cap, master, p["dec_cap"], size_cap=p["june_all"])

    plain = firm_from(raw)
    if ic == "none":
        col = {"goodwill": ("goodwill_annual", "goodwill"),
               "intangible_assets": ("intangible_assets_annual", "intangible_assets")}[deduction]
        g = sheets[col[0]][["symbol", "fiscal_year", col[1]]].dropna()
        a = raw.merge(g, on=["symbol", "fiscal_year"], how="left")
        a["book_equity"] = a["book_equity"] - a[col[1]].clip(lower=0.0).fillna(0.0)
        adj = firm_from(a[a["book_equity"] > 0].drop(columns=col[1]))
    else:
        adj = firm_from(quiet(h.add_intangible, raw, ic_sheets(sheets, ic), deduction))
    common = plain[KEYS].merge(adj[KEYS], on=KEYS)
    return plain, plain.merge(common, on=KEYS), adj.merge(common, on=KEYS)


def reporters(p, mode):
    """(sort_year, company) pairs whose firm reports R&D and/or SG&A."""
    s, master = p["sheets"], p["master"][["symbol", "company"]].drop_duplicates()

    def pairs(sheet, col, current):
        d = s[sheet][["symbol", "fiscal_year", col]].dropna()
        d = d[d[col] > 0].merge(master, on="symbol")
        d = d.assign(sort_year=d["fiscal_year"] + 1)[KEYS].drop_duplicates()
        if current:
            return d
        first = d.groupby("company")["sort_year"].min().rename("first").reset_index()
        yrs = pd.DataFrame({"sort_year": range(int(d["sort_year"].min()), int(d["sort_year"].max()) + 40)})
        out = first.merge(yrs, how="cross")
        return out[out["sort_year"] >= out["first"]][KEYS]

    rd = lambda c: pairs("rd_annual", "rd_expense", c)
    sg = lambda c: pairs("sga_annual", "sga_expense", c)
    if mode == "rd_ever":
        return rd(False)
    if mode == "rd_current":
        return rd(True)
    if mode == "sga_ever":
        return sg(False)
    return rd(False).merge(sg(False), on=KEYS)


def reporter_shares(market):
    """Firm-years in each reporter sub-sample, against the matched sort."""
    set_market(market)
    apply({})
    p = prepared(market, {})
    _, matched, _ = firms(p, "goodwill", None)
    matched = clip_years(matched[KEYS].drop_duplicates())
    rows = [{"spec": "all", "firm_years": len(matched), "share": 1.0}]
    for name, _, settings, _ in EXTRA:
        n = len(matched.merge(reporters(p, settings["_REPORTERS"]), on=KEYS))
        rows.append({"spec": name, "firm_years": n, "share": n / len(matched)})
    pd.DataFrame(rows).to_csv(f"{OUT}/{market.lower()}_reporter_shares.csv", index=False)
    print(market, pd.DataFrame(rows).round(3).to_string(index=False))


def three_series(p, settings):
    assign = assign_big if settings.get("_BREAKPOINTS") == "big" else h.assign_portfolios
    plain, matched, adj = firms(p, "goodwill", settings.get("_IC"))
    if settings.get("_REPORTERS"):
        keep = reporters(p, settings["_REPORTERS"])
        plain, matched, adj = [f.merge(keep, on=KEYS) for f in (plain, matched, adj)]
    mc = p["marketcap"]
    if settings.get("_WEIGHTS") == "firm":
        mc = mc.merge(p["master"][["symbol", "company"]], on="symbol")
        mc["market_value"] = mc.groupby(["company", "month_id"])["market_value"].transform("sum")
        mc = mc.drop(columns="company")
    out = {}
    for name, firm in [("hml", plain), ("hml_matched", matched), ("ihml", adj)]:
        out[name] = h.compute_hml(p["returns"], mc, assign(firm),
                                  p["june_cap"], p["master"])
    return out, adj


def write(s, path, settings):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        for k, v in settings.items():
            fh.write(f"# {k}: {v}\n")
        s.rename("ret").to_csv(fh)


def read(path):
    d = pd.read_csv(path, comment="#")
    return clip(d.set_index(pd.PeriodIndex(d.iloc[:, 0].astype(str), freq="M")).iloc[:, 1].dropna())


def grid(market, names=None):
    os.makedirs(OUT, exist_ok=True)
    set_market(market)
    for name, _, settings, _ in SPECS + EXTRA:
        if names and name not in names:
            continue
        if name == "ex_ericsson" and market != "STOCKHOLM":
            continue
        apply(settings)
        p = prepared(market, settings)
        series, adj = three_series(p, settings)
        stamp = {"market": market, "spec": name,
                 "settings": json.dumps({k: (sorted(v) if isinstance(v, set) else v)
                                         for k, v in settings.items()})}
        for k, s in series.items():
            write(s, f"{OUT}/{market.lower()}_{name}_{k}.csv", stamp)
        j = pd.concat(series, axis=1)
        d = (j["ihml"] - j["hml_matched"]).dropna()
        print(f"{market:10s} {name:16s} HML {series['hml'].mean()*1200:6.2f} "
              f"({t_nw(series['hml']):5.2f})  Delta {d.mean()*1200:6.2f} ({t_nw(d):5.2f})  "
              f"n={len(d)}", flush=True)
        if name == "baseline":
            coverage(market, p, adj)
    apply({})


def coverage(market, p, adj):
    """Share of firms in the adjusted sort that report SG&A for fiscal year t-1."""
    s, master = p["sheets"], p["master"]
    sga = s["sga_annual"][["symbol", "fiscal_year", "sga_expense"]].dropna()
    sga = sga.merge(master[["symbol", "company"]], on="symbol")
    rep = sga.assign(sort_year=sga["fiscal_year"] + 1)[KEYS].drop_duplicates()
    f = clip_years(adj[KEYS].drop_duplicates()).merge(rep.assign(has=1), on=KEYS, how="left")
    cov = f.groupby("sort_year")["has"].apply(lambda x: x.notna().mean()).rename("sga_share")
    cov.to_csv(f"{OUT}/{market.lower()}_coverage.csv")


def contributions(p, firm):
    """Firm-month contributions to the factor. They sum to compute_hml()."""
    port = h.assign_portfolios(firm)
    lines = (p["june_cap"].merge(p["master"][["symbol", "company"]], on="symbol")
             .merge(port, on=KEYS))
    w = p["marketcap"].rename(columns={"market_value": "weight"}).copy()
    w["month_id"] += 1
    panel = p["returns"].merge(w[["symbol", "month_id", "weight"]], on=["symbol", "month_id"])
    panel["sort_year"] = np.where(panel["month"] >= 7, panel["year"], panel["year"] - 1)
    panel = panel.merge(lines[["sort_year", "symbol", "company", "size_group", "value_group"]],
                        on=["sort_year", "symbol"])
    panel = panel[panel["weight"] > 0]
    panel["leg"] = panel["size_group"] + panel["value_group"]
    panel["date"] = pd.PeriodIndex.from_fields(year=panel["year"], month=panel["month"], freq="M")
    panel["share"] = panel["weight"] / panel.groupby(["date", "leg"])["weight"].transform("sum")
    sign = panel["value_group"].map({"High": 0.5, "Low": -0.5, "Mid": 0.0})
    panel["c"] = sign * panel["share"] * panel["ret"]
    n = panel.groupby(["date", "leg"])["symbol"].nunique().unstack()
    ok = (n[["SmallHigh", "BigHigh", "SmallLow", "BigLow"]] >= h.MIN_FIRMS).all(axis=1)
    panel = panel[panel["date"].isin(ok[ok].index)]
    return panel.groupby(["date", "company"], as_index=False)["c"].sum()


def incidence(market):
    from report_numbers import ICB
    os.makedirs(OUT, exist_ok=True)
    set_market(market)
    apply({})
    p = prepared(market, {})
    s, master = p["sheets"], p["master"]
    extra = f"../01_data/{market}_extra.xlsx"
    if "total_assets_annual" not in s and os.path.exists(extra):
        s["total_assets_annual"] = h.normalise_symbols(
            {"x": pd.read_excel(extra, sheet_name="total_assets_annual")})["x"]

    _, _, adj_none = firms(p, "none")
    _, _, adj_all = firms(p, "intangible_assets")
    c_none, c_all = contributions(p, adj_none), contributions(p, adj_all)

    for c, tag in [(c_none, "ibook_equity_dnone"), (c_all, "ibook_equity_dall")]:
        ref = read(f"../03_results/sweep/hml_{market.lower()}_{tag}_monthly.csv")
        mine = c.groupby("date")["c"].sum()
        gap = (mine - ref).abs().max()
        assert gap < 1e-10, (tag, gap)
    c_none, c_all = clip_dates(c_none), clip_dates(c_all)
    adj_all = clip_years(adj_all)

    dates = sorted(set(c_none["date"]) & set(c_all["date"]))
    d = (c_none.set_index(["date", "company"])["c"]
         .sub(c_all.set_index(["date", "company"])["c"], fill_value=0).rename("diff").reset_index())
    d = d[d["date"].isin(dates)]
    comp_ind = master.drop_duplicates("company").set_index("company")["sector"].map(ICB)
    d["ind"] = d["company"].map(comp_ind).fillna("Unclassified")
    monthly = d.groupby(["date", "ind"])["diff"].sum().unstack(fill_value=0)
    monthly = monthly.reindex(dates, fill_value=0)

    def firm_annual(sheet, col):
        x = s[sheet][["symbol", "fiscal_year", col]].copy()
        x = x.merge(master[["symbol", "company"]], on="symbol")
        return x.groupby(["company", "fiscal_year"], as_index=False)[col].max()

    acc = (firm_annual("total_assets_annual", "total_assets")
           .merge(firm_annual("intangible_assets_annual", "intangible_assets"),
                  on=["company", "fiscal_year"], how="left")
           .merge(firm_annual("goodwill_annual", "goodwill"),
                  on=["company", "fiscal_year"], how="left"))
    acc[["intangible_assets", "goodwill"]] = acc[["intangible_assets", "goodwill"]].clip(lower=0).fillna(0)
    acc["capitalised"] = (acc["intangible_assets"] - acc["goodwill"]).clip(lower=0)
    acc["sort_year"] = acc["fiscal_year"] + 1
    sample = adj_all[KEYS + ["size"]].merge(acc, on=KEYS, how="left")
    sample["ind"] = sample["company"].map(comp_ind).fillna("Unclassified")
    ifrs = sample[(sample["fiscal_year"] >= 2005) & (sample["total_assets"] > 0)]
    ratio = ifrs.groupby("ind").apply(lambda x: x["capitalised"].sum() / x["total_assets"].sum())
    market_ratio = ifrs["capitalised"].sum() / ifrs["total_assets"].sum()
    v = sample.groupby(["sort_year", "ind"])["size"].sum().unstack(fill_value=0)
    cap_share = v.div(v.sum(1), axis=0).mean()

    pre = [x for x in dates if x < IFRS_START]
    post = [x for x in dates if x >= IFRS_START]
    rows = []
    for ind in monthly.columns:
        m = monthly[ind]
        rows.append({"market": LABEL[market], "industry": ind,
                     "cap_share_pct": cap_share.get(ind, 0) * 100,
                     "capitalised_to_assets_pct": ratio.get(ind, np.nan) * 100,
                     "high_cap": bool(ratio.get(ind, 0) > market_ratio),
                     "contribution_pp": m.mean() * 1200, "t_nw": t_nw(m),
                     "pre_ifrs_pp": m.loc[pre].mean() * 1200, "post_ifrs_pp": m.loc[post].mean() * 1200})
    out = pd.DataFrame(rows)
    hi = monthly[[c for c in monthly.columns if out.set_index("industry").loc[c, "high_cap"]]].sum(1)
    tot = monthly.sum(1)
    summ = {"market": LABEL[market], "months": len(dates),
            "start": str(dates[0]), "end": str(dates[-1]),
            "market_capitalised_to_assets_pct": market_ratio * 100,
            "attenuation_pp": tot.mean() * 1200, "attenuation_t": t_nw(tot),
            "high_cap_pp": hi.mean() * 1200, "high_cap_t": t_nw(hi),
            "other_pp": (tot - hi).mean() * 1200, "other_t": t_nw(tot - hi),
            "high_cap_value_share_pct": out.loc[out.high_cap, "cap_share_pct"].sum(),
            "attenuation_pre_pp": tot.loc[pre].mean() * 1200, "attenuation_pre_t": t_nw(tot.loc[pre]),
            "attenuation_post_pp": tot.loc[post].mean() * 1200, "attenuation_post_t": t_nw(tot.loc[post]),
            "high_cap_post_pp": hi.loc[post].mean() * 1200, "high_cap_post_t": t_nw(hi.loc[post])}
    out.to_csv(f"{OUT}/{market.lower()}_incidence.csv", index=False)

    per = lambda x, n: x.groupby("company")["diff"].sum() / n * 1200
    fr = pd.DataFrame({"full_pp": per(d, len(dates)),
                       "pre_ifrs_pp": per(d[d["date"] < IFRS_START], len(pre)),
                       "post_ifrs_pp": per(d[d["date"] >= IFRS_START], len(post))}).fillna(0.0)
    fr["industry"] = comp_ind.reindex(fr.index).fillna("Unclassified")
    tot_f = ifrs.groupby("company")[["capitalised", "goodwill", "total_assets"]].sum()
    fr["capitalised_to_assets_pct"] = (tot_f["capitalised"] / tot_f["total_assets"] * 100).reindex(fr.index)
    fr["goodwill_to_assets_pct"] = (tot_f["goodwill"] / tot_f["total_assets"] * 100).reindex(fr.index)
    fr.insert(0, "market", LABEL[market])
    fr.sort_values("post_ifrs_pp", ascending=False).to_csv(
        f"{OUT}/{market.lower()}_incidence_firms.csv")
    with open(f"{OUT}/{market.lower()}_incidence_summary.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    print(out.round(2).to_string(index=False))
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ.items()}, indent=1))


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "grid":
        grid(args[0].upper(), args[1:] or None)
    elif what == "shares":
        reporter_shares(args[0].upper())
    elif what == "incidence":
        incidence(args[0].upper())
