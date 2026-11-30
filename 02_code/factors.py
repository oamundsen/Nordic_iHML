"""
Control factors: MKT, SMB, UMD, RMW and CMA.

    python factors.py [MARKET]

Writes ../03_results/controls/.
"""
import os
import sys
import numpy as np
import pandas as pd

import hml as h

OUT = "../03_results/controls"
MOM_WINDOW = 11
MOM_MIN_OBS = 11


def inputs(market):
    """Load one market through hml.prepare()."""
    h.MARKET = market
    h.DATA = f"../01_data/{market}_core_raw_data.xlsx"
    p = h.prepare()
    extra = f"../01_data/{market}_extra.xlsx"
    if os.path.exists(extra):
        p["sheets"].update(h.normalise_symbols(pd.read_excel(extra, sheet_name=None)))
    return dict(sheets=p["sheets"], full=p["full"], master=p["master"],
                ret=p["returns"], mc=p["marketcap"], june=p["june_cap"],
                june_all=p["june_all"], dec=p["dec_cap"])


def firm_size_june(d):
    """Whole-firm June market cap, summed across a company's live lines."""
    return (h._firm_size(d["june"], d["master"], d["june_all"])
              .rename(columns={"market_value": "size"}))


def sort_2x3(firm, char):
    """Size at the median, `char` at the 30th and 70th percentiles."""
    firm = firm[(firm["size"] > 0) & firm[char].notna()].copy()
    med = firm.groupby("sort_year")["size"].transform("median")
    firm["size_group"] = np.where(firm["size"] <= med, "Small", "Big")
    lo = firm.groupby("sort_year")[char].transform(lambda x: x.quantile(h.BM_LOW))
    hi = firm.groupby("sort_year")[char].transform(lambda x: x.quantile(h.BM_HI))
    firm["char_group"] = np.select([firm[char] <= lo, firm[char] <= hi],
                                   ["Low", "Mid"], default="High")
    return firm[["sort_year", "company", "size_group", "char_group"]]


def annual_legs(d, portfolios):
    """Six value-weighted leg returns for portfolios formed each June."""
    lines = (d["june"].merge(d["master"][["symbol", "company"]], on="symbol")
                      .merge(portfolios, on=["sort_year", "company"]))
    w = d["mc"].rename(columns={"market_value": "weight"})[["symbol", "month_id", "weight"]].copy()
    w["month_id"] += 1
    p = d["ret"].merge(w, on=["symbol", "month_id"])
    p["sort_year"] = np.where(p["month"] >= 7, p["year"], p["year"] - 1)
    p = p.merge(lines[["sort_year", "symbol", "size_group", "char_group"]],
                on=["sort_year", "symbol"])
    p = p[p["weight"] > 0]
    return _legs(p)


def _legs(p):
    p = p.copy()
    p["leg"] = p["size_group"] + p["char_group"]
    p["date"] = pd.PeriodIndex.from_fields(year=p["year"], month=p["month"], freq="M")
    share = p["weight"] / p.groupby(["date", "leg"])["weight"].transform("sum")
    p["c"] = share * p["ret"]
    legs = p.groupby(["date", "leg"])["c"].sum().unstack()
    n = p.groupby(["date", "leg"])["symbol"].nunique().unstack()
    return legs.where(n >= h.MIN_FIRMS)


def long_short(legs):
    """High minus low, and small minus big."""
    hl = 0.5 * (legs["SmallHigh"] + legs["BigHigh"]) - 0.5 * (legs["SmallLow"] + legs["BigLow"])
    smb = (legs[["SmallLow", "SmallMid", "SmallHigh"]].mean(axis=1, skipna=False)
           - legs[["BigLow", "BigMid", "BigHigh"]].mean(axis=1, skipna=False))
    return hl, smb


def market(d):
    """Value-weighted return on all common stock, financials included."""
    w = d["mc"].rename(columns={"market_value": "weight"})[["symbol", "month_id", "weight"]].copy()
    w["month_id"] += 1
    p = d["ret"].merge(w, on=["symbol", "month_id"])
    p = p[p["weight"] > 0]
    p["date"] = pd.PeriodIndex.from_fields(year=p["year"], month=p["month"], freq="M")
    p["c"] = p["ret"] * p["weight"] / p.groupby("date")["weight"].transform("sum")
    return p.groupby("date")["c"].sum().rename("MKT")


def smb_bm(d):
    """SMB from the book-to-market sort."""
    s, june, master = d["sheets"], d["june"], d["master"]
    be = s["book_equity_annual"].assign(sort_year=lambda x: x["fiscal_year"] + 1)
    firm = h.bm_from_book_equity(be, june, master, d["dec"], size_cap=d["june_all"])
    legs = annual_legs(d, sort_2x3(firm, "bm"))
    hml, smb = long_short(legs)
    return smb.rename("SMB"), hml.rename("HML_check")


def momentum(d):
    """UMD from a monthly 2x3 sort on size and the return from t-12 to t-2."""
    ret, mc, master, june = d["ret"], d["mc"], d["master"], d["june"]

    R = ret.pivot_table(index="month_id", columns="symbol", values="ret")
    R = R.reindex(range(R.index.min(), R.index.max() + 1))
    past = np.log1p(R).shift(2).rolling(MOM_WINDOW, min_periods=MOM_MIN_OBS).sum()
    past = np.expm1(past)

    MV = mc.pivot_table(index="month_id", columns="symbol", values="market_value")
    MV = MV.reindex(R.index)
    comp = master.set_index("symbol")["company"]
    cols = [c for c in MV.columns if c in comp.index]
    firm_mv = MV[cols].T.groupby(comp.reindex(cols)).sum(min_count=1).T

    long = (past.stack().rename("past").reset_index())
    long["w"] = MV.shift(1).stack().reindex(pd.MultiIndex.from_frame(long[["month_id", "symbol"]])).values
    long["ret"] = R.stack().reindex(pd.MultiIndex.from_frame(long[["month_id", "symbol"]])).values
    long["company"] = long["symbol"].map(comp)
    long = long.dropna(subset=["company"])
    fm = firm_mv.shift(1).stack().rename("size").reset_index()
    fm.columns = ["month_id", "company", "size"]
    long = long.merge(fm, on=["month_id", "company"], how="left")

    long["year"] = (long["month_id"] - 1) // 12
    long["month"] = (long["month_id"] - 1) % 12 + 1
    long["sort_year"] = np.where(long["month"] >= 7, long["year"], long["year"] - 1)
    long = long.merge(june[["sort_year", "symbol"]], on=["sort_year", "symbol"])
    long = long[(long["size"] > 0) & (long["w"] > 0) & long["past"].notna()]

    g = long.groupby("month_id")
    med = g["size"].transform("median")
    lo = g["past"].transform(lambda x: x.quantile(h.BM_LOW))
    hi = g["past"].transform(lambda x: x.quantile(h.BM_HI))
    long["size_group"] = np.where(long["size"] <= med, "Small", "Big")
    long["char_group"] = np.select([long["past"] <= lo, long["past"] <= hi],
                                   ["Low", "Mid"], default="High")
    long = long.dropna(subset=["ret"]).rename(columns={"w": "weight"})
    umd, _ = long_short(_legs(long))
    return umd.rename("UMD")


FF5_SHEETS = {"revenue_annual": "revenue", "cogs_annual": "cogs",
              "interest_annual": "interest", "total_assets_annual": "total_assets"}


def has_ff5_inputs(s):
    return all(k in s for k in FF5_SHEETS)


def _firm_annual(s, master, sheet, col):
    x = s[sheet][["symbol", "fiscal_year", col]].copy()
    x["symbol"] = x["symbol"].astype(str)
    x = x.merge(master[["symbol", "company"]], on="symbol")
    return x.groupby(["company", "fiscal_year"], as_index=False)[col].max()


def profitability_investment(d):
    """RMW, CMA and the three-sort SMB of Fama-French (2015)."""
    s, master = d["sheets"], d["master"]
    keys = ["company", "fiscal_year"]
    acc = _firm_annual(s, master, "revenue_annual", "revenue")
    for sheet, col in [("cogs_annual", "cogs"), ("sga_annual", "sga_expense"),
                       ("interest_annual", "interest"), ("book_equity_annual", "book_equity")]:
        acc = acc.merge(_firm_annual(s, master, sheet, col), on=keys, how="left")
    costs = acc[["cogs", "sga_expense", "interest"]]
    ok = acc["revenue"].notna() & costs.notna().any(axis=1) & (acc["book_equity"] > 0)
    acc = acc[ok].copy()
    acc["op"] = (acc["revenue"] - costs.loc[acc.index].fillna(0).sum(axis=1)) / acc["book_equity"]

    at = _firm_annual(s, master, "total_assets_annual", "total_assets").sort_values(keys)
    at["prev"] = at.groupby("company")["total_assets"].shift(1)
    at["prev_year"] = at.groupby("company")["fiscal_year"].shift(1)
    at = at[(at["prev_year"] == at["fiscal_year"] - 1) & (at["prev"] > 0)]
    at["inv"] = at["total_assets"] / at["prev"] - 1

    size = firm_size_june(d)
    out = {}
    for name, frame, col in [("op", acc, "op"), ("inv", at, "inv")]:
        f = frame[["company", "fiscal_year", col]].assign(sort_year=lambda x: x["fiscal_year"] + 1)
        f = f.merge(size, on=["sort_year", "company"])
        legs = annual_legs(d, sort_2x3(f, col))
        hl, smb = long_short(legs)
        out[name] = (hl, smb)

    rmw = out["op"][0].rename("RMW")
    cma = (-out["inv"][0]).rename("CMA")
    return rmw, cma, out["op"][1], out["inv"][1]


def build_market(mk):
    d = inputs(mk)
    mkt = market(d)
    smb, hml_check = smb_bm(d)
    umd = momentum(d)
    cols = [mkt, smb, umd, hml_check]
    if has_ff5_inputs(d["sheets"]):
        rmw, cma, smb_op, smb_inv = profitability_investment(d)
        smb5 = pd.concat([smb, smb_op, smb_inv], axis=1).mean(axis=1, skipna=False).rename("SMB5")
        cols += [rmw, cma, smb5]
    else:
        print(f"  {mk}: FF5 inputs not yet in the workbook, RMW and CMA skipped")
    df = pd.concat(cols, axis=1).sort_index()
    df.index.name = "date"
    return df


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    markets = [a.upper() for a in sys.argv[1:]] or ["OSLO", "STOCKHOLM", "COPENHAGEN"]
    for m in markets:
        df = build_market(m)
        df.to_csv(f"{OUT}/controls_{m.lower()}.csv")
        print(f"{m}: {df.index.min()} to {df.index.max()}")
        print((df.describe().T[["count", "mean", "std"]]
                 .assign(ann_mean=lambda x: x["mean"] * 12,
                         ann_sd=lambda x: x["std"] * np.sqrt(12))
                 [["count", "ann_mean", "ann_sd"]].round(4)).to_string())
