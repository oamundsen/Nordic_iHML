"""
HML and iHML for one market: data cleaning, intangible capital,
book-to-market and the 2x3 sort. The other scripts import it.
"""

import os
import pickle
import re

import numpy as np
import pandas as pd

MARKET        = "OSLO"        #OSLO, STOCKHOLM or COPENHAGEN
DATA          = f"../01_data/{MARKET}_core_raw_data.xlsx"
BM_SOURCE     = "ptbv"        #ptbv, book_equity or ff_book_equity

BM_MARKET_EQUITY = "december"  #market equity in B/M: december (t-1) or june (t)

ADD_INTANGIBLE = False          #True adds intangible capital to book equity (iHML)
DELTA_RD   = 0.15               #depreciation of knowledge capital
DELTA_SGA  = 0.20               #depreciation of organisational capital
SGA_SHARE  = 0.30               #share of SG&A treated as investment
INIT_GROWTH = 0.10              #growth rate for the initial stock

SGA_INCLUDES_RD = True          #subtract R&D from SG&A

INTANGIBLE_DEDUCTION = "intangible_assets"   #none, goodwill or intangible_assets

MIN_FIRMS     = 3               #fewer firms in a leg -> month missing
BM_LOW, BM_HI = 0.30, 0.70
MAX_RETURN    = 5.0             #drop monthly returns above 500%

REVERSAL_THRESHOLD = 3.0        #a return above 300%...
REVERSAL_RECOVERY  = 0.5        #...reversed the next month is dropped

PRIMARY_LINE_ONLY = True        #keep one listed line per company

MIN_LISTING_MONTHS = 24         #months in the data before a firm enters a sort

DELISTING_RETURN = -0.30        #final return of a delisted security

EXCLUDED_SECTORS = {            #financial firms
    "Banks",
    "Life Insurance",
    "Non-life Insurance",
    "Real Estate Investment and Services",
    "Investment Banking and Brokerage Services",
    "Finance and Credit Services",
    "Open End and Miscellaneous Investment Vehicles",
    "Real Estate Investment Trusts",
}

MATCH_DEDUCTION = None          #restrict HML to the firms in iHML (matched pair)


def monthly_returns(px):
    """Percent change in the index between adjacent months only."""
    px = px.sort_values(["symbol", "month_id"]).copy()

    changed = px["return_index"] != px.groupby("symbol")["return_index"].shift(1)
    last_change = px["month_id"].where(changed).groupby(px["symbol"]).transform("max")
    px = px[px["month_id"] <= last_change]

    prev_value = px.groupby("symbol")["return_index"].shift(1)
    prev_month = px.groupby("symbol")["month_id"].shift(1)
    adjacent = (px["month_id"] - prev_month == 1) & (prev_value > 0) & (px["return_index"] > 0)

    px["ret"] = np.where(adjacent, px["return_index"] / prev_value - 1, np.nan)
    return px.dropna(subset=["ret"])[["symbol", "year", "month", "month_id", "ret"]]


def cap_returns(returns):
    """Drop any monthly return above MAX_RETURN in absolute value."""
    return returns[returns["ret"].abs() <= MAX_RETURN]


def drop_reversals(returns):
    """Remove a large return together with the month that reverses it."""
    d = returns.sort_values(["symbol", "month_id"]).copy()
    prev = d.groupby("symbol")["ret"].shift(1)
    adjacent = d.groupby("symbol")["month_id"].diff() == 1

    spike = (d["ret"] > REVERSAL_THRESHOLD) | (prev > REVERSAL_THRESHOLD)
    reversed_ = (1 + d["ret"]) * (1 + prev) - 1 < REVERSAL_RECOVERY
    bad = adjacent & spike & reversed_

    same_symbol_next = d["symbol"] == d["symbol"].shift(-1)
    drop = bad | (bad.shift(-1).astype("boolean").fillna(False).astype(bool) & same_symbol_next)
    return d[~drop]


def add_delisting_returns(returns, dead_symbols):
    """Give each delisted security one final month at DELISTING_RETURN."""
    if DELISTING_RETURN is None:
        return returns

    final = returns.sort_values("month_id").groupby("symbol").tail(1)
    final = final[final["symbol"].isin(dead_symbols)].copy()
    final["month_id"] += 1
    final["year"] = (final["month_id"] - 1) // 12
    final["month"] = (final["month_id"] - 1) % 12 + 1
    final["ret"] = DELISTING_RETURN
    return pd.concat([returns, final], ignore_index=True)


def bm_from_book_equity(book_equity, june_cap, master, dec_cap=None, scale=1000,
                        size_cap=None):
    """Book-to-market per company, not per listed line."""
    firm_cap = _firm_size(june_cap, master, size_cap)

    be = book_equity.merge(master[["symbol", "company"]], on="symbol")
    be = be[be["book_equity"] > 0]
    firm_be = be.groupby(["sort_year", "company"], as_index=False)["book_equity"].max()

    firm = firm_cap.merge(firm_be, on=["sort_year", "company"])

    if dec_cap is None:
        firm["bm"] = firm["book_equity"] / scale / firm["market_value"]
    else:
        dec = dec_cap.merge(master[["symbol", "company"]], on="symbol")
        firm_dec = dec.groupby(["sort_year", "company"], as_index=False)["me_dec"].sum()
        firm = firm.merge(firm_dec, on=["sort_year", "company"])
        firm["bm"] = firm["book_equity"] / scale / firm["me_dec"]

    return firm.rename(columns={"market_value": "size"})[["sort_year", "company", "size", "bm"]]


def ff_book_equity(sheets):
    """Fama-French book equity from its Worldscope components."""
    missing = [s for s in ("shareholders_equity_annual",) if s not in sheets]
    if missing:
        raise SystemExit(
            "BM_SOURCE='ff_book_equity' needs WC03995 (and ideally WC03263, "
            f"WC03451) in {DATA}, but {missing[0]} is not there.\n"
            "Run pull_missing.py first to add them.")

    be = sheets["shareholders_equity_annual"][
        ["symbol", "fiscal_year", "shareholders_equity"]].copy()

    for sheet, col in (("deferred_taxes_annual", "deferred_taxes"),
                       ("preferred_stock_annual", "preferred_stock")):
        if sheet in sheets:
            be = be.merge(sheets[sheet][["symbol", "fiscal_year", col]],
                          on=["symbol", "fiscal_year"], how="left")
        else:
            print(f"  note: {sheet} absent, treating {col} as zero throughout")
            be[col] = 0.0
        be[col] = be[col].fillna(0.0)

    common = sheets["book_equity_annual"][["symbol", "fiscal_year", "book_equity"]]
    be = be.merge(common, on=["symbol", "fiscal_year"], how="outer")
    for col in ("deferred_taxes", "preferred_stock"):
        be[col] = be[col].fillna(0.0)
    filled = be["shareholders_equity"].isna() & be["book_equity"].notna()
    equity = be["shareholders_equity"].fillna(be["book_equity"])

    be["book_equity"] = equity + be["deferred_taxes"] - be["preferred_stock"]
    be = be.dropna(subset=["book_equity"])

    print(f"  FF book equity: {len(be):,} firm-years "
          f"({filled.sum():,} using WC03501 as the equity fallback, "
          f"{(be['deferred_taxes'] != 0).sum():,} with deferred taxes, "
          f"{(be['preferred_stock'] != 0).sum():,} with preferred stock)")
    return be[["symbol", "fiscal_year", "book_equity"]]


def perpetual_inventory(flows, value, delta):
    """Accumulate an annual expense into a capital stock."""
    out = []
    for sym, g in flows.sort_values(["symbol", "fiscal_year"]).groupby("symbol"):
        years = range(int(g["fiscal_year"].min()), int(g["fiscal_year"].max()) + 1)
        spend = dict(zip(g["fiscal_year"].astype(int), g[value]))
        k = None
        for y in years:
            f = spend.get(y, 0.0)
            k = f / (INIT_GROWTH + delta) if k is None else (1 - delta) * k + f
            out.append((sym, y, k))
    return pd.DataFrame(out, columns=["symbol", "fiscal_year", "stock"])


def intangible_capital(sheets):
    """Intangible capital: knowledge capital from R&D plus organisational capital from SG&A."""
    parts = []
    for sheet, col, delta, share, label in (
            ("rd_annual",  "rd_expense",  DELTA_RD,  1.0,       "knowledge"),
            ("sga_annual", "sga_expense", DELTA_SGA, SGA_SHARE, "organisational")):
        if sheet not in sheets:
            print(f"  {label} capital: {sheet} absent, treated as zero")
            continue
        f = sheets[sheet][["symbol", "fiscal_year", col]].dropna()

        if sheet == "sga_annual" and SGA_INCLUDES_RD and "rd_annual" in sheets:
            rd = sheets["rd_annual"][["symbol", "fiscal_year", "rd_expense"]]
            f = f.merge(rd, on=["symbol", "fiscal_year"], how="left")
            f["rd_expense"] = f["rd_expense"].fillna(0.0)
            overlap = (f["rd_expense"] > 0).sum()
            f[col] = (f[col] - f["rd_expense"]).clip(lower=0.0)
            print(f"  SG&A net of R&D in {overlap:,} firm-years "
                  f"({(f[col] <= 0).sum():,} fall to zero)")
            f = f.drop(columns="rd_expense")

        f = f[f[col] > 0].copy()
        f[col] = f[col] * share
        k = perpetual_inventory(f, col, delta)
        print(f"  {label} capital: {f['symbol'].nunique()} firms, "
              f"{len(k):,} firm-years of stock")
        parts.append(k)

    if not parts:
        raise SystemExit("no R&D or SG&A data, cannot build intangible capital")

    ic = (pd.concat(parts).groupby(["symbol", "fiscal_year"], as_index=False)["stock"]
            .sum().rename(columns={"stock": "ic"}))
    return ic


def add_intangible(book_equity, sheets, deduction=None):
    """Adjusted book equity: BE minus deducted intangibles plus intangible capital."""
    ic = intangible_capital(sheets)
    out = book_equity.merge(ic, on=["symbol", "fiscal_year"], how="left")
    out["ic"] = out["ic"].fillna(0.0)

    wanted = {"intangible_assets": ("intangible_assets_annual", "intangible_assets",
                                    "reported intangible assets (incl. goodwill)"),
              "goodwill":          ("goodwill_annual", "goodwill", "goodwill"),
              "none":              None}[deduction or INTANGIBLE_DEDUCTION]

    for sheet, col, label in ([wanted] if wanted else []):
        if sheet in sheets:
            g = sheets[sheet][["symbol", "fiscal_year", col]].dropna()
            out = out.merge(g, on=["symbol", "fiscal_year"], how="left")
            out[col] = out[col].clip(lower=0.0).fillna(0.0)
            print(f"  less {label}: {(out[col] > 0).sum():,} firm-years")
            out["book_equity"] = out["book_equity"] - out[col]
            out = out.drop(columns=col)
            break
    else:
        print("  no goodwill or intangible-asset sheet: already-capitalised "
              "intangibles are left in book equity (US convention)")

    out = out[out["book_equity"] + out["ic"] > 0]
    adjusted = (out["ic"] > 0).sum()
    lift = (out.loc[out["ic"] > 0, "ic"]
            / out.loc[out["ic"] > 0, "book_equity"].abs()).median()
    print(f"  BE* = BE + IC: {adjusted:,} of {len(out):,} firm-years adjusted, "
          f"median lift {lift:.1%}")
    out["book_equity"] = out["book_equity"] + out["ic"]
    return out.drop(columns="ic")


def keep_primary_line(june_cap, master, last_alive=None):
    """Keep one listed line per company."""
    if not PRIMARY_LINE_ONLY:
        return june_cap
    cap = june_cap.merge(master[["symbol", "company"]], on="symbol")
    cols = ["company"]
    if last_alive is not None:
        cap["last"] = cap["symbol"].map(last_alive)
        horizon = np.minimum(cap.groupby(["sort_year", "company"])["last"].transform("max"),
                             cap["sort_year"] * 12 + 18)
        cap["through"] = cap["last"] >= horizon
        cap = cap.sort_values(["through", "market_value"], ascending=[False, False])
        cols += ["last", "through"]
    else:
        cap = cap.sort_values("market_value", ascending=False)
    return cap.drop_duplicates(["sort_year", "company"]).drop(columns=cols)


def delisted(full, window):
    """Dead securities whose ending is a delisting of the firm."""
    dead = full[full["activity"].astype(str).str.title() == "Dead"]
    label = dead["name"].astype(str).str.upper()
    if "raw_name" in dead:
        label = label + " " + dead["raw_name"].astype(str).str.upper()
    last = window["last_alive"]
    comp = full.drop_duplicates("symbol").set_index("symbol")["company"]
    company_last = last.groupby(comp.reindex(last.index)).max()
    out = set()
    for s, lab in zip(dead["symbol"], label):
        if s not in last.index or _SUCCESSOR.search(lab):
            continue
        if last[s] < company_last.get(comp.get(s), last[s]):
            continue
        out.add(s)
    return out


def drop_recent_listings(june_cap, first_month):
    """Keep only securities that have been in the data long enough by June."""
    if not MIN_LISTING_MONTHS:
        return june_cap
    cap = june_cap.join(first_month, on="symbol")
    formation_month = cap["sort_year"] * 12 + 6
    return cap[formation_month - cap["first_month"] >= MIN_LISTING_MONTHS].drop(columns="first_month")


def bm_from_ptbv(ptbv, june_cap, master, size_cap=None):
    """B/M as 1 / price-to-book."""
    ptbv = ptbv.sort_values(["symbol", "year"]).copy()
    repeated = ptbv["ptbv"] == ptbv.groupby("symbol")["ptbv"].shift(1)
    ptbv = ptbv[~repeated & (ptbv["ptbv"] > 0)].copy()
    ptbv["sort_year"] = ptbv["year"] + 1
    ptbv["bm"] = 1 / ptbv["ptbv"]

    cap = june_cap.merge(master[["symbol", "company"]], on="symbol")
    firm = cap.merge(ptbv[["symbol", "sort_year", "bm"]], on=["symbol", "sort_year"])
    firm = firm.groupby(["sort_year", "company"], as_index=False)["bm"].median()
    size = _firm_size(june_cap, master, size_cap).rename(columns={"market_value": "size"})
    return firm.merge(size, on=["sort_year", "company"])[["sort_year", "company", "size", "bm"]]


def _firm_size(june_cap, master, size_cap=None):
    """June market cap per eligible company, summed across its live lines."""
    eligible = (june_cap.merge(master[["symbol", "company"]], on="symbol")
                        [["sort_year", "company"]].drop_duplicates())
    src = june_cap if size_cap is None else size_cap
    cap = src.merge(master[["symbol", "company"]], on="symbol")
    firm = cap.groupby(["sort_year", "company"], as_index=False)["market_value"].sum()
    return firm.merge(eligible, on=["sort_year", "company"])


def assign_portfolios(firm):
    """Label each company Small/Big and Low/Mid/High within its formation year."""
    firm = firm[(firm["size"] > 0) & (firm["bm"] > 0)].copy()

    median = firm.groupby("sort_year")["size"].transform("median")
    firm["size_group"] = np.where(firm["size"] <= median, "Small", "Big")

    cuts = firm.groupby("sort_year")["bm"].quantile([BM_LOW, BM_HI]).unstack()
    cuts.columns = ["p30", "p70"]
    firm = firm.join(cuts, on="sort_year")

    firm["value_group"] = np.select(
        [firm["bm"] <= firm["p30"], firm["bm"] <= firm["p70"]],
        ["Low", "Mid"],
        default="High",
    )
    return firm[["sort_year", "company", "size_group", "value_group"]]


def compute_hml(returns, marketcap, portfolios, june_cap, master):
    """Value-weight each leg by previous month-end cap, then difference them."""
    lines = (june_cap.merge(master[["symbol", "company"]], on="symbol")
                     .merge(portfolios, on=["sort_year", "company"]))

    weights = marketcap.rename(columns={"market_value": "weight"}).copy()
    weights["month_id"] += 1

    panel = returns.merge(weights[["symbol", "month_id", "weight"]], on=["symbol", "month_id"])
    panel["sort_year"] = np.where(panel["month"] >= 7, panel["year"], panel["year"] - 1)
    panel = panel.merge(lines[["sort_year", "symbol", "size_group", "value_group"]],
                        on=["sort_year", "symbol"])
    panel = panel[panel["weight"] > 0]
    panel["leg"] = panel["size_group"] + panel["value_group"]
    panel["date"] = pd.PeriodIndex.from_fields(year=panel["year"], month=panel["month"], freq="M")

    share = panel["weight"] / panel.groupby(["date", "leg"])["weight"].transform("sum")
    panel["contribution"] = share * panel["ret"]

    leg_return = panel.groupby(["date", "leg"])["contribution"].sum().unstack()
    leg_count = panel.groupby(["date", "leg"])["symbol"].nunique().unstack()
    leg_return = leg_return.where(leg_count >= MIN_FIRMS)

    hml = 0.5 * (leg_return["SmallHigh"] + leg_return["BigHigh"]) \
        - 0.5 * (leg_return["SmallLow"] + leg_return["BigLow"])
    return hml.dropna().rename("HML")


def load_sheets():
    """Read the workbook, with a cache."""
    os.makedirs("../_cache", exist_ok=True)
    cache = os.path.join("../_cache", os.path.basename(DATA) + ".cache")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(DATA):
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    print("reading workbook (first run only, this is slow)...")
    sheets = pd.read_excel(DATA, sheet_name=None)
    with open(cache, "wb") as fh:
        pickle.dump(sheets, fh)
    return sheets


def normalise_symbols(sheets):
    """One type for the security code in every sheet."""
    out = {}
    for k, v in sheets.items():
        if isinstance(v, pd.DataFrame) and "symbol" in v.columns:
            v = v.copy()
            v["symbol"] = v["symbol"].astype(str).str.strip()
        out[k] = v
    return out


def alive_window(px):
    """First and last month in which a security's return index changes."""
    px = px.sort_values(["symbol", "month_id"])
    prev = px.groupby("symbol")["return_index"].shift(1)
    changed = prev.notna() & (px["return_index"] != prev)
    months = px["month_id"].where(changed)
    w = pd.DataFrame({"first_change": months.groupby(px["symbol"]).min(),
                      "last_alive": months.groupby(px["symbol"]).max()}).dropna()
    w["first_alive"] = w["first_change"] - 1
    return w[["first_alive", "last_alive"]]


def within(df, window):
    """Rows of a monthly panel that fall inside each security's live window."""
    d = df.join(window, on="symbol", how="inner")
    keep = (d["month_id"] >= d["first_alive"]) & (d["month_id"] <= d["last_alive"])
    return d.loc[keep, df.columns]


_CLASS_SUFFIX = re.compile(
    r"""(\s*['"]?\s*(SER\.?|SERIES|CLASS|KL\.?)?\s*['"]?\s*\b[A-D]\b\s*['"]?\s*$)"""
    r"""|(\s+\b(PREF|PREFERENCE|PFD)\b.*$)"""
    r"""|(\s+(CLASS\s+)?\b([A-D]?F|[A-D]U|FRIA|BUNDNA)\b\s*$)"""
    r"""|(\s*\((PUBL|FREE|RESTRICTED)\)\s*$)""")


_DEATH_NOTE = re.compile(
    r"(\s+DEAD\b.*$)|(\s+(CONVERTED|CONV\.)(\s|-|$).*$)|(\s*\(?\bSEE\s+\d+.*$)"
    r"|(\s*\(?\b(T/OVER|TAKEOVER|TAKENOVER|TAKEN OVER|MERGER)\b[^0-9]*\d{5,}.*$)"
    r"|(\s+DELISTED\b.*$)|(\s*\(SUSPENDED.*$)|(\s+DU?PLICATE\b.*$)|(\s+REDEMPTION\s*$)")
_SUCCESSOR = re.compile(
    r"CONVERTED|CONV\.|\bUSE\s+\d|\bSEE\s+\d|T/OVER|TAKEOVER|TAKENOVER|TAKEN OVER|MERGER"
    r"|DU?PLICATE|REDEMPTION")


def _strip_class(name):
    s = _DEATH_NOTE.sub("", str(name).upper().strip())
    for _ in range(3):
        s = _CLASS_SUFFIX.sub("", s).strip()
    return re.sub(r"\s+", " ", s)


def company_keys(master, book_equity):
    """A company identifier that groups share classes and nothing else."""
    m = master.copy()
    m["company"] = m["company"].map(_strip_class)
    be = (book_equity.assign(symbol=book_equity["symbol"].astype(str))
                     .pivot_table(index="fiscal_year", columns="symbol",
                                  values="book_equity", aggfunc="first"))
    for name, grp in m.groupby("company"):
        syms = [s for s in grp["symbol"] if s in be.columns]
        if len(syms) < 2:
            continue
        b = be[syms]
        agree, conflict = [], False
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                both = b[[syms[i], syms[j]]].dropna()
                if both.empty:
                    continue
                if np.allclose(both.iloc[:, 0], both.iloc[:, 1], rtol=1e-6):
                    agree.append((syms[i], syms[j]))
                else:
                    conflict = True
        if not conflict:
            continue
        parent = {s: s for s in grp["symbol"]}

        def root(s):
            while parent[s] != s:
                s = parent[s]
            return s

        for a, c in agree:
            parent[root(a)] = root(c)
        for s in grp["symbol"]:
            m.loc[m["symbol"] == s, "company"] = f"{name} |{root(s)}"
    return m


def prepare():
    """Everything the sorts need, cleaned identically for every factor."""
    sheets = normalise_symbols(load_sheets())

    full = sheets["company_master"].rename(columns={"full_name": "company"})
    full["company"] = full["company"].fillna(full["name"]).astype(str)
    full["raw_name"] = full["company"]
    full = company_keys(full, sheets["book_equity_annual"])
    master = full[~full["sector"].isin(EXCLUDED_SECTORS)]

    px = sheets["return_index_monthly"].copy()
    px["month_id"] = px["year"] * 12 + px["month"]
    window = alive_window(px)
    px = within(px, window)

    returns = cap_returns(drop_reversals(monthly_returns(px)))
    returns = add_delisting_returns(returns, delisted(full, window))

    marketcap = sheets["market_value_monthly"].copy()
    marketcap["month_id"] = marketcap["year"] * 12 + marketcap["month"]
    marketcap = within(marketcap, window)

    june_all = (marketcap.query("month == 6")[["symbol", "year", "market_value"]]
                         .rename(columns={"year": "sort_year"}))
    comp = full.drop_duplicates("symbol").set_index("symbol")["company"]
    first = window["first_alive"]
    first_month = first.groupby(comp.reindex(first.index)).transform("min").rename("first_month")
    june_cap = keep_primary_line(drop_recent_listings(june_all, first_month), master,
                                 window["last_alive"])

    dec_cap = None
    if BM_MARKET_EQUITY == "december":
        dec_cap = (marketcap.query("month == 12")[["symbol", "year", "market_value"]]
                            .assign(sort_year=lambda d: d["year"] + 1)
                            .drop(columns="year")
                            .rename(columns={"market_value": "me_dec"}))

    return dict(sheets=sheets, full=full, master=master, returns=returns,
                marketcap=marketcap, june_all=june_all, june_cap=june_cap,
                dec_cap=dec_cap, window=window)


def build():
    """Run the pipeline under the current module settings and return the series."""
    p = prepare()
    sheets, master, june_cap = p["sheets"], p["master"], p["june_cap"]

    def firm_from(raw):
        be = raw.assign(sort_year=lambda d: d["fiscal_year"] + 1)
        return bm_from_book_equity(be, june_cap, master, p["dec_cap"],
                                   size_cap=p["june_all"])

    if BM_SOURCE == "ptbv":
        firm = bm_from_ptbv(sheets["ptbv_annual"], june_cap, master, size_cap=p["june_all"])
    else:
        raw = (ff_book_equity(sheets) if BM_SOURCE == "ff_book_equity"
               else sheets["book_equity_annual"])
        deduction = INTANGIBLE_DEDUCTION if ADD_INTANGIBLE else MATCH_DEDUCTION
        plain = firm_from(raw)
        if ADD_INTANGIBLE or MATCH_DEDUCTION:
            adjusted = firm_from(add_intangible(raw, sheets, deduction))
            common = plain[["sort_year", "company"]].merge(
                adjusted[["sort_year", "company"]], on=["sort_year", "company"])
            firm = (adjusted if ADD_INTANGIBLE else plain).merge(
                common, on=["sort_year", "company"])
        else:
            firm = plain

    portfolios = assign_portfolios(firm)
    hml = compute_hml(p["returns"], p["marketcap"], portfolios, june_cap, master)

    return hml


def main():
    hml = build()
    annual = hml.mean() * 12
    vol = hml.std() * np.sqrt(12)
    print(f"{len(hml)} months, {hml.index.min()} to {hml.index.max()}")
    print(f"annualised {annual:+.2%}   volatility {vol:.2%}   "
          f"t-stat {hml.mean() / (hml.std() / np.sqrt(len(hml))):+.2f}")
    tag = f"i{BM_SOURCE}" if ADD_INTANGIBLE else BM_SOURCE
    hml.to_csv(f"../03_results/hml_{MARKET.lower()}_{tag}_monthly.csv")


if __name__ == "__main__":
    main()
