"""
Downloads the Datastream data for one market.

Set the credentials as environment variables:

    setx DS_USERNAME "your_id"
    setx DS_PASSWORD "your_password"

Set MARKET and UNIVERSE below, then run:

    python extract_datastream.py
"""

import os
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MARKET     = "STOCKHOLM"
UNIVERSE   = "../01_data/sweden_universe.csv"
OUTFILE    = f"../01_data/{MARKET}_core_raw_data.xlsx"
CACHE_DIR  = Path(f"ds_cache_{MARKET.lower()}")

START, END = "1986-01-01", "2026-12-31"
CHUNK      = 20
PAUSE      = 1.0

MAJOR_ONLY = False

SERIES = [
    ("RI",      "M", "return_index"),
    ("MV",      "M", "market_value"),
    ("MVC",     "M", "market_value_company"),
    ("WC03501", "Y", "book_equity"),
    ("WC03995", "Y", "shareholders_equity"),
    ("WC03263", "Y", "deferred_taxes"),
    ("WC03451", "Y", "preferred_stock"),
    ("WC01201", "Y", "rd_expense"),
    ("WC01101", "Y", "sga_expense"),
    ("PTBV",    "Y", "ptbv"),
]


def fetch(tickers, datatype, freq, start, end):
    """Return a DataFrame indexed by date with one column per ticker."""
    user, pwd = os.environ["DS_USERNAME"], os.environ["DS_PASSWORD"]
    try:
        import DatastreamPy as dsweb
        client = dsweb.Datastream(username=user, password=pwd)
    except (AttributeError, ImportError):
        from DatastreamPy import DataClient
        client = DataClient(None, user, pwd)
    return client.get_data(tickers=",".join(tickers), fields=[datatype],
                           start=start, end=end, freq=freq, kind=1)


def tidy(raw, value_name):
    """Reshape the client output into columns symbol, date, value."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    lower = {str(c).lower() for c in df.columns}
    if {"instrument", "datatype", "value"} <= lower:
        df.columns = [str(c).lower() for c in df.columns]
        out = df.rename(columns={"instrument": "symbol", "value": value_name})
        out["date"] = pd.to_datetime(out.get("dates", out.get("date")))
        return out[["symbol", "date", value_name]]

    df.index = pd.to_datetime(df.index)
    out = df.stack(dropna=True).reset_index()
    out.columns = ["date", "symbol", value_name]
    return out


def get_chunk(tickers, datatype, freq, value_name, tag):
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{datatype}_{tag}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    for attempt in range(3):
        try:
            out = tidy(fetch(tickers, datatype, freq, START, END), value_name)
            with open(cache, "wb") as fh:
                pickle.dump(out, fh)
            time.sleep(PAUSE)
            return out
        except Exception as exc:
            wait = 5 * (attempt + 1)
            print(f"    attempt {attempt + 1} failed ({exc}); retrying in {wait}s")
            time.sleep(wait)

    print(f"    !! gave up on {datatype} chunk {tag}: {tickers[0]}..{tickers[-1]}")
    return pd.DataFrame(columns=["symbol", "date", value_name])


def main():
    universe = pd.read_csv(UNIVERSE)
    if MAJOR_ONLY and "Security" in universe.columns:
        universe = universe[universe["Security"] == "Major"]
        print(f"restricted to Major lines: {len(universe)} securities")

    symbols = universe["Symbol"].dropna().astype(str).unique().tolist()
    chunks = [symbols[i:i + CHUNK] for i in range(0, len(symbols), CHUNK)]
    print(f"{len(symbols)} securities, {len(chunks)} chunks of {CHUNK}, "
          f"{len(SERIES)} datatypes -> ~{len(chunks) * len(SERIES)} requests")

    collected = {}
    for datatype, freq, value_name in SERIES:
        print(f"\n{datatype} ({value_name}, {freq})")
        parts = [get_chunk(c, datatype, freq, value_name, f"{i:04d}")
                 for i, c in enumerate(chunks)]
        df = pd.concat(parts, ignore_index=True)
        df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
        collected[value_name] = df.dropna(subset=[value_name])
        print(f"  {len(collected[value_name]):,} observations, "
              f"{collected[value_name]['symbol'].nunique()} securities")

    master = universe.rename(columns={c: c.replace(" ", "_").lower() for c in universe.columns})
    master = master.rename(columns={"full_name": "company"})

    def monthly(name):
        d = collected[name].copy()
        d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
        return d[["symbol", "year", "month", name]].drop_duplicates(["symbol", "year", "month"])

    def annual(name, datecol="fiscal_year"):
        d = collected[name].copy()
        d[datecol] = d["date"].dt.year
        return d[["symbol", datecol, name]].drop_duplicates(["symbol", datecol])

    sheets = {
        "company_master":               master,
        "book_equity_annual":           annual("book_equity"),
        "shareholders_equity_annual":   annual("shareholders_equity"),
        "deferred_taxes_annual":        annual("deferred_taxes"),
        "preferred_stock_annual":       annual("preferred_stock"),
        "rd_annual":                    annual("rd_expense"),
        "sga_annual":                   annual("sga_expense"),
        "ptbv_annual":                  annual("ptbv", "year"),
        "market_value_monthly":         monthly("market_value"),
        "market_value_company_monthly": monthly("market_value_company"),
        "return_index_monthly":         monthly("return_index"),
    }

    known = set(master["symbol"].astype(str))
    for name, df in sheets.items():
        if name != "company_master":
            df["in_company_master"] = df["symbol"].astype(str).isin(known)

    with pd.ExcelWriter(OUTFILE, engine="xlsxwriter") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
            writer.sheets[name].freeze_panes(1, 0)

    print(f"\nwrote {OUTFILE}")
    for name, df in sheets.items():
        print(f"  {name:30s} {len(df):>8,} rows")
    print("\nNext: set MARKET in hml.py and run it.")


if __name__ == "__main__":
    main()
