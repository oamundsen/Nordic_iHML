"""
Adds missing data items to the existing workbooks.
Credentials as for extract_datastream.py.

    python pull_missing.py [MARKET ...] [--dry-run]
"""

import os
import sys
import shutil
import datetime as dt
from pathlib import Path

import pandas as pd

import extract_datastream
from extract_datastream import get_chunk, CHUNK

extract_datastream.CACHE_DIR = Path("../_cache/ds_chunks")

MARKETS = ["OSLO", "COPENHAGEN", "STOCKHOLM"]
DATA_DIR = Path("../01_data")

WANTED = {
    "shareholders_equity_annual": ("WC03995", "Y", "shareholders_equity", True,
                                   "total shareholders' equity (FF: SEQ)"),
    "deferred_taxes_annual":      ("WC03263", "Y", "deferred_taxes", True,
                                   "deferred taxes + ITC (FF: TXDITC)"),
    "preferred_stock_annual":     ("WC03451", "Y", "preferred_stock", True,
                                   "preferred stock (FF: PSTK)"),
    "sga_annual":                 ("WC01101", "Y", "sga_expense", True,
                                   "SG&A, needed for organisational capital"),
    "ptbv_annual":                ("PTBV",    "Y", "ptbv", True,
                                   "price-to-book, the cross-check on book equity"),
    "rd_annual":                  ("WC01201", "Y", "rd_expense", True,
                                   "R&D, needed for knowledge capital"),

    "currency_annual":            ("WC06099", "Y", "currency", False,
                                   "currency of document -- the units check on BE"),
    "multishare_annual":          ("WC11501", "Y", "multishare", False,
                                   "multi-share indicator -- flags share-class firms"),
}

LOCAL_CURRENCY = {"OSLO": "NOK", "COPENHAGEN": "DKK", "STOCKHOLM": "SEK"}


def gaps(sheets):
    return [s for s in WANTED if s not in sheets]


def pull(symbols, datatype, freq, column, tag_prefix, numeric=True):
    chunks = [symbols[i:i + CHUNK] for i in range(0, len(symbols), CHUNK)]
    print(f"    {len(symbols)} securities in {len(chunks)} chunks")
    parts = [get_chunk(c, datatype, freq, column, f"{tag_prefix}_{i:04d}")
             for i, c in enumerate(chunks)]
    df = pd.concat(parts, ignore_index=True)
    if numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna(subset=[column])
    else:
        df[column] = df[column].astype(str).str.strip()
        df = df[~df[column].isin(["", "nan", "None", "NA"])]
    print(f"    {len(df):,} observations, {df['symbol'].nunique()} securities")
    return df


def audit_currency(market, currency):
    """Report firms whose reporting currency differs from the local currency."""
    local = LOCAL_CURRENCY.get(market)
    per_firm = currency.groupby("symbol")["currency"].agg(["nunique", "last"])

    switchers = per_firm[per_firm["nunique"] > 1]
    foreign = per_firm[per_firm["last"] != local] if local else per_firm.iloc[:0]

    print(f"\n  currency audit ({local} is local)")
    print(f"    {len(per_firm):,} securities with a reported currency")
    print(f"    {len(foreign):,} report in something other than {local}")
    if len(foreign):
        print("      " + ", ".join(
            f"{c}: {n}" for c, n in foreign["last"].value_counts().items()))
    print(f"    {len(switchers):,} changed reporting currency mid-sample")
    if len(switchers):
        print("      these are the dangerous ones: a single firm-level "
              "conversion factor will not fix them")


def top_up(market, dry_run=False):
    path = DATA_DIR / f"{market}_core_raw_data.xlsx"
    if not path.exists():
        print(f"{market}: {path} not found, skipping")
        return

    print(f"\n=== {market}")

    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    present, sheetnames = set(wb.sheetnames), wb.sheetnames
    wb.close()

    missing = [s for s in WANTED if s not in present]
    if not missing:
        print("  nothing missing")
        return

    for s in missing:
        print(f"  missing {s:28s} {WANTED[s][0]:8s} {WANTED[s][4]}")
    if dry_run:
        return

    print("  reading workbook...")
    sheets = pd.read_excel(path, sheet_name=None)
    symbols = (sheets["company_master"]["symbol"].dropna().astype(str)
               .unique().tolist())

    for sheet in missing:
        datatype, freq, column, numeric, _ = WANTED[sheet]
        print(f"\n  {datatype} -> {sheet}")
        df = pull(symbols, datatype, freq, column,
                  f"{market.lower()}_{datatype}", numeric)
        if df.empty:
            print("    nothing came back, sheet not added")
            continue
        datecol = "year" if sheet == "ptbv_annual" else "fiscal_year"
        df[datecol] = df["date"].dt.year
        sheets[sheet] = (df[["symbol", datecol, column]]
                         .drop_duplicates(["symbol", datecol])
                         .sort_values(["symbol", datecol]))

    if "currency_annual" in sheets:
        audit_currency(market, sheets["currency_annual"])

    backup = path.with_suffix(f".backup-{dt.date.today():%Y%m%d}.xlsx")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"\n  backed up to {backup.name}")

    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    print(f"  rewrote {path.name}")

    cache = Path("../_cache") / f"{path.name}.cache"
    if cache.exists():
        cache.unlink()
        print("  cleared the stale pickle cache")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    markets = [a.upper() for a in args] or MARKETS

    if not dry_run and not (os.environ.get("DS_USERNAME") and os.environ.get("DS_PASSWORD")):
        raise SystemExit("Set DS_USERNAME and DS_PASSWORD first (see the docstring).")

    for m in markets:
        top_up(m, dry_run)

    if not dry_run:
        print("\nDone. Set BM_SOURCE = 'ff_book_equity' in hml.py and run it.")


if __name__ == "__main__":
    main()
