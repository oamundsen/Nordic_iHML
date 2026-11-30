"""
Reshapes the New_data sheet of the Norwegian workbook into the long sheets
hml.py reads.

    python parse_new_data.py [--dry-run]
"""

import re
import sys
import shutil
from pathlib import Path

import pandas as pd

WORKBOOK = Path("../01_data/OSLO_core_raw_data.xlsx")
UNIVERSE = Path("../01_data/norway_universe.csv")
SHEET = "New_data"
MIN_AGREEMENT = 0.85

GROUP = [("shareholders_equity", True),
         ("deferred_taxes",      True),
         ("preferred_stock",     True),
         ("currency",            False),
         (None,                  None),
         ("sga_expense",         True)]
WIDTH = len(GROUP)

SHEET_FOR = {"shareholders_equity": "shareholders_equity_annual",
             "deferred_taxes":      "deferred_taxes_annual",
             "preferred_stock":     "preferred_stock_annual",
             "sga_expense":         "sga_annual",
             "currency":            "currency_annual"}

NOT_A_CODE = {"NAN", "NONE", "NAT", "NULL", ""}


def normalise(name):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper())
    s = re.sub(r"\b(ASA|AS|ABP|AB|PLC|LTD|INC|GROUP|HOLDING|HOLDINGS|CORP|"
               r"COMPANY|CO|SA|NV|SE|THE)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def agrees(a, b, k=12):
    a, b = normalise(a), normalise(b)
    return bool(a) and bool(b) and (a.startswith(b[:k]) or b.startswith(a[:k]))


def main():
    dry = "--dry-run" in sys.argv

    raw = pd.read_excel(WORKBOOK, sheet_name=SHEET, header=None)
    header, body = raw.iloc[0].tolist(), raw.iloc[1:].reset_index(drop=True)
    ncols = len(header) - 1
    if ncols % WIDTH:
        raise SystemExit(f"{ncols} data columns is not a multiple of {WIDTH}; "
                         "the repeating group is broken")
    n = ncols // WIDTH
    years = pd.to_numeric(body[0], errors="coerce").astype("Int64")
    print(f"{len(body)} years ({years.min()}..{years.max()}) x {n} companies")

    bad = [i for i in range(n)
           if str(header[1 + i * WIDTH + 4]).strip().upper() != "#ERROR"]
    if bad:
        raise SystemExit(f"{len(bad)} groups lack #ERROR in slot 5 (first: "
                         f"group {bad[0]}); the groups are not aligned")
    print(f"structure OK: #ERROR in slot 5 for all {n} groups")

    names = []
    for i in range(n):
        nm = None
        for s in range(WIDTH):
            lab = str(header[1 + i * WIDTH + s])
            if " - " in lab and not lab.startswith("#ERROR"):
                nm = lab.rsplit(" - ", 1)[0].strip()
                break
        names.append(nm)
    print(f"{sum(x is None for x in names)} groups returned no data at all")

    uni = pd.read_csv(UNIVERSE)
    if len(uni) != n:
        print(f"  !! universe has {len(uni)} rows against {n} groups; "
              "positional mapping is not safe")
    named = [i for i in range(min(len(uni), n)) if names[i] is not None]
    hits = [i for i in named
            if agrees(names[i], uni["full_name"].iloc[i])
            or agrees(names[i], uni["name"].iloc[i])]
    rate = len(hits) / len(named)
    print(f"positional name agreement: {len(hits)}/{len(named)} = {rate:.1%}")
    if rate < MIN_AGREEMENT:
        raise SystemExit(f"below {MIN_AGREEMENT:.0%}: the column order does not "
                         "match the universe file. Re-export with the "
                         "Datastream CODE in the header instead of the name.")

    misses = [i for i in named if i not in set(hits)]
    print(f"  {len(misses)} disagree; inspect these for renames vs misalignment:")
    for i in misses[:10]:
        print(f"    {i:4d} dump={names[i][:32]:34s} "
              f"universe={str(uni['full_name'].iloc[i])[:32]}")

    symbols = uni["symbol"].astype(str).tolist()
    frames = {}
    for slot, (col, numeric) in enumerate(GROUP):
        if col is None:
            continue
        parts = []
        for i in range(n):
            if names[i] is None:
                continue
            parts.append(pd.DataFrame({"symbol": symbols[i],
                                       "fiscal_year": years.values,
                                       col: body[1 + i * WIDTH + slot].values}))
        df = pd.concat(parts, ignore_index=True)
        if numeric:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=[col])
        else:
            df[col] = df[col].astype(str).str.strip().str.upper()
            df = df[~df[col].isin(NOT_A_CODE)]
            df = df[df[col].str.fullmatch(r"[A-Z]{3}")]
        df = (df.dropna(subset=["fiscal_year"])
                .drop_duplicates(["symbol", "fiscal_year"])
                .sort_values(["symbol", "fiscal_year"]))
        frames[col] = df
        print(f"  {col:22s} {len(df):>7,} firm-years, "
              f"{df['symbol'].nunique():>4} companies")

    if dry:
        print("\n--dry-run: nothing written")
        return

    print("\nreading the rest of the workbook...")
    sheets = pd.read_excel(WORKBOOK, sheet_name=None)
    sheets.pop(SHEET, None)
    sheets.update({SHEET_FOR[c]: df for c, df in frames.items()})

    backup = WORKBOOK.with_suffix(".before-newdata.xlsx")
    if not backup.exists():
        shutil.copy2(WORKBOOK, backup)
        print(f"backed up to {backup.name}")
    with pd.ExcelWriter(WORKBOOK, engine="xlsxwriter") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    print(f"rewrote {WORKBOOK.name}: {len(sheets)} sheets")

    cache = Path("../_cache") / f"{WORKBOOK.name}.cache"
    if cache.exists():
        cache.unlink()
        print("cleared the stale pickle cache")


if __name__ == "__main__":
    main()
