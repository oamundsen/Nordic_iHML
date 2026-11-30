"""
Reshapes the ff5_data sheet into long annual sheets, and tidies the risk-free
rates.

    python parse_ff5.py MARKET
    python parse_ff5.py riskfree
"""
import re
import sys
import shutil
import numpy as np
import pandas as pd

GROUP = [("revenue", "revenue_annual"), ("cogs", "cogs_annual"),
         ("interest", "interest_annual"), ("total_assets", "total_assets_annual")]
WIDTH = len(GROUP)


def _norm(x):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(x).upper())
    s = re.sub(r"\b(ASA|AS|A S|AB|ABP|PLC|LTD|INC|GROUP|HOLDING|HOLDINGS|CORP|SA|NV|SE|THE|PUBL|A|B|C|D)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_market(market, extra=False):
    """Reshape one market's ff5_data sheet into long annual sheets."""
    path = f"../01_data/{market}_core_raw_data.xlsx"
    if extra:
        sheets = {"company_master": pd.read_excel(path, sheet_name="company_master")}
    else:
        sheets = pd.read_excel(path, sheet_name=None)
    raw = pd.read_excel(path, sheet_name="ff5_data", header=None)
    header, body = raw.iloc[0].tolist(), raw.iloc[1:].reset_index(drop=True)
    years = pd.to_numeric(body[0], errors="coerce").astype("Int64")
    n = (len(header) - 1) // WIDTH
    master = sheets["company_master"]
    assert (len(header) - 1) % WIDTH == 0 and n == len(master), (len(header), len(master))

    names = []
    for i in range(n):
        nm = None
        for s in range(WIDTH):
            lab = str(header[1 + i * WIDTH + s])
            if " - " in lab and not lab.startswith("#ERROR"):
                nm = lab.rsplit(" - ", 1)[0]
                break
        names.append(nm)
    named = [i for i in range(n) if names[i] is not None]
    agree = sum(1 for i in named
                if (a := _norm(names[i])[:10]) and (b := _norm(master["full_name"].iloc[i]
                    if "full_name" in master and pd.notna(master["full_name"].iloc[i])
                    else master["name"].iloc[i])[:10])
                and (a.startswith(b[:6]) or b.startswith(a[:6])))
    rate = agree / len(named)
    print(f"{market}: {n} groups, {len(named)} with data, name agreement {rate:.1%}")
    if rate < 0.80:
        raise SystemExit("order does not match company_master; nothing written")

    symbols = master["symbol"].astype(str).tolist()
    out = {}
    for slot, (col, sheet) in enumerate(GROUP):
        parts = [pd.DataFrame({"symbol": symbols[i], "fiscal_year": years.values,
                               col: body[1 + i * WIDTH + slot].values})
                 for i in range(n) if names[i] is not None]
        d = pd.concat(parts, ignore_index=True)
        d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=[col, "fiscal_year"]).drop_duplicates(["symbol", "fiscal_year"])
        out[sheet] = d.sort_values(["symbol", "fiscal_year"])
        print(f"   {sheet:22s} {len(d):7,} firm-years, {d['symbol'].nunique():5} securities")

    if extra:
        sheets = out
        path = f"../01_data/{market}_extra.xlsx"
    else:
        sheets.update(out)
    tmp = f"/tmp/{market}_ff5.xlsx"
    with pd.ExcelWriter(tmp, engine="xlsxwriter") as w:
        for k, v in sheets.items():
            v.to_excel(w, sheet_name=k[:31], index=False)
    check = pd.ExcelFile(tmp).sheet_names
    assert all(s in check for _, s in GROUP)
    shutil.copyfile(tmp, path)
    assert open(path, "rb").read(4) == b"PK\x03\x04"
    print(f"   wrote {path} ({len(check)} sheets)")


MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mai": 5, "may": 5, "jun": 6, "jul": 7,
          "aug": 8, "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}


def parse_riskfree():
    """Monthly risk-free rate per market, as a decimal."""
    raw = pd.read_excel("../01_data/risk_free.xlsx", header=None)
    hdr = [str(h) for h in raw.iloc[0]]
    d = raw.iloc[1:].copy()
    lab = d[0].astype(str).str.lower().str.split()
    d.index = pd.PeriodIndex.from_fields(year=lab.str[1].astype(int),
                                         month=lab.str[0].map(MONTHS), freq="M")
    col = {}
    for j, hname in enumerate(hdr):
        H = hname.upper()
        key = ("nor" if "NORWAY" in H else "swe" if "SWEDEN" in H else "dnk" if "DENMARK" in H else None)
        tenor = ("1m" if re.search(r"\b1 ?M", H) or "1 MONTH" in H else
                 "3m" if re.search(r"\b3 ?M", H) or "3 MONTH" in H else None)
        if key and tenor:
            col[f"{key}_{tenor}"] = pd.to_numeric(d[j], errors="coerce")
    q = pd.DataFrame(col)
    rf = pd.DataFrame({m: q[f"{m}_1m"].fillna(q[f"{m}_3m"]) for m in ["nor", "swe", "dnk"]})
    source = pd.DataFrame({m: np.where(q[f"{m}_1m"].notna(), "1m",
                                       np.where(q[f"{m}_3m"].notna(), "3m", ""))
                           for m in ["nor", "swe", "dnk"]}, index=q.index)
    monthly = (rf / 1200).shift(1)
    monthly.index.name = "month"
    monthly.to_csv("../01_data/risk_free_monthly.csv")
    for m in rf:
        s = source[m][source[m] != ""]
        print(f"   {m}: {s.index.min()}..{s.index.max()}, 3m used for "
              f"{(s == '3m').sum()} months, 1m for {(s == '1m').sum()}")
    print("   wrote ../01_data/risk_free_monthly.csv (decimal monthly, lagged one month)")


if __name__ == "__main__":
    extra = "--extra" in sys.argv
    for a in [x for x in sys.argv[1:] if not x.startswith("--")]:
        parse_riskfree() if a.lower() == "riskfree" else parse_market(a.upper(), extra)
