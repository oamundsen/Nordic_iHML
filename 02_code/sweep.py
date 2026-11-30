"""
Builds HML and iHML under each deduction, and the matched HML.

    python sweep.py [MARKET]

Writes ../03_results/sweep/.
"""
import os, sys, json, hashlib, datetime
import numpy as np, pandas as pd
import hml

OUT = "../03_results/sweep"

GRID = [
    ("book_equity",    False, None,                "book_equity"),
    ("book_equity",    True,  "none",              "ibook_equity_dnone"),
    ("book_equity",    True,  "goodwill",          "ibook_equity_dgoodwill"),
    ("book_equity",    False, "goodwill",          "book_equity_matched_dgoodwill"),
    ("book_equity",    True,  "intangible_assets", "ibook_equity_dall"),
    ("book_equity",    False, "intangible_assets", "book_equity_matched_dall"),
    ("ptbv",           False, None,                "ptbv"),
    ("ff_book_equity", False, None,                "ff_book_equity"),
]
MARKETS = ["OSLO", "COPENHAGEN", "STOCKHOLM"]

REQUIRES = {"ptbv": "ptbv_annual", "ff_book_equity": "shareholders_equity_annual"}

_sheets = {}
_orig_load = hml.load_sheets


def cached_load():
    """Parse each workbook once per run."""
    if hml.MARKET not in _sheets:
        _sheets[hml.MARKET] = _orig_load()
    return _sheets[hml.MARKET]


hml.load_sheets = cached_load

SHA = hashlib.sha256(open(hml.__file__, "rb").read()).hexdigest()[:12]


def apply_settings(market, bm_source, add_intangible, deduction):
    hml.MARKET = market
    hml.DATA = f"../01_data/{market}_core_raw_data.xlsx"
    hml.BM_SOURCE = bm_source
    hml.ADD_INTANGIBLE = add_intangible
    hml.MATCH_DEDUCTION = None
    if deduction and add_intangible:
        hml.INTANGIBLE_DEDUCTION = deduction
    elif deduction:
        hml.MATCH_DEDUCTION = deduction


def settings_block(market, bm_source, add_intangible, deduction):
    s = {"market": market, "bm_source": bm_source,
         "add_intangible": add_intangible,
         "intangible_deduction": deduction if add_intangible else None,
         "match_deduction": deduction,
         "excluded_sectors": len(hml.EXCLUDED_SECTORS),
         "bm_market_equity": hml.BM_MARKET_EQUITY,
         "delta_rd": hml.DELTA_RD, "delta_sga": hml.DELTA_SGA,
         "sga_share": hml.SGA_SHARE, "init_growth": hml.INIT_GROWTH,
         "sga_includes_rd": hml.SGA_INCLUDES_RD,
         "min_firms": hml.MIN_FIRMS, "min_listing_months": hml.MIN_LISTING_MONTHS,
         "delisting_return": hml.DELISTING_RETURN,
         "primary_line_only": hml.PRIMARY_LINE_ONLY,
         "hml_py_sha": SHA,
         "built": datetime.datetime.now().isoformat(timespec="seconds")}
    return s


def write(series, tag, settings):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/hml_{settings['market'].lower()}_{tag}_monthly.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        for k, v in settings.items():
            fh.write(f"# {k}: {v}\n")
        series.to_csv(fh)
    return path


def read(path):
    """Read a series written by write()."""
    settings = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            k, _, v = line[1:].strip().partition(":")
            settings[k.strip()] = v.strip()
    d = pd.read_csv(path, comment="#")
    d.columns = ["date", "ret"]
    d["period"] = pd.PeriodIndex(d["date"], freq="M")
    return d.dropna(subset=["ret"]).sort_values("period"), settings


def t_nw(x, lags=6):
    """t-statistic of the mean with Newey-West standard errors (Bartlett)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def stats(x):
    x = pd.Series(x).dropna()
    return {"n": len(x), "ann": x.mean() * 12, "vol": x.std() * np.sqrt(12),
            "t": x.mean() / (x.std() / np.sqrt(len(x))), "t_nw": t_nw(x)}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    markets = [a.upper() for a in args] or MARKETS

    if "--list" in sys.argv:
        for m in markets:
            for bm, ai, ded, tag in GRID:
                print(f"{m:12s} {tag}")
        return 0

    if "--summary-only" in sys.argv:
        summarise()
        return 0

    built, skipped = {}, []
    for market in markets:
        for bm, ai, ded, tag in GRID:
            apply_settings(market, bm, ai, ded)
            need = REQUIRES.get(bm)
            if need and need not in cached_load():
                skipped.append((market, tag, f"{need} not in workbook"))
                print(f"  skip {market}/{tag}: {need} absent")
                continue
            print(f"\n=== {market} / {tag} ===")
            try:
                s = hml.build()
            except Exception as e:
                skipped.append((market, tag, repr(e)))
                print(f"  FAILED: {e!r}")
                continue
            cfg = settings_block(market, bm, ai, ded)
            path = write(s, tag, cfg)
            st = stats(s)
            built[(market.lower(), tag)] = s
            print(f"  {st['n']} months  ann {st['ann']:+.2%}  t {st['t']:+.2f}  -> {path}")
    if skipped:
        print("\nskipped: " + "; ".join(f"{m}/{t} ({why})" for m, t, why in skipped))

    summarise()
    return 0


def summarise():
    """Summary table of every series on disk."""
    import glob, re
    on_disk = {}
    for p in sorted(glob.glob(f"{OUT}/hml_*_monthly.csv")):
        m = re.match(r"hml_([a-z]+)_(.+)_monthly\.csv", os.path.basename(p))
        if not m:
            continue
        d, _ = read(p)
        on_disk[(m.group(1), m.group(2))] = d.set_index("period")["ret"]

    rows = []
    for (market, tag), s in sorted(on_disk.items()):
        st = stats(s)
        row = {"market": market, "variant": tag, "n": st["n"],
               "start": str(s.index.min()), "end": str(s.index.max()),
               "ann_pct": round(st["ann"] * 100, 2), "vol_pct": round(st["vol"] * 100, 2),
               "t": round(st["t"], 2), "t_nw": round(st["t_nw"], 2)}
        if tag.startswith("ibook"):
            ded = tag.split("_d", 1)[1]
            base_tag = f"book_equity_matched_d{ded}"
            base = on_disk.get((market, base_tag))
            if base is None:
                base_tag, base = "book_equity", on_disk.get((market, "book_equity"))
        else:
            base = None
        if base is not None:
            j = pd.concat({"hml": base, "ihml": s}, axis=1).dropna()
            d = j["ihml"] - j["hml"]
            X = np.column_stack([np.ones(len(j)), j["hml"]])
            b = np.linalg.lstsq(X, j["ihml"].values, rcond=None)[0]
            e = j["ihml"].values - X @ b
            row |= {"delta_vs": base_tag, "common_n": len(j),
                    "hml_matched_pct": round(j["hml"].mean() * 1200, 2),
                    "delta_pp": round(d.mean() * 1200, 2),
                    "delta_t": round(d.mean() / (d.std() / np.sqrt(len(d))), 2),
                    "delta_t_nw": round(t_nw(d), 2),
                    "delta_sd_pct": round(d.std() * np.sqrt(12) * 100, 2),
                    "alpha_pct": round(b[0] * 1200, 2), "beta": round(b[1], 3),
                    "appraisal": round(b[0] * 12 / (e.std(ddof=2) * np.sqrt(12)), 2),
                    "corr": round(j["hml"].corr(j["ihml"]), 3)}
        rows.append(row)

    summary = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    summary.to_csv(f"{OUT}/summary.csv", index=False)
    with open(f"{OUT}/manifest.json", "w") as fh:
        json.dump({"hml_py_sha": SHA,
                   "series": [f"{m}/{t}" for m, t in on_disk]}, fh, indent=2)

    print("\n" + "=" * 78)
    print(summary.to_string(index=False))
    print(f"\n{len(on_disk)} series on disk -> {OUT}/  (summary.csv, manifest.json)")


if __name__ == "__main__":
    sys.exit(main())
