"""
Annual turnover of HML and iHML at the June rebalancing. Turnover is the value
bought plus the value sold in both legs, as a share of the long position.

    python turnover.py

Writes ../03_results/report/table_turnover.csv.
"""
import json
import warnings
import numpy as np
import pandas as pd

import hml as h
import robustness as rb
from window import clip_years, FIRST_SORT

warnings.filterwarnings("ignore")
OUT = "../03_results/report"
LEGS = ["SmallHigh", "BigHigh", "SmallLow", "BigLow"]
MARKETS = {"OSLO": "Norway", "STOCKHOLM": "Sweden", "COPENHAGEN": "Denmark"}


def holdings(p, firm):
    """Line-level weights in each corner portfolio at formation, by sort year."""
    port = h.assign_portfolios(firm)
    port["leg"] = port["size_group"] + port["value_group"]
    lines = (p["june_cap"].merge(p["master"][["symbol", "company"]], on="symbol")
             .merge(port[["sort_year", "company", "leg"]], on=["sort_year", "company"]))
    return lines[lines["leg"].isin(LEGS) & (lines["market_value"] > 0)]


def turnover(p, firm):
    new = holdings(p, firm)
    new["w"] = new["market_value"] / new.groupby(["sort_year", "leg"])["market_value"].transform("sum")
    old = new[["symbol", "sort_year", "leg"]].assign(sort_year=lambda d: d["sort_year"] + 1)
    old = old.merge(p["june_cap"], on=["symbol", "sort_year"])
    old = old[old["market_value"] > 0]
    old["w"] = old["market_value"] / old.groupby(["sort_year", "leg"])["market_value"].transform("sum")
    k = ["sort_year", "leg", "symbol"]
    both = new[k + ["w"]].merge(old[k + ["w"]], on=k, how="outer", suffixes=("_new", "_old")).fillna(0.0)
    both["dw"] = (both["w_new"] - both["w_old"]).abs()
    by_leg = both.groupby(["sort_year", "leg"])["dw"].sum().unstack()
    have = set(old["sort_year"]) & set(new["sort_year"])
    by_leg = by_leg[by_leg.index.isin(have)].dropna()
    return 0.5 * by_leg[LEGS].sum(axis=1)


def main():
    per = {}
    for m, lab in MARKETS.items():
        rb.set_market(m)
        rb.apply({})
        p = rb.prepared(m, {})
        _, matched, adj = rb.firms(p, "goodwill", None)
        t = pd.DataFrame({"hml": turnover(p, matched), "ihml": turnover(p, adj)})
        t = clip_years(t.reset_index()).set_index("sort_year")
        t = t[t.index > FIRST_SORT]
        per[lab] = t
        print(lab, (100 * t.mean()).round(1).to_dict(), "years", t.index.min(), t.index.max(), len(t))

    rows = []
    for lab, t in per.items():
        rows.append({"market": lab, "hml": 100 * t["hml"].mean(), "ihml": 100 * t["ihml"].mean(),
                     "years": len(t), "first": int(t.index.min()), "last": int(t.index.max())})
    common = pd.concat({lab: t for lab, t in per.items()}, axis=1).dropna()
    pooled = {k: 100 * common.xs(k, axis=1, level=1).mean(axis=1).mean() for k in ["hml", "ihml"]}
    rows.append({"market": "Pooled", **pooled, "years": len(common),
                 "first": int(common.index.min()), "last": int(common.index.max())})
    out = pd.DataFrame(rows)
    out["extra"] = out["ihml"] - out["hml"]

    power = pd.read_csv(f"{OUT}/table_power.csv")
    delta = power[(power["series"] == "delta_goodwill") & (power["market"] == "Pooled")]["mean"].iloc[0]
    extra = out.loc[out["market"] == "Pooled", "extra"].iloc[0]
    breakeven_bp = 1e4 * (delta / 100) / (extra / 100) if extra > 0 else float("nan")
    out["breakeven_bp"] = np.nan
    out.loc[out["market"] == "Pooled", "breakeven_bp"] = breakeven_bp
    out.to_csv(f"{OUT}/table_turnover.csv", index=False)
    json.dump({"pooled_delta": delta, "breakeven_bp": breakeven_bp,
               "ihml_turnover": pooled["ihml"], "hml_turnover": pooled["hml"]},
              open(f"{OUT}/turnover.json", "w"), indent=2)
    print(out.round(2).to_string(index=False))
    print(f"break-even one-way cost: {breakeven_bp:.0f} bp")


if __name__ == "__main__":
    main()
