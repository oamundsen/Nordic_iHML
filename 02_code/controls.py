"""
Regressions of HML and iHML on CAPM, FF3+MOM and FF5+MOM. Each value factor
is regressed on a model that holds the other value factor.

    python controls.py

Writes ../03_results/report/table_controls.csv.
"""
import numpy as np
import pandas as pd

from report_numbers import series
from window import clip

MARKETS = {"oslo": "Norway", "stockholm": "Sweden", "copenhagen": "Denmark"}
RF_COL = {"oslo": "nor", "stockholm": "swe", "copenhagen": "dnk"}
PAIRS = {"goodwill": ("book_equity_matched_dgoodwill", "ibook_equity_dgoodwill"),
         "none": ("book_equity", "ibook_equity_dnone"),
         "all": ("book_equity_matched_dall", "ibook_equity_dall")}
MODELS = {"CAPM": ["MKT_RF"],
          "FF3+MOM": ["MKT_RF", "SMB", "VALUE", "UMD"],
          "FF5+MOM": ["MKT_RF", "SMB5", "VALUE", "RMW", "CMA", "UMD"]}


def nw_ols(y, X, lags=6):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += (1 - k / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    n, p = X.shape
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, b / se, 1 - (1 - r2) * (n - 1) / (n - p), e


def load(market):
    c = pd.read_csv(f"../03_results/controls/controls_{market}.csv")
    c.index = pd.PeriodIndex(c["date"].astype(str), freq="M")
    rf = pd.read_csv("../01_data/risk_free_monthly.csv")
    rf.index = pd.PeriodIndex(rf["month"].astype(str), freq="M")
    c["MKT_RF"] = c["MKT"] - rf[RF_COL[market]]
    return clip(c)


def run():
    rows = []
    for m, lab in MARKETS.items():
        c = load(m)
        for ded, (htag, itag) in PAIRS.items():
            pair = pd.concat({"HML": series(m, htag), "iHML": series(m, itag)}, axis=1)
            data = pd.concat([pair, c[["MKT_RF", "SMB", "SMB5", "UMD", "RMW", "CMA"]]],
                             axis=1).dropna()
            for lhs, other in [("HML", "iHML"), ("iHML", "HML")]:
                for model, regs in MODELS.items():
                    X = data[[other if r == "VALUE" else r for r in regs]]
                    b, t, r2, e = nw_ols(data[lhs].values, X.values)
                    row = {"market": lab, "deduction": ded, "lhs": lhs, "model": model,
                           "start": str(data.index.min()), "end": str(data.index.max()),
                           "months": len(data), "alpha": b[0] * 1200, "alpha_t": t[0],
                           "adj_r2": r2,
                           "appraisal": b[0] * 12 / (e.std(ddof=len(b)) * np.sqrt(12))}
                    for name, bb, tt in zip(regs, b[1:], t[1:]):
                        row[f"b_{name}"], row[f"t_{name}"] = bb, tt
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv("../03_results/report/table_controls.csv", index=False)
    return out


if __name__ == "__main__":
    out = run()
    show = out[out.deduction == "goodwill"][["market", "lhs", "model", "months", "alpha",
                                              "alpha_t", "b_VALUE", "b_RMW", "b_CMA", "b_UMD",
                                              "adj_r2"]]
    print(show.round(2).to_string(index=False))
    print("\nother deductions, iHML alphas:")
    o = out[(out.deduction != "goodwill") & (out.lhs == "iHML")]
    print(o[["market", "deduction", "model", "alpha", "alpha_t"]].round(2).to_string(index=False))
