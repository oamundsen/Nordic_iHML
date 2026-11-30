"""
Figures of the factors, firms per year and data coverage.

    python figures.py

Writes ../03_results/figures/.
"""
import io
import os
import contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hml as h
from report_numbers import series, setup, quiet
from window import clip_years

OUT = "../03_results/figures"
os.makedirs(OUT, exist_ok=True)
LABEL = {"oslo": "Norway", "stockholm": "Sweden", "copenhagen": "Denmark"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 10, "font.family": "DejaVu Sans"})


def hml_vs_ihml():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    lines = [("book_equity", "HML", dict(color="0.25", lw=1.6, ls="-")),
             ("ibook_equity_dnone", r"$iHML$, $D = 0$", dict(color="#c0392b", lw=1.2, ls="--")),
             ("ibook_equity_dgoodwill", r"$iHML$, $D = GDWL$", dict(color="#c0392b", lw=1.6, ls="-")),
             ("ibook_equity_dall", r"$iHML$, $D =$ all intangibles",
              dict(color="#1f77b4", lw=1.6, ls=":"))]
    for ax, m in zip(axes, LABEL):
        d = pd.concat({tag: series(m, tag) for tag, _, _ in lines}, axis=1).dropna()
        for tag, lab, st in lines:
            c = np.log1p(d[tag]).cumsum()
            c = pd.concat([pd.Series([0.0], index=[d.index[0] - 1]), c])
            ax.plot(c.index.to_timestamp(), c.values, label=lab, **st)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(LABEL[m])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Cumulative log return")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_hml_vs_ihml.pdf")
    plt.close(fig)


def firms_per_year():
    counts = {}
    for m in LABEL:
        p = setup(m)
        be = p["sheets"]["book_equity_annual"].assign(sort_year=lambda d: d["fiscal_year"] + 1)
        firm = quiet(h.bm_from_book_equity, be, p["june_cap"], p["master"], p["dec_cap"],
                     size_cap=p["june_all"])
        counts[LABEL[m]] = clip_years(firm).groupby("sort_year")["company"].nunique()
    c = pd.DataFrame(counts)
    c.index.name = "formation_year"
    c.to_csv("../03_results/report/firms_per_year.csv")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for lab, col, mk in [("Norway", "0.25", "o"), ("Sweden", "#c0392b", "s"),
                         ("Denmark", "#1f77b4", "^")]:
        s = c[lab].dropna()
        ax.plot(s.index, s.values, color=col, marker=mk, ms=3.5, lw=1.4, label=lab)
    ax.set_xlabel("Formation year (June)")
    ax.set_ylabel("Firms entering the sort")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_firms_per_year.pdf")
    plt.close(fig)
    return c


def intangible_coverage():
    """Share of firms in the sort that report SG&A and R&D for fiscal year t-1."""
    import robustness as rb
    keys = ["sort_year", "company"]
    rows = []
    for m, lab in LABEL.items():
        rb.set_market(m.upper())
        rb.apply({})
        p = rb.prepared(m.upper(), {})
        _, _, adj = rb.firms(p, "goodwill")
        firms = clip_years(adj[keys].drop_duplicates())
        for sheet, col, name in [("sga_annual", "sga_expense", "sga"), ("rd_annual", "rd_expense", "rd")]:
            x = p["sheets"][sheet][["symbol", "fiscal_year", col]].dropna()
            if name == "rd":
                x = x[x[col] > 0]
            x = x.merge(p["master"][["symbol", "company"]], on="symbol")
            rep = x.assign(sort_year=x["fiscal_year"] + 1)[keys].drop_duplicates().assign(has=1)
            f = firms.merge(rep, on=keys, how="left")
            share = f.groupby("sort_year")["has"].apply(lambda s: s.notna().mean())
            for y, v in share.items():
                rows.append({"market": lab, "formation_year": int(y), "item": name, "share": v})
    c = (pd.DataFrame(rows).pivot_table(index="formation_year", columns=["item", "market"],
                                        values="share"))
    flat = c.copy()
    flat.columns = [f"{i}_{mk}" for i, mk in flat.columns]
    flat.to_csv("../03_results/report/intangible_coverage.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, item, title in [(axes[0], "sga", "SG\\&A reported"), (axes[1], "rd", "R\\&D reported")]:
        for lab, col, mk in [("Norway", "0.25", "o"), ("Sweden", "#c0392b", "s"),
                             ("Denmark", "#1f77b4", "^")]:
            s = c[(item, lab)].dropna() * 100
            ax.plot(s.index, s.values, color=col, marker=mk, ms=3, lw=1.4, label=lab)
        if item == "sga":
            ax.axhline(50, color="black", lw=0.8, ls="--")
        ax.set_title(title.replace("\\", ""))
        ax.set_xlabel("Formation year (June)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Per cent of firms in the sort")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_intangible_coverage.pdf")
    plt.close(fig)
    return flat


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["hml_vs_ihml", "firms_per_year", "intangible_coverage"]
    for w in which:
        out = globals()[w]()
        if out is not None:
            print(out.round(3).to_string())
