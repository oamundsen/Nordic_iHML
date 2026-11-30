"""
The remaining figures.

    python figures_extra.py [NAME ...]
    python figures_extra.py --list

Writes ../03_results/figures/.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from report_numbers import series, ann, power
from window import FIRST_SORT, LAST_SORT

OUT = "../03_results/figures"
REP = "../03_results/report"
ROB = "../03_results/robustness"
MARKETS = {"oslo": "Norway", "stockholm": "Sweden", "copenhagen": "Denmark"}
COLOR = {"Norway": "0.25", "Sweden": "#c0392b", "Denmark": "#1f77b4", "Pooled": "black"}
MARKER = {"Norway": "o", "Sweden": "s", "Denmark": "^", "Pooled": "D"}
DED = [("none", "Nothing deducted"), ("goodwill", "Goodwill deducted"),
       ("all", "All intangibles deducted")]
DED_COLOR = {"none": "#9ecae1", "goodwill": "#4292c6", "all": "#08519c"}
IFRS = pd.Period("2006-07", "M")
US_EFFECT = 2.11
INK, MUTED = "#191919", "0.45"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.4", "axes.labelcolor": INK,
                     "xtick.color": "0.3", "ytick.color": "0.3"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.pdf")


def nw_se(x, lags=6):
    """Annualised Newey-West standard error of the mean."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(s / n) * 1200)


def pooled(kind):
    """Equal-weighted average of the three markets on common months."""
    if kind == "delta":
        parts = {lab: series(m, "ibook_equity_dgoodwill") - series(m, "book_equity_matched_dgoodwill")
                 for m, lab in MARKETS.items()}
    else:
        parts = {lab: series(m, "ibook_equity_dnone") - series(m, "ibook_equity_dall")
                 for m, lab in MARKETS.items()}
    return pd.concat(parts, axis=1).dropna().mean(axis=1)


TP = None


def tp(name, sample):
    """Mean and standard error from table_pooled.csv."""
    global TP
    if TP is None:
        TP = pd.read_csv(f"{REP}/table_pooled.csv")
    r = TP[(TP["series"] == name) & (TP["sample"] == sample)]
    if r.empty:
        raise KeyError(f"{name} / {sample} not in table_pooled.csv")
    return float(r["mean"].iloc[0]), float(r["se"].iloc[0])


def check(label, mine, theirs, tol=0.01):
    if abs(mine - theirs) > tol:
        raise AssertionError(f"{label}: figure {mine:.3f} vs table {theirs:.3f}")


def nice_name(s):
    """Format a company name for the figures."""
    small = {"AND": "&", "OF": "of", "THE": "the"}
    s = str(s).split("|")[0].strip()
    return " ".join(small.get(w, w if len(w) <= 3 else w.title()) for w in s.split())


def rolling_delta(years=5):
    w = years * 12
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    panels = [("delta", "delta_goodwill",
               "(a) Adjusted minus standard factor, goodwill deducted"),
              ("gap", "gap_none_all",
               "(b) Deduction gap: nothing minus all intangibles deducted")]
    for ax, (kind, tname, title) in zip(axes, panels):
        p = pooled(kind)
        check(f"{tname} full", ann(p), tp(tname, "full")[0])
        x, m, lo, hi = [], [], [], []
        for i in range(w, len(p) + 1):
            s = p.iloc[i - w:i]
            mu, se = ann(s), nw_se(s)
            x.append(s.index[-1].to_timestamp())
            m.append(mu)
            lo.append(mu - 1.96 * se)
            hi.append(mu + 1.96 * se)
        ax.fill_between(x, lo, hi, color="#4292c6", alpha=0.18, lw=0,
                        label="95% confidence band")
        ax.plot(x, m, color="#08519c", lw=1.8, label=f"{years}-year rolling mean")
        for a, b, lab in [(p.index.min(), IFRS - 1, "pre_ifrs"), (IFRS, p.index.max(), "ifrs")]:
            v = tp(tname, lab)[0]
            ax.hlines(v, a.to_timestamp(), b.to_timestamp(), colors=INK, linestyles="--", lw=1)
            at, ha, dx = (a, "left", 0) if lab == "pre_ifrs" else (b, "left", 3)
            ax.annotate(f"mean {v:.2f}" if lab == "pre_ifrs" else f"{v:.2f}",
                        (at.to_timestamp(), v), xytext=(dx, 4), ha=ha,
                        textcoords="offset points", fontsize=7, color=INK)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(IFRS.to_timestamp(), color=MUTED, lw=0.9, ls=":")
        ax.text(IFRS.to_timestamp(), ax.get_ylim()[1], " IFRS", va="top", fontsize=7, color=MUTED)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Percentage points a year")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_rolling_delta")


def ifrs_deductions():
    groups = ["Norway", "Sweden", "Denmark", "Pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    wbar = 0.26
    for ax, (sample, title) in zip(axes, [("pre_ifrs", "Before July 2006"),
                                          ("ifrs", "From July 2006")]):
        x = np.arange(len(groups))
        for j, (ded, lab) in enumerate(DED):
            vals = [tp(f"delta_{ded}" + ("" if g == "Pooled" else f"_{g}"), sample) for g in groups]
            means = np.array([v[0] for v in vals])
            ses = np.array([v[1] for v in vals])
            ax.bar(x + (j - 1) * wbar, means, wbar * 0.9, color=DED_COLOR[ded], label=lab,
                   yerr=1.96 * ses, error_kw=dict(lw=0.8, capsize=2, ecolor="0.35"))
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(US_EFFECT, color=INK, lw=0.8, ls="--")
        ax.text(-0.55, US_EFFECT, "US estimate", fontsize=7, va="bottom", ha="left")
        ax.set_xticks(x, groups)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("iHML minus HML, percentage points a year")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_ifrs_deductions")


def firm_contributions(top=8):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (m, lab) in zip(axes, MARKETS.items()):
        f = pd.read_csv(f"{ROB}/{m}_incidence_firms.csv")
        f = f.reindex(f["post_ifrs_pp"].abs().sort_values(ascending=False).index).head(top)
        f = f.iloc[::-1]
        y = np.arange(len(f))
        ax.barh(y, f["post_ifrs_pp"], color=COLOR[lab], height=0.62)
        ax.set_yticks(y, [nice_name(c) for c in f["company"]])
        for yi, v in zip(y, f["post_ifrs_pp"]):
            ax.text(v, yi, f" {v:.2f} " if v >= 0 else f" {v:.2f} ", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7, color=INK)
        total = tp(f"gap_none_all_{lab}", "ifrs")[0]
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{lab}: gap {total:.2f} pp a year from July 2006", loc="left")
        ax.set_xlabel("Contribution, percentage points a year")
        lim = max(abs(f["post_ifrs_pp"]).max() * 1.6, 0.5)
        ax.set_xlim(-lim if (f["post_ifrs_pp"] < 0).any() else 0, lim)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig_firm_contributions")


SPECS = [("baseline", "Baseline"),
         ("june", "Market equity from June"),
         ("min10", "At least ten firms per portfolio"),
         ("big_breakpoints", "Breakpoints from big firms"),
         ("financials", "Financial firms included"),
         ("firm_weights", "Whole-firm weights"),
         ("delist_0", "Delisting return 0%"),
         ("delist_100", "Delisting return −100%"),
         ("delta_rd_010", r"$\delta_R = 0.10$"),
         ("delta_rd_030", r"$\delta_R = 0.30$"),
         ("delta_o_015", r"$\delta_O = 0.15$"),
         ("delta_o_025", r"$\delta_O = 0.25$"),
         ("theta_020", r"$\theta = 0.20$"),
         ("theta_050", r"$\theta = 0.50$"),
         ("sga_gross", "SG&A including R&D"),
         ("coverage", "Years with SG&A coverage ≥ 50%"),
         ("ex_ericsson", "Without Ericsson")]
BREAKS = {"delist_100", "sga_gross"}


def robustness_dots():
    t = pd.read_csv(f"{REP}/table_robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True, sharex=True)
    ypos = {k: len(SPECS) - 1 - i for i, (k, _) in enumerate(SPECS)}
    n_alt = n_sig = 0
    for ax, lab in zip(axes, MARKETS.values()):
        d = t[t["market"] == lab].set_index("spec")
        for k, _ in SPECS:
            if k not in d.index or pd.isna(d.loc[k, "delta"]):
                continue
            v, tv = d.loc[k, "delta"], d.loc[k, "delta_t"]
            se = abs(v / tv) if tv != 0 else np.nan
            base = k == "baseline"
            ax.errorbar(v, ypos[k], xerr=1.96 * se, fmt=MARKER[lab], ms=5 if base else 4,
                        color="black" if base else COLOR[lab],
                        mfc="black" if base else "white", mew=1.2, elinewidth=1, capsize=0)
            if not base:
                n_alt += 1
                n_sig += abs(tv) > 1.96
        for k in BREAKS:
            ax.axhline(ypos[k] - 0.5, color="0.8", lw=0.6)
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(US_EFFECT, color=INK, lw=0.8, ls="--")
        ax.set_title(lab, loc="left")
        ax.set_xlabel("iHML minus HML, pp a year (95% CI)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks([ypos[k] for k, _ in SPECS], [lab for _, lab in SPECS])
    axes[-1].text(US_EFFECT, len(SPECS) - 0.4, " US estimate", fontsize=7, va="bottom")
    fig.tight_layout()
    save(fig, "fig_robustness")
    print(f"   alternative estimates: {n_alt}, with |t| > 1.96: {n_sig}")


def power_curve():
    pw = pd.read_csv(f"{REP}/table_power.csv")
    pw = pw[pw["series"] == "delta_goodwill"].set_index("market")
    mu = np.linspace(0, 8, 241)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for lab in ["Norway", "Sweden", "Denmark", "Pooled"]:
        se = pw.loc[lab, "se"]
        pr = [power(u, se) for u in mu]
        ax.plot(mu, pr, color=COLOR[lab], lw=2.0 if lab == "Pooled" else 1.3,
                ls="-" if lab == "Pooled" else "--", label=f"{lab} (s.e. {se:.2f})")
    se_m = pw.loc[["Norway", "Sweden", "Denmark"], "se"]
    ax.annotate(f"One market\n(s.e. {se_m.min():.2f}–{se_m.max():.2f})",
                (5.2, power(5.2, se_m.mean())), xytext=(14, -18), textcoords="offset points",
                fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    ax.annotate("Three markets pooled", (3.3, power(3.3, pw.loc["Pooled", "se"])),
                xytext=(-95, 8), textcoords="offset points", fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.axvline(US_EFFECT, color=INK, lw=0.8, ls=":")
    ax.text(US_EFFECT, 1.02, "US estimate", fontsize=7, ha="center", va="bottom")
    ax.axhline(0.8, color=MUTED, lw=0.7, ls=":")
    ax.text(0.05, 0.81, "80%", fontsize=7, color=MUTED, va="bottom")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("True difference, percentage points a year")
    ax.set_ylabel("Probability of rejecting a zero difference")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig_power")


def hml_cumulative():
    try:
        num = json.load(open(f"{REP}/numbers.json"))
        peak, trough = pd.Period(num["swe_peak"], "M"), pd.Period(num["swe_trough"], "M")
    except (OSError, KeyError):
        peak, trough = pd.Period("1994-02", "M"), pd.Period("2000-03", "M")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.axvspan(peak.to_timestamp(), trough.to_timestamp(), color="0.92", lw=0)
    ax.text(peak.to_timestamp(), 0.02, f" Swedish drawdown\n {peak}–{trough}",
            transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED, va="bottom")
    for m, lab in MARKETS.items():
        s = series(m, "book_equity")
        c = np.log1p(s).cumsum()
        c = pd.concat([pd.Series([0.0], index=[s.index[0] - 1]), c])
        ax.plot(c.index.to_timestamp(), c.values, color=COLOR[lab], lw=1.5,
                marker=MARKER[lab], markevery=36, ms=3.5, label=lab)
        ax.annotate(lab, (c.index[-1].to_timestamp(), c.values[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=7, va="center", color=INK)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Cumulative log return")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_hml_cumulative")


def deduction_diagram():
    parts = [("tang", "Tangible book equity", "0.82", None),
             ("gw", "Goodwill", "#f2a600", None),
             ("acq", "Acquired intangibles", "#00b894", None),
             ("dev", "Capitalised development", "#f47230", None),
             ("int", "Estimated intangible\ncapital (INT)", "#257de0", "///")]
    val = {"tang": 50, "gw": 14, "acq": 10, "dev": 8, "int": 30}
    bars = [("Reported\nbook equity", ["tang", "gw", "acq", "dev"], r"$B$"),
            ("Nothing\ndeducted", ["tang", "gw", "acq", "dev", "int"], r"$B + INT$"),
            ("Goodwill\ndeducted", ["tang", "acq", "dev", "int"], r"$B - GDWL + INT$"),
            ("All intangibles\ndeducted", ["tang", "int"], r"$B - \mathrm{all} + INT$")]
    spec = {k: (lab, col, hatch) for k, lab, col, hatch in parts}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    width = 0.55
    xpos = [0, 1, 2.35, 3.35]
    for i, (name, comps, formula) in zip(xpos, bars):
        bottom = 0
        for k in comps:
            lab, col, hatch = spec[k]
            ax.bar(i, val[k], width, bottom=bottom, color=col, hatch=hatch,
                   edgecolor="white", lw=1.5)
            short = {"tang": "Tangible", "gw": "Goodwill", "acq": "Acquired",
                     "dev": "Cap. dev.", "int": "INT"}[k]
            ax.text(i, bottom + val[k] / 2, short, ha="center", va="center", fontsize=7,
                    color="white" if k == "int" else INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none") if k == "int" else None)
            bottom += val[k]
        ax.text(i, bottom + 2, formula, ha="center", va="bottom", fontsize=8)
    y0 = val["tang"] + val["gw"] + val["acq"]
    y1 = y0 + val["dev"] + val["int"]
    ax.annotate("", xy=(1 + width / 2 + 0.06, y0), xytext=(1 + width / 2 + 0.06, y1),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.9))
    ax.text(1 + width / 2 + 0.1, (y0 + y1) / 2,
            "the same spending\ncan appear in both", fontsize=7, va="center", color=INK)
    ax.set_xticks(xpos, [b[0] for b in bars])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 125)
    ax.set_xlim(-0.5, xpos[-1] + 0.5)
    handles = [Rectangle((0, 0), 1, 1, fc=spec[k][1], hatch=spec[k][2], ec="white")
               for k, *_ in parts]
    ax.legend(handles, [spec[k][0] for k, *_ in parts], frameon=False, fontsize=7,
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Illustrative amounts", loc="left", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_deductions_diagram")


def sort_diagram():
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    cols = ["Low\n(below 30th pct.)", "Mid", "High\n(above 70th pct.)"]
    rows = ["Small\n(below median size)", "Big\n(above median size)"]
    fill = {0: "#fdd0a2", 1: "white", 2: "#c6dbef"}
    for r, rl in enumerate(rows):
        for c in range(3):
            y = 1 - r
            ax.add_patch(Rectangle((c, y), 1, 1, fc=fill[c], ec="0.35", lw=1))
            ax.text(c + 0.5, y + 0.5, ["S", "B"][r] + ["L", "M", "H"][c],
                    ha="center", va="center", fontsize=11, color=INK)
        ax.text(-0.08, 1.5 - r, rl, ha="right", va="center", fontsize=8)
    for c, cl in enumerate(cols):
        ax.text(c + 0.5, 2.08, cl, ha="center", va="bottom", fontsize=8)
    ax.text(1.5, 2.55, "Book-to-market", ha="center", fontsize=8, color=MUTED)
    ax.text(0.5, -0.14, "Short (growth)", ha="center", va="top", fontsize=7, color=INK)
    ax.text(2.5, -0.14, "Long (value)", ha="center", va="top", fontsize=7, color=INK)
    ax.text(1.5, -0.45,
            r"$\mathrm{HML} = \frac{1}{2}(SH + BH) - \frac{1}{2}(SL + BL)$" + "\n"
            r"$\mathrm{SMB} = \frac{1}{3}(SL + SM + SH) - \frac{1}{3}(BL + BM + BH)$",
            ha="center", va="top", fontsize=9, linespacing=1.8)
    ax.set_xlim(-1.3, 3.2)
    ax.set_ylim(-1.25, 2.75)
    ax.axis("off")
    save(fig, "fig_sort_diagram")


def industry_bars():
    t = pd.read_csv(f"{REP}/sector_table.csv", header=[0, 1], index_col=0)
    t = t[t.index.notna() & (t.index.astype(str) != "ind")].astype(float)
    order = list(t.index)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, sharex=True)
    for ax, lab in zip(axes, ["Norway", "Sweden", "Denmark"]):
        v = t[(lab, "value")].reindex(order)
        y = np.arange(len(v))
        ax.barh(y, v.values, color=COLOR[lab], height=0.62)
        for yi, x in zip(y, v.values):
            if x >= 10:
                ax.text(x + 0.8, yi, f"{x:.0f}", va="center", fontsize=7, color=INK)
        ax.set_title(lab, loc="left")
        ax.set_xlabel("Share of market value, per cent")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(np.arange(len(order)), order)
    fig.tight_layout()
    save(fig, "fig_industries")


def ericsson_groups():
    import io
    import contextlib
    import hml as h
    import robustness as rb
    from report_numbers import KEYS
    with contextlib.redirect_stdout(io.StringIO()):
        rb.set_market("STOCKHOLM")
        rb.apply({})
        p = rb.prepared("STOCKHOLM", {})
        plain, _, adj = rb.firms(p, "none")
        a = h.assign_portfolios(plain).set_index(KEYS)["value_group"]
        b = h.assign_portfolios(adj).set_index(KEYS)["value_group"]
    e = pd.concat([a, b], axis=1, keys=["conv", "adj"]).xs("ERICSSON", level="company")
    e = e[(e.index >= FIRST_SORT) & (e.index <= LAST_SORT)]
    full = e.dropna()
    print(f"   Low under HML: {(full.conv == 'Low').sum()}, of which moved: "
          f"{((full.conv == 'Low') & (full.adj != 'Low')).sum()}; "
          f"Mid under HML: {(full.conv == 'Mid').sum()}, of which to High: "
          f"{((full.conv == 'Mid') & (full.adj == 'High')).sum()}")
    years = list(range(int(e.index.min()), int(e.index.max()) + 1))
    shade = {"Low": "#c6dbef", "Mid": "#6baed6", "High": "#08519c"}
    letter = {"Low": "L", "Mid": "M", "High": "H"}
    fig, ax = plt.subplots(figsize=(10, 1.9))
    for r, (col, rlab) in enumerate([("conv", "HML (reported book equity)"),
                                     ("adj", "iHML (nothing deducted)")]):
        yb = 1 - r
        for x, yr in enumerate(years):
            g = e[col].get(yr) if yr in e.index else None
            if isinstance(g, str):
                ax.add_patch(Rectangle((x, yb), 0.92, 0.85, fc=shade[g], ec="none"))
                ax.text(x + 0.46, yb + 0.42, letter[g], ha="center", va="center", fontsize=6,
                        color="white" if g == "High" else INK)
            else:
                ax.add_patch(Rectangle((x, yb), 0.92, 0.85, fc="white", ec="0.85", lw=0.6))
        ax.text(-0.4, yb + 0.42, rlab, ha="right", va="center", fontsize=7)
    step = 4
    for x, yr in enumerate(years):
        if yr % step == 0:
            ax.text(x + 0.46, -0.15, str(yr), ha="center", va="top", fontsize=6.5, color="0.3")
    handles = [Rectangle((0, 0), 1, 1, fc=shade[g]) for g in ["Low", "Mid", "High"]]
    ax.legend(handles, ["Low B/M (growth)", "Middle", "High B/M (value)"], frameon=False,
              fontsize=7, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.set_xlim(-0.2, len(years))
    ax.set_ylim(-0.5, 2.0)
    ax.axis("off")
    ax.text(len(years) / 2, -0.55, "Formation year (June)", ha="center", va="top", fontsize=7)
    save(fig, "fig_ericsson")


FIGURES = {
    "sort_diagram": "the two-by-three sort",
    "deduction_diagram": "what each deduction removes",
    "industry_bars": "industry composition",
    "hml_cumulative": "cumulative HML",
    "power_curve": "power of the test",
    "rolling_delta": "rolling difference and deduction gap",
    "ifrs_deductions": "difference by deduction, before and after IFRS",
    "firm_contributions": "firms behind the deduction gap",
    "robustness_dots": "robustness estimates",
    "ericsson_groups": "Ericsson's book-to-market group by year",
}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--list"]:
        for k, v in FIGURES.items():
            print(f"{k:20s} {v}")
        sys.exit(0)
    for name in (args or list(FIGURES)):
        print(f"-- {name}")
        globals()[name]()
