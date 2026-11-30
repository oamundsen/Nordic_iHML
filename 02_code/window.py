"""
Common sample window for all three markets: July 1990 to March 2026.
"""
import pandas as pd

START = pd.Period("1990-07", freq="M")
END = pd.Period("2026-03", freq="M")
FIRST_SORT, LAST_SORT = 1990, 2025
START_ID = START.year * 12 + START.month
END_ID = END.year * 12 + END.month


def clip(s):
    """Series or frame with a monthly PeriodIndex -> rows inside the window."""
    return s[(s.index >= START) & (s.index <= END)]


def clip_years(df, col="sort_year"):
    """Firm-level rows -> formation years inside the window."""
    return df[(df[col] >= FIRST_SORT) & (df[col] <= LAST_SORT)]


def clip_fiscal(df, col="fiscal_year"):
    """Accounting rows -> fiscal years that feed a sort inside the window."""
    return df[(df[col] >= FIRST_SORT - 1) & (df[col] <= LAST_SORT - 1)]


def clip_dates(df, col="date"):
    """Rows with a monthly Period column -> rows inside the window."""
    return df[(df[col] >= START) & (df[col] <= END)]


def clip_ym(df):
    """Rows with year and month columns -> rows inside the window."""
    mid = df["year"] * 12 + df["month"]
    return df[(mid >= START_ID) & (mid <= END_ID)]
