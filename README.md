# Code: Intangible Capital and the Value Premium in Norway, Sweden and Denmark

Python code that builds the HML and iHML factors for Norway, Sweden and
Denmark from Datastream/Worldscope data and computes the results reported in
the thesis.

## Requirements

Python 3.10 or newer, and the packages in `requirements.txt`:

    pip install -r requirements.txt

`DatastreamPy` is only needed to download the data.

## Folders

    01_data/      input data (not included, see below)
    02_code/      the scripts; run them from this folder
    03_results/   output, created by the scripts

## Data

The Datastream data are licensed and not included. The scripts expect these
files in `01_data/`:

    OSLO_core_raw_data.xlsx, STOCKHOLM_core_raw_data.xlsx, COPENHAGEN_core_raw_data.xlsx
    STOCKHOLM_extra.xlsx
    norway_universe.csv, sweden_universe.csv, denmark_universe.csv
    risk_free.xlsx
    benchmarks/odegaard_norway_pricing_factors_monthly.csv
    benchmarks/jkp_{nor,swe,dnk}_be_me_monthly_vw.csv

The benchmark files are the Norwegian factors from Bernt Arne Ødegaard's
website and the HML factors from Jensen, Kelly and Pedersen
(jkpfactors.com).

To download the data yourself, set your Datastream credentials as
environment variables (never in the code):

    setx DS_USERNAME "your_id"
    setx DS_PASSWORD "your_password"

then run:

    python extract_datastream.py     #once per market; set MARKET and UNIVERSE at the top
    python pull_missing.py           #adds items missing from the workbooks, all markets
    python parse_new_data.py         #reshapes the extra Norwegian pull (SG&A, book-equity items)
    python parse_ff5.py OSLO         #profitability and investment items; repeat per market
    python parse_ff5.py riskfree     #risk-free rates -> risk_free_monthly.csv

## Running the analysis

From `02_code/`, in this order:

    python sweep.py                                  #HML and iHML, all deductions
    python robustness.py grid OSLO                   #robustness specifications
    python robustness.py grid STOCKHOLM
    python robustness.py grid COPENHAGEN
    python robustness.py incidence OSLO              #firm and industry decomposition
    python robustness.py incidence STOCKHOLM
    python robustness.py incidence COPENHAGEN
    python robustness.py shares OSLO                 #size of the reporter sub-samples
    python robustness.py shares STOCKHOLM
    python robustness.py shares COPENHAGEN
    python factors.py                                #control factors (MKT, SMB, UMD, RMW, CMA)
    python report_numbers.py results pooled concentration data
    python figures.py
    python report_numbers.py extras
    python controls.py                               #spanning regressions
    python report_numbers.py appendix
    python tables.py                                 #robustness, components, reporters
    python turnover.py
    python figures_extra.py

## Scripts

| Script | What it does |
|---|---|
| `hml.py` | Data cleaning, intangible capital, book-to-market and the 2x3 sort. All other scripts use it. |
| `window.py` | The common sample window, July 1990 to March 2026. |
| `sweep.py` | Builds HML and iHML under each deduction (none, goodwill, all intangibles) and the matched pairs. |
| `robustness.py` | Robustness specifications, the reporter sub-samples and the firm/industry decomposition. |
| `factors.py` | Market, size, momentum, profitability and investment factors. |
| `controls.py` | Regressions on CAPM, FF3+MOM and FF5+MOM. |
| `report_numbers.py` | Summary statistics, pooled estimates, power, sample counts and appendix tables. |
| `tables.py` | Robustness, components and reporter sub-sample tables. |
| `turnover.py` | Annual turnover of HML and iHML. |
| `figures.py`, `figures_extra.py` | The figures. |
| `extract_datastream.py`, `pull_missing.py`, `parse_new_data.py`, `parse_ff5.py` | Download and reshape the data. |

## Output

- `03_results/sweep/`: monthly factor returns. Each file starts with the settings that produced it.
- `03_results/robustness/`: monthly returns for each robustness specification.
- `03_results/controls/`: monthly control factors.
- `03_results/report/`: the tables (CSV) and `numbers.json`, which holds the other numbers quoted in the text.
- `03_results/figures/`: the figures (PDF).

All statistics use the common window in `window.py`. The factor files keep
each market's full history.
