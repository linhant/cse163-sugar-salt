# Comparing Sugar and Salt in Packaged and Generic Foods

Linh-An Tran, CSE 163 final project.

Compares sugar and salt per 100 g between packaged foods (Open Food Facts) and generic
foods (TempoLife / USDA) in nine food categories, with permutation tests, bootstrap
confidence intervals, a Holm correction, and robustness checks. The report explains
the methods and results.

## Files

| File | What it does |
|---|---|
| `data_processing.py` | Loads, filters, cleans, and labels both datasets (packaged / generic / unclear, food category, form). Run as a script to filter the full Open Food Facts export down to `data/off_filtered.csv`. |
| `eda.py` | Exploratory data analysis: dataset sizes, missing data, seven-number summaries, assumption checks, and the EDA charts. |
| `analysis.py` | Answers the research questions: permutation tests, bootstrap confidence intervals, Holm correction, the source and within-TempoLife checks, robustness checks, and the forest plots. |
| `test_eda.py` | Tests for `data_processing.py` and `eda.py` (19 test functions). |
| `test_analysis.py` | Tests for `analysis.py` (11 test functions). |
| `cse163_utils.py` | A small `assert_equals` used by both test files. |
| `test_data/` | Small sample files used by the tests. |
| `results/` | Text and CSV outputs (created by `eda.py` and `analysis.py`). |
| `figures/` | Charts as PNG and interactive HTML (created by `eda.py` and `analysis.py`). |

## Setup

Python 3.10 or newer, then install the libraries:

```
python3 -m pip install pandas numpy plotly kaleido scipy flake8
```

`kaleido` saves the PNG copies of the charts (it uses Google Chrome; if it reports that
Chrome is missing, run `plotly_get_chrome`). `scipy` 1.15 or newer is needed for the
statistical tests.

## Data

Create a `data/` folder next to the scripts and put two files in it:

1. **TempoLife** (868 KB): download `tempolife-foods.csv` from
   https://zenodo.org/records/22208174 and save it as `data/tempolife-foods.csv`.
   (Food nutrition data from TempoLife, tempolife.app, CC BY 4.0.)
2. **Open Food Facts** (about 1.5 GB; do not unzip it): download
   https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz
   and save it as `data/en.openfoodfacts.org.products.csv.gz`.

Neither data file is in this repository because of GitHub's file size limits.
Open Food Facts is updated daily, so a newer export will give slightly different counts
than the report (which used the export downloaded on November 18, 2026: 4,921,304 rows).

## Running

From the project folder, run these in order:

```
python3 data_processing.py   # filters Open Food Facts -> data/off_filtered.csv (a few minutes)
python3 eda.py               # EDA tables -> results/eda_summary.txt, EDA charts -> figures/
python3 analysis.py          # tests -> results/test_results.csv and results/test_summary.txt,
                             # forest plots -> figures/ (about 2-3 minutes)
python3 test_eda.py          # prints "All tests passed!"
python3 test_analysis.py     # prints "All analysis tests passed!"
flake8 *.py
```

`data_processing.py` only needs to run once. Every number and figure in the report comes
from the files these scripts write to `results/` and `figures/`. The statistical tests use
a fixed random seed, so rerunning gives identical results.

## Where each result in the report comes from

| Report item | Script | Output file |
|---|---|---|
| EDA numbers (sizes, missing data, summaries) | `eda.py` | `results/eda_summary.txt` |
| Figures 2 and 3 (box plots) | `eda.py` | `figures/combined_sugar_box.png`, `figures/combined_salt_box.png` |
| Appendix B figures | `eda.py` | `figures/tempolife_*.png`, `figures/off_*.png` |
| Tables 2a, 2b, 3a, 3b and Appendix A | `analysis.py` | `results/test_results.csv` (readable version: `results/test_summary.txt`) |
| Figure 1 | `analysis.py` | `figures/main_comparison_forest.png` |
| Figure 4 | `analysis.py` | `figures/source_check_forest.png` |
| Figure 5 | `analysis.py` | `figures/sensitivity_forest.png` |

The interactive HTML charts in `figures/` are created when you run the scripts but are not
in the repository, because some are larger than GitHub allows.
