# Measuring Inequality and Bias in Mortgage Pricing

CS 4824, Fall 2026 — Jack Leddy, Thomas Henning, Yuzhuo Zhang

## Summary of results

We studied **438,863 conventional 30-year home mortgages made in Virginia from 2021 to 2025**, using public Home Mortgage Disclosure Act (HMDA) data. We trained two machine-learning models (linear regression and XGBoost) to predict how much each borrower would be charged above the market benchmark rate, using only financial and location facts about the loan. The models never saw race, sex, or ethnicity. We then compared what borrowers actually paid with what the model predicted for them. **Hispanic or Latino borrowers paid about 0.17 percentage points (16.6 basis points) more than comparable non-Hispanic borrowers**, with a 95% range of 7 to 33 basis points. The gap held up in every robustness check we ran (14.5–17.8 basis points). For a typical $315,000 loan, that is about $31 a month, or roughly $11,000 over 30 years. Across the 25,039 Hispanic or Latino borrowers in the data, it adds up to an estimated **$130–320 million** over the full life of the loans. No other race, sex, or ethnicity group came close to this gap. **These differences do not prove discrimination.** Public HMDA data leaves out credit scores and the exact date each rate was set, and either could explain part of the gap. The pricing inputs can also partly reveal a borrower's demographics on their own (see [Proxy test](#proxy-test-can-the-inputs-reveal-demographics)).

![Which borrower groups paid more than their finances predict?](reports/demographic_gaps_overview.png)

## Contents

- [The question](#the-question)
- [Data](#data)
- [How the analysis works](#how-the-analysis-works)
- [Results in detail](#results-in-detail)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Reproducing the results](#reproducing-the-results)
- [Methodology details](#methodology-details)
- [Sources](#sources)

## The question

Small differences in mortgage pricing add up to large costs over the years of a loan. Previous research has found that borrowers with similar financial risk can still get different prices depending on their demographic group (Bartlett et al., 2022). We asked:

> After accounting for the financial and location facts we can observe, do some demographic groups in Virginia pay more for their mortgages than others?

The original plan is in the [project proposal](docs/project_proposal.pdf), and the results were presented in these [slides](docs/presentation_slides.pdf).

## Data

- **Source:** the public [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/). Lenders are required by law to report these records.
- **Supplied file:** [`data/raw/totalVA_cleaned.csv.gz`](data/raw/) holds 918,502 Virginia loan records with 24 columns (24.3 MB compressed, 190.8 MB uncompressed). It is the only source of loan records. The R script that produced it is kept next to it for reference.
- **Study cohort:** originated, conventional, first-lien, 30-year (360-month) loans on site-built homes with 1–4 units, 2021–2025. After filtering and cleaning, **438,863 loans** remain.
- **What we predict:** the **rate spread**. This is the loan's APR (Annual Percentage Rate, which covers interest and certain fees) minus the Average Prime Offer Rate (APOR), the benchmark rate for a similar loan in the same week. A rate spread of 0.25 means the borrower paid 0.25 percentage points, or **25 basis points**, above the benchmark. 100 basis points equal 1 percentage point.
- **Model inputs:** year, loan amount, income, combined loan-to-value ratio (CLTV), debt-to-income (DTI) category, conforming status, and the latitude/longitude of the loan's census tract.
- **Held out of the models:** race, sex, ethnicity, lender identity, and area demographics. They are used only to *analyze* the models' predictions afterward.

## How the analysis works

1. **Predict a "typical" price.** Two models learn how the inputs above relate to the rate spread:
   - **Linear regression**, a simple baseline that combines the inputs with learned weights.
   - **XGBoost**, many small decision trees added together, each correcting the mistakes of the ones before it. It can capture more complex patterns.
2. **Score every loan with a model that never saw it.** The data is split into five parts (folds). Each loan's prediction comes from a model trained on the other four parts.
3. **Compute each loan's residual:** *actual rate spread − predicted rate spread*. A positive residual means the borrower paid more than the model expected for a loan like theirs.
4. **Compare residuals across groups.** If one group's residuals are consistently higher than a reference group's, that group paid more than its observed finances explain. The reference groups are White borrowers for race, male borrowers for sex, and non-Hispanic borrowers for ethnicity. Uncertainty ranges come from resampling whole lenders.
5. **Check the result.** We re-ran everything without 2023, without location, with outliers included, and with race-balanced training weights. Four extra machine-learning studies look at how the models behave.

## Results in detail

### Model accuracy

XGBoost was slightly more accurate than linear regression and was selected for the main analysis. MAE (mean absolute error) is the average size of a prediction miss.

| Model | MAE (basis points) | RMSE (basis points) |
|---|---:|---:|
| Linear regression | 34.34 | 52.57 |
| XGBoost | **32.88** | **50.46** |

![Prediction error by year](reports/error_by_year.png)

Both models were least accurate in 2023, when mortgage rates were changing quickly. The 2023 data is also unusually sparse: 7,467 loans from 91 lenders, against about 600–700 lenders in other years.

### Demographic differences

Extra rate spread paid compared with the reference group (XGBoost, out-of-fold):

| Group | Loans | Difference (bp) | 95% interval (bp) |
|---|---:|---:|---|
| **Hispanic or Latino** (vs. not Hispanic or Latino) | 25,039 | **+16.65** | [7.06, 33.44] |
| Black or African American (vs. White) | 31,287 | +2.16 | [−2.90, 5.73] |
| Asian (vs. White) | 44,031 | −4.78 | [−7.48, −1.91] |
| Female (vs. male) | 103,537 | −1.60 | [−3.81, −0.21] |

Every group, including smaller ones and intersections such as race × sex, is listed in [`reports/report.md`](reports/report.md) and [`reports/group_comparisons.csv`](reports/group_comparisons.csv).

The median gap for Hispanic or Latino borrowers is smaller than the average gap, about 6.6 bp. Most of the average comes from a smaller set of borrowers who were charged much more than predicted.

**Robustness.** The Hispanic or Latino gap barely changes under each sensitivity fit (XGBoost):

| Scenario | Difference (bp) |
|---|---:|
| Main study | 16.65 |
| Without 2023 | 16.56 |
| Without location inputs | 15.34 |
| Including extreme outliers | 17.79 |
| Race-balanced training weights | 17.60 |

**What it costs.** This is a back-of-the-envelope estimate, made by [`scripts/estimate_lifetime_cost.py`](scripts/estimate_lifetime_cost.py). Each Hispanic or Latino borrower's 30-year payment was recalculated with the gap removed. On average, the gap adds about $12,800 over a full 30-year term, or about $3,000 if the loan is paid off or refinanced after 7 years. Summed across all 25,039 borrowers, that is roughly **$130 million** (using the median gap) to **$320 million** (using the average gap) over the full term. This treats the whole gap as interest, even though the rate spread also includes some fees.

### What drives the predicted price

SHAP values break each prediction into one piece per input, showing how much that input raised or lowered the predicted price for that loan.

![How each loan detail changed the predicted interest rate](reports/ml_extensions/interpret_shap_beeswarm.png)

The amount borrowed matters most. Small loans are predicted to cost more, possibly because fixed lending costs are spread over fewer dollars. The share of the home price borrowed (CLTV) comes next: borrowers with small down payments are predicted to pay more.

### Proxy test: can the inputs reveal demographics?

The models never see demographics, but location and finances can stand in for them. We trained separate models to guess a borrower's group from the pricing inputs alone. An AUC of 0.5 means no better than a coin flip, and 1.0 means a perfect guess.

![Can the pricing inputs guess a borrower's demographics?](reports/ml_extensions/proxy_auc.png)

XGBoost guessed Hispanic or Latino borrowers with an AUC of 0.76 (0.68 without location). Leaving demographics out of a model therefore does not make it blind to them. This is why we also ran the "without location" sensitivity check.

### Spotting officially high-priced loans

Federal rules (Regulation Z) label a first-lien loan "higher-priced" when its rate spread is at least 1.5 points (2.5 for jumbo loans). This applies to 2.1% of loans in the data. Yes/no versions of both models tried to flag these loans:

![Confusion matrices](reports/ml_extensions/high_priced_confusion.png)

XGBoost caught 30% of high-priced loans and linear/logistic regression caught 21%, with ROC AUCs of 0.85 and 0.79. Most high-priced loans cannot be predicted from the public financial inputs alone.

### Model tuning

We checked whether XGBoost was too simple or too complex by varying tree depth and tree count and measuring error on loans the model did not train on.

![XGBoost tree depth](reports/ml_extensions/bias_variance_depth.png)
![XGBoost number of trees](reports/ml_extensions/bias_variance_trees.png)

Depth 8 had the lowest validation error, only about 0.17 bp better than the depth 4 used in the main study. Deeper trees start to memorize the training loans: training error keeps falling while validation error flattens. Adding trees beyond 400 helps very little. The main study's settings are therefore close to the best available.

## Limitations

- **Missing factors.** Credit scores, detailed points and fees, exact rate-lock dates, owner occupancy, fixed-rate status, and loan purpose are not in the public data. Any of them could explain part of a group difference.
- **Historical prices may already contain bias.** The model learns "typical" pricing from the same market it is measuring, so it estimates expected prices, not *fair* ones.
- **Proxies.** Location and finances partly reveal demographics, so group differences can be absorbed into the predictions.
- **Approved loans only.** The data covers loans that were made. It cannot measure who was denied.
- **Coverage.** 2023 is sparse, and statewide completeness of the supplied file is unverified. The R script that produced the file removed incomplete records, and how many cannot be reconstructed.
- **Scope.** Virginia, 2021–2025, conventional 30-year first-lien loans only.

## Repository layout

```
├── README.md                  This file
├── LICENSE                    All rights reserved (see License below)
├── config.json                Paths, cohort years, cross-validation, and model settings
├── pyproject.toml             Package metadata and dependency ranges
├── requirements-lock.txt      Exact tested dependency versions (Python 3.11, Windows)
├── data/
│   └── raw/                   Supplied HMDA loan file + the R script that produced it
├── docs/                      Project proposal and presentation slides
├── loanfair/                  Python package with all the analysis code
│   ├── references.py          Downloads Census tract coordinates and CFPB APOR benchmarks
│   ├── prepare.py             Filters the cohort, cleans fields, adds coordinates
│   ├── models.py              Linear regression and XGBoost pipelines
│   ├── train.py               Cross-validation, sensitivity fits, lender-held-out and temporal checks
│   ├── analysis.py            Residual comparisons, intervals, report and charts
│   ├── compare.py             Compare a single borrower against historical pricing
│   ├── ml_extensions.py       Runner for the four extension studies below
│   ├── bias_variance.py       Study 1: tree depth and tree count tuning
│   ├── high_priced.py         Study 2: classify Regulation Z higher-priced loans
│   ├── proxy_test.py          Study 3: can the inputs reveal demographics?
│   ├── interpretability.py    Study 4: SHAP explanation of XGBoost
│   ├── ml_shared.py           Helpers shared by the extension studies
│   ├── common.py, cli.py      Config loading, logging, and command-line handling
├── scripts/                   One command per pipeline stage (see below)
├── reports/                   Final results: report.md, charts, and CSV tables
│   └── ml_extensions/         Charts and tables from the four extension studies
├── examples/                  Sample borrower inputs for compare_loan.py
└── tests/                     Automated tests on synthetic data (no network needed)
```

The pipeline creates three more folders that are not stored in git: `data/reference/` (downloaded Census and APOR files), `data/processed/` (the cleaned cohort), and `artifacts/` (fold predictions, metrics, and the saved model). Running the pipeline rebuilds them.

## Reproducing the results

### Setup

You need Python 3.11 or newer. From the repository root (commands shown for Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

The lock file pins the tested Python 3.11 Windows environment. On another platform, install the declared dependency ranges instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

### Run the full pipeline

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py
```

The first run downloads official Census tract and CFPB APOR reference files. It **never downloads extra loan records**. After that, you can force offline operation:

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --offline
```

The full run trains the main model plus four sensitivity scenarios. For a faster run with the main model only:

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --offline --scenarios primary
```

No GPU or database is needed. Threads, chunk size, bootstrap repetitions, outlier bounds, and XGBoost settings are set in `config.json`.

### Run one stage at a time

| Step | Command | Output |
|---|---|---|
| 1. Download references | `scripts/fetch_references.py` (`--refresh` to re-download) | `data/reference/` |
| 2. Prepare the cohort | `scripts/prepare_data.py` | `data/processed/` |
| 3. Train models | `scripts/train_models.py` | `artifacts/` |
| 4. Analyze groups | `scripts/analyze_fairness.py` | `reports/` |
| 5. Extension studies | `scripts/run_ml_extensions.py` | `reports/ml_extensions/` |
| 6. Lifetime cost estimate | `scripts/estimate_lifetime_cost.py` (add `--output file.json` to save) | Printed table |

Run each one as `.\.venv\Scripts\python.exe scripts/<name>.py`. Every script accepts `--config path/to/config.json`, and paths in the config resolve relative to that file.

The extension studies need step 2 to have run. They take about 6 minutes on an 8-core laptop. Run only some of them with `--parts`:

```powershell
.\.venv\Scripts\python.exe scripts/run_ml_extensions.py --parts proxy interpret
```

| `--parts` name | Source | Question |
|---|---|---|
| `bias_variance` | `loanfair/bias_variance.py` | Is XGBoost too simple or too complex? (tree depth and tree count) |
| `high_priced` | `loanfair/high_priced.py` | Can the models spot Regulation Z higher-priced loans? |
| `proxy` | `loanfair/proxy_test.py` | Can the pricing inputs predict ethnicity or race, with and without location? |
| `interpret` | `loanfair/interpretability.py` | Which inputs drive XGBoost's predictions? (SHAP values) |

Each study file starts with a plain-language explanation. [`reports/ml_extensions/README.md`](reports/ml_extensions/README.md) lists every chart with the study that made it. Study settings have defaults in `loanfair/ml_shared.py` and can be overridden with an `ml_extensions` section in `config.json`. No study uses demographics as a model input.

### Compare a single borrower

```powershell
.\.venv\Scripts\python.exe scripts/compare_loan.py examples/borrower.json --output reports/borrower_result.json
.\.venv\Scripts\python.exe scripts/compare_loan.py examples/borrower_apr.json
```

| JSON field | Meaning |
|---|---|
| `year` | Historical reporting year, 2021–2025 |
| `loan_amount` | Dollars |
| `annual_income` | Annual dollars, converted to HMDA thousands |
| `cltv_percent` | Combined loan-to-value percentage, e.g. `80` |
| `dti` | Exact percentage or public HMDA category; exact values map to public buckets |
| `conforming_status` | `C`, `NC`, `U` (not applicable), or `Missing` |
| `latitude`, `longitude` | Virginia location, preferably tract representative coordinates |
| `census_tract` | Alternative to coordinates; string identifier resolved with the year's geography |

Demographics and lender identity are not needed. The caller must make sure the loan fits the study cohort. Coordinates get a Virginia bounding-box check, not a check against the actual state boundary.

You can optionally provide exactly one of these ways to give actual pricing:

- `actual_rate_spread`, in percentage points.
- `apr` plus the **applicable** `apor`, both percentages.
- `apr`, `rate_set_date`, `fixed_rate: true`, and `loan_term_months: 360` to look up the fixed 30-year APOR automatically. Rate-set dates from 2020–2025 are supported, including locks set in the year before.

Without actual pricing, the command returns the expected spread only. With it, the command also returns the actual spread, the residual in basis points, and where that residual falls among the same year's historical out-of-fold residuals. The percentiles are descriptive. They are not calibrated probabilities, prediction intervals, or discrimination scores. Unsupported years fail, and inputs outside the training ranges produce warnings. Nominal interest rate is never substituted for APR.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests run on synthetic data without network access. They cover cohort filters and reconciliation, column aliases, units, missing-value codes, geography vintages, APOR weeks, offline caching, feature leakage, fold isolation, known residual gaps, small-group handling, p-value correction, all sensitivity fits, serialization, the borrower comparison CLI, and the extension studies.

## Methodology details

### Cohort and cleaning

The cohort requires Virginia geography, activity years 2021–2025, originated loans (`action_taken == 1`), site-built homes with 1–4 units, `Conventional:First Lien`, and a 360-month term. Both conforming and nonconforming conventional loans are included; conforming status does not identify conventional loan type.

The supplied file has 438,865 cohort records before further cleaning. Two rate spreads fall outside the configurable −10 to +20 percentage-point bounds and are excluded, leaving 438,863 records. These bounds are cleaning choices, not regulatory thresholds, and the outlier sensitivity fit includes both records. All eligible tract coordinates matched. Invalid targets, missing essential financial inputs, and unmatched coordinates are reported as separate exclusions. Every source row gets exactly one disposition, recorded in `data/processed/exclusions.csv`. The stable `row_id` is the zero-based position in the source file.

### Field handling

- Public HMDA income is annual income in **thousands of dollars**. Negative or zero incomes are kept by using a signed-log transform. Loan amount uses a log transform.
- DTI stays a public bucket/category, including a Missing category.
- Exemption code `1111` is treated as exempt for CLTV, term, and DTI. Codes 8888 and 9999 are not removed globally because they can be real financial values.
- The legacy `loan_to_value_ratio` column is treated as the renamed public **combined loan-to-value ratio**. MSA aliases normalize to `derived_msa_md`, and ambiguous duplicate aliases fail. Identifiers stay strings.
- Census TIGER 2017 tract coordinates are used for 2021 and TIGER 2020 for 2022–2025, matching FFIEC tract vintages. Coordinates are tract internal points, not property locations. County and MSA identifiers are used for reporting only.

### Models and validation

| Role | Fields |
|---|---|
| Predictors | Year, loan amount, income, CLTV, DTI category, conforming status, latitude, longitude |
| Target | Reported rate spread |
| Analysis only | Race, sex, ethnicity, lender LEI, county/tract/MSA, area demographics, actual interest rate |
| Filters / not used | Product, dwelling category, action, term, preapproval, submission channel, initially payable status |

- Preprocessing is fitted inside each training fold. The linear model standardizes numeric inputs, and both models one-hot encode year, DTI, and conforming status.
- XGBoost uses 400 CPU histogram trees, depth 4, learning rate 0.05, minimum child weight 10, and 0.8 row and column sampling.
- The five folds are stratified by year with a fixed seed, so every residual comes from a model that excluded that record. Model selection uses overall cross-validated MAE, then RMSE. Results for both models stay available. The selected model is refitted on all loans for single-borrower comparisons.
- **Lender-held-out check:** a separate five-fold split keeps each lender (LEI) entirely within one fold, so its loans are predicted only by models that never trained on that lender. It reports MAE/RMSE overall and per year, excludes records without a usable LEI, and does not affect model selection.
- **Temporal check:** train on 2021–2024 and evaluate on 2025 (MAE 39.3 bp linear, 38.9 bp XGBoost). The unseen 2025 year has all-zero one-hot year indicators.
- **Sensitivity fits:** exclude 2023, exclude geography, include target outliers, or apply race-balanced training weights. Weights are calculated inside each training fold, giving equal total weight to each reported known-race category, capped at 10. Joint is a separate category, and unavailable/free-form race keeps weight 1. Evaluation keeps natural group frequencies. Balancing does not establish fairness.

### Statistical comparisons

- Reports include group counts, actual and predicted means, residual means and medians, differences from the reference group, lender-cluster bootstrap confidence intervals, year-adjusted residual regressions with lender-clustered standard errors, and exploratory Welch tests.
- Reference groups are White, Male, Not Hispanic or Latino, and White | Male for intersections.
- Statewide inference requires **100 loans and 20 lenders in each compared group**, including the reference. Small groups, unavailable/free-form demographics, and lender rankings are descriptive only, and lender tables include an `adequate_size` flag.
- Benjamini–Hochberg correction is applied across statewide Welch comparisons within each model, with a separate family for regression p-values. Welch tests ignore clustering. Bootstrap intervals are pointwise, condition on the fitted models, and exclude model-refit and selection uncertainty.
- Annual, lender, county/MSA, intersectional, area-demographic, sensitivity, and model-disagreement tables accompany the main report in `reports/`.

### Benchmark rate (APOR)

APOR charts show actual historical weekly benchmarks, and annual summaries average weekly observations, not loans. APOR is a comparable mortgage APR benchmark, **not a Federal Reserve recommended customer rate**. Historical loans keep their reported spreads because exact rate-set dates and APRs are unavailable, and no loan quarter or weekly benchmark is invented. The official APOR methodology changed in April 2023.

### Reproducibility

SHA-256 fingerprints of the source, processed data, and model are saved with the outputs, together with the configuration and dependency versions. Only load the saved `joblib` model files from trusted sources.

## Sources

- Federal Financial Institutions Examination Council. [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/) and [API documentation](https://ffiec.cfpb.gov/documentation/api/data-browser/)
- [HMDA loan-level field definitions](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/)
- Consumer Financial Protection Bureau. [Rate spread calculator, APOR tables, and methodology](https://ffiec.cfpb.gov/tools/rate-spread)
- [FFIEC Census geography vintages](https://www.ffiec.gov/data/census/overview)
- Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2022). [Consumer-Lending Discrimination in the FinTech Era](https://doi.org/10.1016/j.jfineco.2021.05.047). *Journal of Financial Economics*, 143(1), 30–56.
- Fuster, A., Goldsmith-Pinkham, P., Ramadorai, T., & Walther, A. (2022). [Predictably Unequal? The Effects of Machine Learning on Credit Markets](https://doi.org/10.1111/jofi.13090). *The Journal of Finance*, 77(1), 5–47.
- Das, S., Stanton, R., & Wallace, N. (2023). [Algorithmic Fairness](https://doi.org/10.1146/annurev-financial-110921-125930). *Annual Review of Financial Economics*, 15, 565–593.
- [scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) and [XGBoost: Introduction to boosted trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)

## License

Copyright © 2026 Jack Leddy, Thomas Henning, and Yuzhuo Zhang. **All rights reserved.** This repository is public so the work can be read and reviewed. No permission is granted to copy, modify, distribute, or reuse any part of it without the authors' written permission. See [LICENSE](LICENSE). The HMDA loan data comes from a public U.S. government source and is not covered by this notice.
