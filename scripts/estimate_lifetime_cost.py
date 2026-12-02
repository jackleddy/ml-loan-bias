"""
Estimate what the Hispanic or Latino pricing gap costs borrowers over the life of their loans.
==============================================================================================

WHAT THIS SCRIPT DOES (in plain language)
    The main analysis finds that Hispanic or Latino borrowers paid a higher rate
    spread than comparable non-Hispanic borrowers (the "gap", in basis points).
    This script turns that gap into dollars: for every Hispanic or Latino loan in
    the study, it recalculates the monthly payment with the gap removed and adds
    up the difference.

    It reports four versions of the gap:
      * mean    the average gap (the headline number in the report)
      * median  the gap for the typical borrower (smaller: a few borrowers who
                paid far more than predicted pull the average up)
      * low / high  the ends of the 95% lender-cluster interval

    and two holding periods: the full 30-year term, and 7 years (many loans are
    paid off or refinanced well before 30 years).

    This is a back-of-the-envelope estimate. It treats the whole gap as interest,
    although rate spread also includes some fees, and it does not prove
    discrimination (see the README's Limitations section).

HOW TO RUN (from the repository root, after scripts/run_pipeline.py has run)
    .\\.venv\\Scripts\\python.exe scripts/estimate_lifetime_cost.py
    .\\.venv\\Scripts\\python.exe scripts/estimate_lifetime_cost.py --output reports/lifetime_cost.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loanfair.common import DEFAULT_CONFIG, read_config, write_json  # noqa: E402

GROUP, REFERENCE = "Hispanic or Latino", "Not Hispanic or Latino"
SHORT_HOLD_MONTHS = 84  # 7 years


def monthly_payment(principal, annual_rate_percent, months):
    """Standard fixed-rate mortgage payment."""
    rate = np.asarray(annual_rate_percent, dtype=float) / 1200
    with np.errstate(divide="ignore", invalid="ignore"):
        payment = principal * rate / (1 - (1 + rate) ** -months)
    return np.where(rate > 0, payment, principal / months)


def extra_paid(loans, gap_bp, months_held=None):
    """Extra dollars each loan pays because of a rate `gap_bp` basis points higher."""
    term = loans.loan_term.to_numpy(float)
    principal = loans.loan_amount.to_numpy(float)
    rate = loans.interest_rate.to_numpy(float)
    difference = monthly_payment(principal, rate, term) - monthly_payment(principal, rate - gap_bp / 100, term)
    months = term if months_held is None else np.minimum(term, months_held)
    return difference * months


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, help="Also save the results as JSON.")
    args = parser.parse_args()
    config = read_config(args.config)

    # Loans plus each loan's out-of-fold residual from the selected (XGBoost) model.
    loans = pd.read_parquet(Path(config["processed_dir"]) / "loans.parquet")
    residuals = pd.read_parquet(Path(config["artifact_dir"]) / "predictions_primary_xgboost.parquet")[["row_id", "residual_bp"]]
    loans = loans.merge(residuals, on="row_id", validate="one_to_one")
    group = loans[loans.derived_ethnicity.eq(GROUP)]
    reference = loans[loans.derived_ethnicity.eq(REFERENCE)]

    # The report's gap and 95% interval for the same model and comparison.
    comparisons = pd.read_csv(Path(config["report_dir"]) / "group_comparisons.csv")
    row = comparisons.query("model == 'xgboost' and scenario == 'primary' and dimension == 'derived_ethnicity' and group == @GROUP").iloc[0]
    gaps = {
        "mean": float(row.difference_from_reference_bp),
        "median": float(group.residual_bp.median() - reference.residual_bp.median()),
        "low": float(row.ci_low_bp),
        "high": float(row.ci_high_bp),
    }

    results = {"borrowers": len(group), "total_borrowed_usd": float(group.loan_amount.sum()), "gaps": {}}
    print(f"{GROUP} borrowers: {len(group):,}  (total borrowed ${group.loan_amount.sum() / 1e9:,.2f} billion)\n")
    print(f"{'Gap':<8}{'bp':>7}{'Per loan, 30 yr':>18}{'All loans, 30 yr':>19}{'Per loan, 7 yr':>17}{'All loans, 7 yr':>18}")
    for name, gap in gaps.items():
        full, short = extra_paid(group, gap), extra_paid(group, gap, SHORT_HOLD_MONTHS)
        results["gaps"][name] = {
            "gap_bp": gap,
            "full_term": {"mean_per_loan_usd": float(full.mean()), "total_usd": float(full.sum())},
            "seven_years": {"mean_per_loan_usd": float(short.mean()), "total_usd": float(short.sum())},
        }
        print(f"{name:<8}{gap:>7.2f}{full.mean():>18,.0f}{full.sum() / 1e6:>18,.1f}M{short.mean():>17,.0f}{short.sum() / 1e6:>17,.1f}M")

    if args.output:
        write_json(args.output, results)
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
