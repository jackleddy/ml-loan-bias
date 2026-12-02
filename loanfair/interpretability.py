"""
Extension study 4: Interpretability -- what does the model pay attention to?
============================================================================

WHAT THIS STUDY DOES (in plain language)
    Models can feel like black boxes. This study opens up the XGBoost pricing model
    with SHAP values, so the report can show the model's reasoning and not just its score.

    For every single loan, SHAP splits the model's prediction into pieces: "the
    average loan is predicted at X; this loan's high loan-to-value added +12 bp,
    its income subtracted -3 bp, its location added +5 bp, ..." The pieces always
    add up exactly to the prediction. XGBoost computes these exactly for tree
    models, so no extra library is needed.

    The chart shows every explained loan as one dot per input, so it shows both
    which inputs matter most (rows are sorted by average impact) and in which
    direction high or low values push the predicted price.

    All explanations use held-out loans the model did not train on (one of the main
    study's five folds), with the model trained on the other four folds.

VISUALS PRODUCED (saved in reports/ml_extensions/)
    interpret_shap_beeswarm.png   Every loan's SHAP value per input, colored by input value

TABLES PRODUCED
    interpret_summary.json        Key numbers, used to build the folder's README.md
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from threadpoolctl import threadpool_limits

from .common import log
from .ml_shared import FRIENDLY_NAMES, load_primary, output_dir, save_figure, settings, write_part_summary
from .models import CATEGORICAL_FEATURES, make_model
from .train import fold_assignments

PART = "interpret"

# Numeric raw columns used to color the beeswarm dots (high value = yellow, low = purple).
RAW_VALUE_FOR = {
    "log_loan_amount": "loan_amount", "signed_log_income": "income",
    "combined_loan_to_value_ratio": "combined_loan_to_value_ratio",
    "latitude": "latitude", "longitude": "longitude",
}


# Jargon-free row labels for the per-loan chart, meant for first-time readers.
PLAIN_NAMES = {
    "log_loan_amount": "Amount borrowed",
    "combined_loan_to_value_ratio": "Share of home price borrowed",
    "signed_log_income": "Borrower's income",
    "debt_to_income_ratio": "Borrower's debt vs. income",
    "activity_year": "Year the loan was made",
    "latitude": "Location (north–south)",
    "longitude": "Location (east–west)",
    "conforming_loan_limit": "Under standard loan-size limit?",
}


def original_feature(encoded_name):
    """
    Map an encoded column name back to the input it came from. The preprocessing step
    renames columns, e.g. "numeric__log_loan_amount" or "categorical__activity_year_2023"
    (one yes/no column per year). Both map back to one input: "log_loan_amount", "activity_year".
    """
    kind, _, rest = encoded_name.partition("__")
    if kind == "categorical":
        for column in CATEGORICAL_FEATURES:
            if rest.startswith(column + "_"):
                return column
    return rest


def shap_values(model, loans):
    """
    Return a table of SHAP values in basis points: one row per loan, one column per
    original input. Yes/no columns from the same input (e.g. every year) are added
    together so each input gets a single number per loan.
    """
    encoded = np.asarray(model[:-1].transform(loans), dtype=float)  # every pipeline step except the model
    names = model.named_steps["preprocessing"].get_feature_names_out()
    booster = model.named_steps["model"].get_booster()
    # pred_contribs=True asks XGBoost for exact SHAP values. The last column is the
    # "bias" (the average prediction), which we drop.
    contributions = booster.predict(xgb.DMatrix(encoded), pred_contribs=True)[:, :-1]
    table = pd.DataFrame(contributions * 100, columns=[original_feature(n) for n in names], index=loans.index)
    return table.T.groupby(level=0).sum().T


def run(config):
    """Fit XGBoost, explain its predictions with SHAP, save the chart, and return the key numbers."""
    s = settings(config)
    output = output_dir(config)
    data = load_primary(config)

    # Train on four folds and explain loans from the fifth (held-out) fold.
    folds = fold_assignments(data, config)
    training, holdout = data[folds != 0], data[folds == 0]
    sample = holdout.sample(min(s["interpret_sample"], len(holdout)), random_state=config["seed"])
    log(f"Interpretability: training on {len(training):,} loans, explaining {len(sample):,} held-out loans")
    model = make_model("xgboost", config)
    with threadpool_limits(limits=config["n_jobs"]):
        model.fit(training, training.rate_spread)

    # ---- SHAP values ----------------------------------------------------------------
    shap = shap_values(model, sample)
    # Average size of each input's effect; used to sort the chart's rows (biggest on top).
    importance = shap.abs().mean().sort_values()

    # Beeswarm-style strip plot. Each dot is one loan; its horizontal position
    # is how much that input pushed the loan's predicted price up (right) or down (left).
    # Written for readers with no background: plain labels, and the x-axis is in
    # percentage points of interest (SHAP bp / 100) rather than basis points.
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rng = np.random.default_rng(config["seed"])
    for row, feature in enumerate(importance.index):
        jitter = rng.uniform(-0.3, 0.3, len(shap))
        raw = RAW_VALUE_FOR.get(feature)
        if raw:
            # Color by where the loan's value ranks among all loans (0 = lowest, 1 = highest).
            color = sample[raw].rank(pct=True).to_numpy()
            points = ax.scatter(shap[feature] / 100, row + jitter, c=color, cmap="viridis", vmin=0, vmax=1, s=2, alpha=0.5, rasterized=True)
        else:
            ax.scatter(shap[feature] / 100, row + jitter, color="gray", s=2, alpha=0.3, rasterized=True)
    ax.set_yticks(range(len(importance)), [PLAIN_NAMES.get(f, FRIENDLY_NAMES.get(f, f)) for f in importance.index])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.1f}" if x else "0")
    ax.set_xlabel("Change to the predicted interest rate, in percentage points\n"
                  "(example: +0.5 means a 6.0% rate became 6.5%)")
    fig.suptitle("How Each Loan Detail Changed the Predicted Interest Rate", fontsize=14, fontweight="bold")
    ax.set_title("Each dot is one loan.  Dots right of the line: this detail raised the rate.  "
                 "Left of the line: it lowered the rate.", fontsize=9.5, color="dimgray")
    bar = fig.colorbar(points, ax=ax, ticks=[0, 1])
    bar.solids.set_alpha(1)
    bar.ax.set_yticklabels(["Lowest", "Highest"])
    bar.set_label("Dot color: how large this detail was for that loan,\ncompared with other loans (gray = a category, not a number)")
    save_figure(fig, output / "interpret_shap_beeswarm.png")

    # ---- Key numbers for the summary ------------------------------------------------
    findings = {
        "explained_loans": len(sample),
        "shap_mean_abs_bp": importance.sort_values(ascending=False).astype(float).to_dict(),
    }
    figures = {
        "interpret_shap_beeswarm.png": "Each loan's SHAP value per input, colored by the input's value",
    }
    write_part_summary(config, PART, "4. Interpretability (what the model pays attention to)", figures, findings)
    return findings
