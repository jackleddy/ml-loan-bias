"""
Extension study 2: Classification -- "Was this a high-priced loan?"
==================================================================

WHAT THIS STUDY DOES (in plain language)
    The main study predicts a NUMBER (how much extra a borrower paid above the
    benchmark rate). This study asks a simpler YES/NO question instead:
    "Was this loan officially high-priced?"

    Federal rules (Regulation Z, "higher-priced mortgage loans") already define the
    cutoff for first-lien loans: a loan is high-priced when its rate spread is
      * 1.5 percentage points or more for conforming loans ("C"), or
      * 2.5 percentage points or more for larger, non-conforming "jumbo" loans ("NC").
    About 2% of the loans in this study cross that line, so it is a rare event.

    We train two yes/no models using the same financial and location inputs as the
    main study (never race, sex, or ethnicity):
      * Logistic regression: the yes/no cousin of linear regression.
      * XGBoost classifier: the yes/no version of the main study's XGBoost model.
    Each loan is scored by a model that did NOT see it during training (5-fold
    cross-validation, the same folds as the main study).

    Each model outputs a probability. To turn probabilities into yes/no flags, we
    flag the riskiest loans: exactly as many as were high-priced in the training
    loans. That cutoff is chosen from the training loans only, so it never peeks
    at the loans being scored.

VISUALS PRODUCED (saved in reports/ml_extensions/)
    high_priced_confusion.png         Confusion matrices: counts of right and wrong answers

TABLES PRODUCED
    high_priced_metrics.csv           Overall scores for each model
    high_priced_summary.json          Key numbers, used to build the folder's README.md
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import log
from .ml_shared import MODEL_LABELS, load_primary, output_dir, save_figure, write_part_summary
from .models import make_model
from .train import fold_assignments

PART = "high_priced"

# Regulation Z higher-priced mortgage thresholds for first liens, in percentage points.
HIGH_PRICED_THRESHOLD_PP = {"C": 1.5, "NC": 2.5}

def high_priced_label(data):
    """Return 1 for high-priced loans and 0 otherwise, using the Regulation Z cutoffs above."""
    cutoff = data.conforming_loan_limit.map(HIGH_PRICED_THRESHOLD_PP).fillna(HIGH_PRICED_THRESHOLD_PP["C"])
    return (data.rate_spread >= cutoff).astype(int)


def make_classifier(name, config, geography=True):
    """
    Build a yes/no model that uses exactly the same inputs and preprocessing as the
    main study's pricing models. We build the project's regression pipeline and swap
    its final step for a classifier, so the inputs can never drift apart.
      name="linear"  -> logistic regression
      name="xgboost" -> XGBoost classifier with the main study's tree settings
    """
    pipeline = make_model(name, config, geography)
    if name == "linear":
        classifier = LogisticRegression(max_iter=2000)
    else:
        classifier = XGBClassifier(**config["xgboost"], objective="binary:logistic", tree_method="hist", device="cpu", random_state=config["seed"], n_jobs=config["n_jobs"])
    return pipeline.set_params(model=classifier)


def oof_probabilities(data, label, name, config, geography=True, flag_cutoff=False):
    """
    Score every loan with a model that never saw it ("out-of-fold"), using the same
    year-balanced folds as the main study.

    Returns a table with each loan's row_id, true label, and predicted probability.
    If flag_cutoff=True it also adds a yes/no `flagged` column: within each fold we
    flag the same share of loans as were truly positive in that fold's TRAINING loans.
    """
    folds = fold_assignments(data, config)
    probability = np.full(len(data), np.nan)
    flagged = np.zeros(len(data), dtype=int)
    for fold in range(config["folds"]):
        train_rows, test_rows = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        training, testing = data.iloc[train_rows], data.iloc[test_rows]
        model = make_classifier(name, config, geography)
        with threadpool_limits(limits=config["n_jobs"]):
            model.fit(training, label.iloc[train_rows])
            probability[test_rows] = model.predict_proba(testing)[:, 1]
            if flag_cutoff:
                # Pick the probability cutoff on TRAINING loans only: flag the top X%,
                # where X% is the share of training loans that were truly high-priced.
                base_rate = label.iloc[train_rows].mean()
                cutoff = np.quantile(model.predict_proba(training)[:, 1], 1 - base_rate)
                flagged[test_rows] = (probability[test_rows] >= cutoff).astype(int)
        log(f"  {name}: fold {fold + 1}/{config['folds']}")
    result = pd.DataFrame({"row_id": data.row_id.to_numpy(), "actual": label.to_numpy(), "probability": probability})
    if flag_cutoff:
        result["flagged"] = flagged
    return result


def run(config):
    """Train both yes/no models, measure them, save the chart and tables, and return the key numbers."""
    output = output_dir(config)
    data = load_primary(config)
    label = high_priced_label(data)
    log(f"High-priced classification: {label.sum():,} of {len(data):,} loans are high-priced ({label.mean():.1%})")

    scored, metrics = {}, []
    for name in ["linear", "xgboost"]:
        scored[name] = oof_probabilities(data, label, name, config, flag_cutoff=True)
        result = scored[name]
        tn, fp, fn, tp = confusion_matrix(result.actual, result.flagged, labels=[0, 1]).ravel()
        metrics.append({
            "model": name,
            # ROC AUC: chance a random high-priced loan gets a higher score than a random
            # normal loan. 0.5 = coin flip, 1.0 = perfect.
            "roc_auc": roc_auc_score(result.actual, result.probability),
            # Average precision (PR AUC): area under the precision-recall curve. A coin
            # flip would score the base rate (about 0.02 here), so compare to that.
            "pr_auc": average_precision_score(result.actual, result.probability),
            "base_rate": result.actual.mean(),
            "precision": tp / (tp + fp) if tp + fp else np.nan,  # of flagged loans, share truly high-priced
            "recall": tp / (tp + fn) if tp + fn else np.nan,     # of high-priced loans, share flagged
            "true_negatives": tn, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
        })
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / f"{PART}_metrics.csv", index=False)

    # ---- Chart: confusion matrices ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, result) in zip(axes, scored.items()):
        matrix = confusion_matrix(result.actual, result.flagged, labels=[0, 1])
        # Color each cell by its share of its row, so rows (true answers) are comparable.
        shares = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}\n({shares[i, j]:.1%} of row)", ha="center", va="center", color="white" if shares[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
        ax.set_yticks([0, 1], ["Not high-priced", "High-priced"])
        ax.set(title=MODEL_LABELS[name], xlabel="Model's answer", ylabel="True answer")
    fig.suptitle("Confusion matrices (out-of-fold)")
    save_figure(fig, output / "high_priced_confusion.png")

    # ---- Key numbers for the summary ------------------------------------------------
    by_model = metrics.set_index("model")
    findings = {
        "high_priced_loans": int(label.sum()), "high_priced_share": float(label.mean()),
        "roc_auc": by_model.roc_auc.astype(float).to_dict(), "pr_auc": by_model.pr_auc.astype(float).to_dict(),
        "precision": by_model.precision.astype(float).to_dict(), "recall": by_model.recall.astype(float).to_dict(),
    }
    figures = {
        "high_priced_confusion.png": "Confusion matrices (right and wrong answers), both models",
    }
    write_part_summary(config, PART, "2. High-priced loan classification", figures, findings)
    return findings
