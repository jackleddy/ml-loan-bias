"""Tests for the machine-learning extension studies (loanfair/ml_extensions.py and the four study files)."""
from pathlib import Path

import pandas as pd

from loanfair.high_priced import high_priced_label
from loanfair.interpretability import original_feature
from loanfair.ml_extensions import PARTS, run
from loanfair.ml_shared import read_part_summaries
from loanfair.prepare import prepare


def test_high_priced_label_uses_conforming_and_jumbo_cutoffs():
    data = pd.DataFrame({"conforming_loan_limit": ["C", "C", "NC", "NC"], "rate_spread": [1.49, 1.5, 2.49, 2.5]})
    assert high_priced_label(data).tolist() == [0, 1, 0, 1]


def test_encoded_names_map_back_to_inputs():
    assert original_feature("numeric__log_loan_amount") == "log_loan_amount"
    assert original_feature("categorical__activity_year_2023") == "activity_year"
    assert original_feature("categorical__debt_to_income_ratio_20%-<30%") == "debt_to_income_ratio"
    assert original_feature("categorical__conforming_loan_limit_NC") == "conforming_loan_limit"


def test_all_extension_studies_run_and_index_every_chart(config, raw_loans, references, monkeypatch):
    # Make some synthetic loans high-priced so the yes/no study has both answers.
    raw_loans.loc[raw_loans.index % 8 == 0, "rate_spread"] = "2.8"
    # "Joint" is a group name under both race and ethnicity; charts must keep them apart.
    raw_loans.loc[raw_loans.index % 7 == 0, ["derived_race", "derived_ethnicity"]] = "Joint"
    raw_loans.to_csv(config["input"], index=False, compression="gzip")
    prepare(config)
    config["ml_extensions"] = {
        "bias_variance_folds": 2, "depths": [1, 2], "tree_counts": [2, 4], "interpret_sample": 200,
    }
    run(config)
    output = Path(config["report_dir"]) / "ml_extensions"
    summaries = read_part_summaries(config)
    assert {s["part"] for s in summaries} == set(PARTS)
    index = (output / "README.md").read_text(encoding="utf-8")
    for summary in summaries:
        for figure in summary["figures"]:
            assert (output / figure).stat().st_size > 0, figure
            assert figure in index
