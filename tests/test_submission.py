import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from mlproject.baselines import rule_scores, threshold_router
from mlproject.config import SUBMISSION_TEMPLATE_CSV
from mlproject.data import DIRECT_ACTION, select_split
from mlproject.submission import (
    PREDICTED_COLUMNS,
    TEMPLATE_KEYS,
    check_submission,
    fill_submission,
)


def toy_template(test: pd.DataFrame) -> pd.DataFrame:
    """A template like the real one: the test rows' keys and empty columns."""
    template = test[TEMPLATE_KEYS].copy()
    for column in PREDICTED_COLUMNS:
        template[column] = np.nan
    return template


@pytest.fixture
def toy_submission(toy_core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = select_split(toy_core, "train", "validation")
    test = select_split(toy_core, "test")
    template = toy_template(test)
    # Toy test disagreement: a/q4 and b/q4 are both 0, so both stay direct.
    scores = rule_scores(development, test, 0.15)
    policy = threshold_router(test, 0.15)
    return fill_submission(template, scores, policy), template


def test_filled_template_passes_the_check(toy_submission) -> None:
    submission, template = toy_submission
    check_submission(submission, template)
    assert submission.columns.tolist() == template.columns.tolist()
    picked = submission.loc[submission["policy_score"] == 1, "action"]
    assert (picked == DIRECT_ACTION).all()
    assert len(picked) == 2


def test_check_finds_a_missing_row(toy_submission) -> None:
    submission, template = toy_submission
    with pytest.raises(ValueError, match="rows differ"):
        check_submission(submission.iloc[1:], template)


def test_check_finds_empty_and_impossible_values(toy_submission) -> None:
    submission, template = toy_submission
    broken = submission.copy()
    broken.loc[0, "predicted_brier"] = np.nan
    broken.loc[1, "predicted_agent_cost"] = -0.01
    broken.loc[2, "policy_score"] = 1.0
    with pytest.raises(ValueError) as error:
        check_submission(broken, template)
    message = str(error.value)
    assert "empty values" in message
    assert "negative" in message
    assert "exactly one pick" in message


@requires_data
def test_real_template_has_the_expected_shape() -> None:
    template = pd.read_csv(SUBMISSION_TEMPLATE_CSV)
    # 215 test contexts (43 questions times 5 LLMs) with 3 options each.
    assert len(template) == 645
    assert template.groupby(["model", "question_id"]).size().eq(3).all()
    assert template[PREDICTED_COLUMNS].isna().all(axis=None)
