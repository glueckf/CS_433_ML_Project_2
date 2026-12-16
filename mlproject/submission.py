"""Fill the test submission template and check it before it goes to Atin (#21).

The template ``data/submission_template.csv`` has one row per test context and
option (645 rows), with three empty columns: ``predicted_brier``,
``predicted_agent_cost`` and ``policy_score``. We fill all three. The policy
score is 1 for the option our strategy picks and 0 for the other two, so
"pick the highest score" gives our picks.
"""

from __future__ import annotations

import pandas as pd

from mlproject.data import CONTEXT_KEYS

TEMPLATE_KEYS = [*CONTEXT_KEYS, "date", "action"]
PREDICTED_COLUMNS = ["predicted_brier", "predicted_agent_cost", "policy_score"]


def fill_submission(
    template: pd.DataFrame, scores: pd.DataFrame, policy: pd.Series
) -> pd.DataFrame:
    """Fill the template's three empty columns, keeping its rows and order.

    Args:
        template: The submission template as read from csv.
        scores: One row per context and option with ``predicted_brier`` and
            ``predicted_agent_cost``, for example from ``rule_scores()``.
        policy: The picked option per context, indexed by
            ``(model, question_id)``.

    Returns:
        The template with every column filled.
    """
    filled = template.drop(columns=PREDICTED_COLUMNS).merge(
        scores[[*CONTEXT_KEYS, "action", "predicted_brier", "predicted_agent_cost"]],
        on=[*CONTEXT_KEYS, "action"],
        how="left",
        validate="one_to_one",
    )
    picked = policy.reindex(pd.MultiIndex.from_frame(filled[CONTEXT_KEYS]))
    filled["policy_score"] = (picked.to_numpy() == filled["action"]).astype(float)
    return filled[template.columns.tolist()]


def check_submission(submission: pd.DataFrame, template: pd.DataFrame) -> None:
    """Check that the submission is complete and its values make sense.

    All problems are collected and reported together.

    Args:
        submission: The filled template.
        template: The submission template as read from csv.

    Raises:
        ValueError: If a row is missing, moved or added, a value is empty, a
            Brier is outside 0 to 1, a cost is negative, or a context does not
            have exactly one picked option.
    """
    problems: list[str] = []
    if submission.columns.tolist() != template.columns.tolist():
        problems.append(f"columns differ from the template: {submission.columns}")
    elif len(submission) != len(template) or not (
        submission[TEMPLATE_KEYS].astype(str).reset_index(drop=True)
        == template[TEMPLATE_KEYS].astype(str).reset_index(drop=True)
    ).all(axis=None):
        problems.append("rows differ from the template's rows or their order")

    if submission.isna().any(axis=None):
        empty = submission.columns[submission.isna().any()].tolist()
        problems.append(f"empty values in {empty}")
    if not submission["predicted_brier"].between(0, 1).all():
        problems.append("predicted_brier outside 0 to 1")
    if (submission["predicted_agent_cost"] < 0).any():
        problems.append("negative predicted_agent_cost")
    if not submission["policy_score"].isin([0.0, 1.0]).all():
        problems.append("policy_score other than 0 or 1")
    picks = submission.groupby(CONTEXT_KEYS)["policy_score"].sum()
    if not (picks == 1).all():
        problems.append(f"{int((picks != 1).sum())} contexts without exactly one pick")

    if problems:
        raise ValueError("Submission check failed: " + "; ".join(problems))
