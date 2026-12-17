import pandas as pd

from scripts.run_six_actions import coverage


def test_coverage_counts_missing_runs_as_zero() -> None:
    # Model b never ran D5 on its test question, model a ran everything.
    rows = [("a", "q1", "train"), ("a", "q2", "test"), ("b", "q1", "train")]
    df = pd.DataFrame(
        [
            (model, question, split, action)
            for model, question, split in rows
            for action in ("direct_D0_T2", "routed_D5_T2")
        ]
        + [("b", "q2", "test", "direct_D0_T2")],
        columns=["model", "question_id", "split", "action"],
    )

    table = coverage(df).set_index(["rows", "model"])

    assert table.loc[("all", "b"), "questions"] == 2
    assert table.loc[("all", "b"), "routed_D5_T2"] == 1
    assert table.loc[("all", "b"), "routed_D2_T1"] == 0
    assert table.loc[("train_validation", "a"), "routed_D5_T2"] == 1
