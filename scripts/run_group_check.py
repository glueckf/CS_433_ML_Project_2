"""Check whether the simple rule leaves any platform or LLM worse off (#10).

The ethics section asks whether saving money hurts one group of questions.
For every platform and every LLM, this script compares the simple rule's
picks with two fixed options: always D3, the best fixed option on the 185
train and validation questions, and always direct. It uses the rule's
out-of-fold picks, because validation has only 2 INFER questions and 34
questions in total. Ranges come from resampling whole questions.

Run from the repository root with ``python -m scripts.run_group_check``.
It takes a few seconds and writes ``results/group_check.csv``.
"""

from __future__ import annotations

import pandas as pd

from mlproject.baselines import fixed_policy, rule_held_out_policy
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import bootstrap_group_means, chosen_rows
from scripts.run_method_a import RESULTS_DIR

D3_ACTION = ACTIONS[2]


def group_differences(development: pd.DataFrame) -> pd.DataFrame:
    """Brier of the rule minus each fixed option, per platform and per LLM.

    Args:
        development: Train and validation rows of the core table.

    Returns:
        One row per group, with ``group`` (``source`` or ``model``), its
        ``value``, the number of contexts ``n`` and, for ``vs_D3`` and
        ``vs_direct``, the mean difference and its 95% range. Positive means
        the rule is worse than the fixed option.
    """
    rule = chosen_rows(development, rule_held_out_policy(development))
    rows = rule[["model", "question_id", "source", "brier"]].copy()
    for name, action in (("vs_D3", D3_ACTION), ("vs_direct", DIRECT_ACTION)):
        fixed = chosen_rows(development, fixed_policy(development, action))
        fixed = fixed.set_index(["model", "question_id"])["brier"]
        key = pd.MultiIndex.from_frame(rows[["model", "question_id"]])
        rows[name] = rows["brier"].to_numpy() - fixed.loc[key].to_numpy()

    tables = []
    for by in ("source", "model"):
        table = bootstrap_group_means(rows, by=by, metrics=["vs_D3", "vs_direct"])
        tables.append(table.rename_axis("value").reset_index().assign(group=by))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """Print the per-group table and save it to ``results/``."""
    development = select_split(load_core(), "train", "validation")
    table = group_differences(development)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "group_check.csv", index=False)
    with pd.option_context("display.float_format", "{:+.3f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
