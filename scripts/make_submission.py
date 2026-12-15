"""Write the test submission from the frozen final strategy (#21).

Run from the repository root, after ``scripts.freeze_final_strategy``:

    python -m scripts.make_submission

It reads the frozen rule from ``models/final_rule.json`` and does not refit
anything. For every test context the rule picks the direct answer or D3. The
template's three empty columns get filled like this:

* ``policy_score``: 1 for the option the rule picks, 0 for the other two.
* ``predicted_brier``: the option's mean Brier on the fitting data, among the
  contexts on the same side of the threshold (``rule_scores()``).
* ``predicted_agent_cost``: the known direct cost for the direct answer, and
  the option's mean cost for the same LLM on the fitting data otherwise.

``check_submission()`` must pass before the file is written to
``submissions/test_submission.csv``. It takes a few seconds.
"""

from __future__ import annotations

import json

import pandas as pd

from mlproject.baselines import rule_scores, threshold_router
from mlproject.config import FINAL_RULE_JSON, SUBMISSION_TEMPLATE_CSV, SUBMISSIONS_DIR
from mlproject.data import load_core, select_split
from mlproject.evaluation import select_actions
from mlproject.submission import check_submission, fill_submission

OUTPUT = SUBMISSIONS_DIR / "test_submission.csv"


def main() -> None:
    """Fill the template with the frozen rule, check it and write it."""
    rule = json.loads(FINAL_RULE_JSON.read_text())
    core = load_core()
    fit_on = select_split(core, *rule["fit_on"]["splits"])
    test = select_split(core, "test")
    template = pd.read_csv(SUBMISSION_TEMPLATE_CSV)

    threshold = rule["threshold"]
    feature = rule["feature"]
    policy = threshold_router(test, threshold, feature, rule["action_above_threshold"])
    scores = rule_scores(fit_on, test, threshold, feature)
    # Someone who scores the predicted Brier instead of the policy score
    # should get the same picks.
    by_brier = select_actions(scores, lam=0.0)
    if not (by_brier == policy.reindex(by_brier.index)).all():
        raise ValueError("The lowest predicted Brier disagrees with the rule.")

    submission = fill_submission(template, scores, policy)
    check_submission(submission, template)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    submission.to_csv(OUTPUT, index=False)

    print(f"Wrote {OUTPUT}: {len(submission)} rows, threshold {threshold:.4g}")
    print("Picks per LLM:")
    llm = policy.index.get_level_values("model")
    print(pd.crosstab(llm, policy, rownames=["LLM"], colnames=["pick"]).to_string())


if __name__ == "__main__":
    main()
