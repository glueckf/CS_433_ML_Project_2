"""Freeze the final strategy for the test submission (#20).

Run from the repository root:

    python -m scripts.freeze_final_strategy

Our final strategy is the simple rule: answer directly, and escalate to D3
when the direct answer is far from the market. No learned method clearly
beats it, so submitting a learned one would contradict our own results.

The script chooses the rule's threshold with ``choose_threshold()`` on train
and validation together (185 questions). Once nothing is tuned any more, more
data gives a steadier threshold, as suggested in #8. ``short_threshold()``
then shortens it to the fewest decimals that keep the same picks, so every
machine writes the same number. The threshold goes to
``models/final_rule.json``, which is committed and read by
``scripts/make_submission.py``.

The file also holds three checks, so the frozen number never stands alone:

1. The threshold chosen on train only, scored on validation. This is the
   held-out number the report uses.
2. The frozen threshold scored on validation. Validation is part of its
   fitting data here, so this is not a held-out score.
3. The same procedure under 5-fold cross-validation by question, which is
   the honest estimate for a threshold chosen on all 185 questions.

It takes about half a minute, mostly for the cross-validation check.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    rule_held_out,
    short_threshold,
    threshold_router,
)
from mlproject.config import CORE_ACTIONS_CSV, FINAL_RULE_JSON, ROOT
from mlproject.data import DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import evaluate_policy

# The splits the final threshold is chosen on.
FIT_SPLITS = ("train", "validation")


def git_state() -> dict[str, object]:
    """The commit the code ran from, and whether the code differs from it.

    Both are None without git, for example when the code runs from a zip of
    the repository. The frozen rule itself does not depend on them.
    """
    no_git = {"git_commit": None, "code_differs_from_commit": None}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        top = git("rev-parse", "--show-toplevel")
        commit = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain", "--", "mlproject", "scripts")
    except (OSError, subprocess.CalledProcessError):
        return no_git
    # A zip unpacked inside some other repository would report that one's
    # commit, which says nothing about this code.
    if Path(top).resolve() != ROOT.resolve():
        return no_git
    return {"git_commit": commit, "code_differs_from_commit": bool(changes)}


def scores(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Mean Brier, mean agent cost and D3 share of the rule on ``df``."""
    metrics = evaluate_policy(df, threshold_router(df, threshold))
    return metrics_dict(metrics)


def metrics_dict(metrics: pd.Series) -> dict[str, float]:
    """Keep the three numbers we report, rounded for a readable file."""
    return {
        "brier": round(float(metrics["brier"]), 6),
        "cost_usd": round(float(metrics["cost"]), 6),
        "share_D3": round(float(metrics[f"share_{RULE_ACTION}"]), 4),
    }


def freeze() -> dict[str, object]:
    """Choose the final threshold and collect the checks that go with it."""
    core = load_core()
    fit_on = select_split(core, *FIT_SPLITS)
    train = select_split(core, "train")
    validation = select_split(core, "validation")

    # Stored as a short decimal with the same picks, so reruns on different
    # machines write the same file (#55 review).
    threshold = short_threshold(fit_on, choose_threshold(fit_on))
    train_threshold = choose_threshold(train)
    return {
        "strategy": "simple rule",
        "feature": RULE_FEATURE,
        "threshold": threshold,
        "action_above_threshold": RULE_ACTION,
        "action_otherwise": DIRECT_ACTION,
        "chosen_by": (
            "choose_threshold(): lowest mean Brier, ties to lower cost. "
            "Shortened by short_threshold(), same picks."
        ),
        "fit_on": {
            "splits": list(FIT_SPLITS),
            "questions": int(fit_on["question_id"].nunique()),
            "contexts": int(len(fit_on) // fit_on["action"].nunique()),
        },
        "checks": {
            "validation_with_train_threshold": {
                "threshold": train_threshold,
                **scores(validation, train_threshold),
                "note": "threshold chosen on train only. Held out, as in the report.",
            },
            "validation_with_frozen_threshold": {
                **scores(validation, threshold),
                "note": "validation is part of the fitting data. Not held out.",
            },
            "cross_validation": {
                **metrics_dict(rule_held_out(fit_on)),
                "note": "5 folds by question, threshold chosen on the other 4.",
            },
        },
        "data_sha256": hashlib.sha256(CORE_ACTIONS_CSV.read_bytes()).hexdigest(),
        **git_state(),
    }


def main() -> None:
    """Freeze the rule and write it to ``models/final_rule.json``."""
    frozen = freeze()
    FINAL_RULE_JSON.parent.mkdir(exist_ok=True)
    FINAL_RULE_JSON.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"Wrote {FINAL_RULE_JSON}")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
