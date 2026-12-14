"""One router for all five LLMs, one per LLM, or one that never saw the LLM (#18)?

Run from the repository root:

    python -m scripts.run_per_llm

Every router so far learns from all five LLMs together and sees the LLM only
as an input. Here method A and the simple rule are also trained once per LLM,
each on that LLM's rows only. A router per LLM can learn that routing pays off
for one LLM and not for another, but it has a fifth of the data to learn from.

The third layout leaves the LLM out: the router trains on the other four
LLMs and is scored on the fifth. If it still works there, it has learned a
general rule about when routing pays off, not a quirk of one LLM. It sees
the left-out LLM as none of the four it knows.

Everything is scored on held-out cross-validation folds of the 185 train and
validation questions, as in #12. Validation alone has only 34 questions per
LLM, too few to compare anything. Method A keeps the settings #12 chose for
it, and both routers pick on Brier alone (``lam=0``), like the simple rule's
threshold does.

The table goes to ``results/per_llm.csv``: Brier and cost per LLM and router,
and how much the per-LLM and left-out versions change the Brier compared
with the shared one, with a bootstrap range and the range over five fold
seeds. The figure, one panel per LLM, goes to
``reports/figures/per_llm_frontier``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlproject.baselines import choose_threshold, fixed_policy, threshold_router
from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, MODELS, load_core, select_split
from mlproject.evaluation import (
    bootstrap_draws,
    evaluate_policy,
    frontier,
    select_actions,
)
from mlproject.methods import (
    fit_outcome_models,
    fit_per_llm,
    predict_action_scores,
    predict_per_llm,
)
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    STYLE,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate, leave_one_llm_out, question_folds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# The best size per estimator from results/method_a_cv.csv (#12): one model
# per option, CSV features only.
METHOD_A = {
    "A, ridge": partial(
        fit_outcome_models,
        estimator="ridge",
        per_option=True,
        settings={"alpha": 100.0},
    ),
    "A, random forest": partial(
        fit_outcome_models,
        estimator="random_forest",
        per_option=True,
        settings={"min_samples_leaf": 10},
    ),
    "A, gradient boosting": partial(
        fit_outcome_models,
        estimator="gradient_boosting",
        per_option=True,
        settings={"max_depth": 2},
    ),
}
LAYOUTS = ("shared", "per LLM", "left out")
# The first seed gives the table's estimates and the figure. The others only
# show how much the result moves when the questions fall into other folds.
FOLD_SEEDS = RANDOM_SEED + np.arange(5)
# Wide enough that even DeepSeek, where routing costs a fraction of a cent,
# ends at always direct.
LAMBDAS = np.r_[0.0, np.geomspace(0.1, 1_000, 40)]
N_BOOT = 2_000
# Drawn in the figure. The forest predicted the Brier best in #12.
SHOWN = "A, random forest"


def method_a_scores(development: pd.DataFrame, fit, layout: str, folds) -> pd.DataFrame:
    """Held-out scores of method A in one of the ``LAYOUTS``."""
    predict = predict_action_scores
    if layout == "per LLM":
        fit = partial(fit_per_llm, fit)
        predict = partial(predict_per_llm, predict_action_scores)
    if layout == "left out":
        folds = leave_one_llm_out(development, folds)
    held_out, _ = cross_validate(development, fit, predict, folds)
    return held_out


def rule_policy(development: pd.DataFrame, layout: str, folds) -> pd.Series:
    """Held-out picks of the simple rule in one of the ``LAYOUTS``.

    Every threshold is chosen on the training part of its fold only. Left
    out, that part has no rows of the LLM the threshold is used for.
    """
    if layout == "left out":
        folds = leave_one_llm_out(development, folds)
    policies = []
    for train_positions, check_positions in folds:
        train = development.iloc[train_positions]
        check = development.iloc[check_positions]
        if layout != "per LLM":
            policies.append(threshold_router(check, choose_threshold(train)))
            continue
        for llm, rows in check.groupby("model"):
            threshold = choose_threshold(train[train["model"] == llm])
            policies.append(threshold_router(rows, threshold))
    return pd.concat(policies)


def held_out_policies(development: pd.DataFrame, seed: int):
    """Picks at ``lam=0`` of every router and layout, on folds from ``seed``.

    Returns:
        ``(policies, scores)``. ``policies`` maps ``(router, layout)`` to the
        held-out picks. ``scores`` maps the same keys to method A's held-out
        score tables, for drawing curves.
    """
    folds = question_folds(development, seed=seed)
    policies, scores = {}, {}
    for layout in LAYOUTS:
        policies["simple rule", layout] = rule_policy(development, layout, folds)
        for name, fit in METHOD_A.items():
            scores[name, layout] = method_a_scores(development, fit, layout, folds)
            policies[name, layout] = select_actions(scores[name, layout], lam=0)
    return policies, scores


def only(policy: pd.Series, llm: str | None) -> pd.Series:
    """The picks for one LLM, or all picks if ``llm`` is None."""
    if llm is None:
        return policy
    return policy[policy.index.get_level_values("model") == llm]


def per_llm_table(development: pd.DataFrame, runs: list[dict]) -> pd.DataFrame:
    """Brier and cost per LLM, router and layout, and the change from shared.

    ``runs`` holds the policies of every fold seed, the first one first.
    """
    rows = []
    for llm in [*MODELS, None]:
        data = development if llm is None else development[development["model"] == llm]
        label = llm or "all LLMs"
        for action in ACTIONS:
            metrics = evaluate_policy(data, fixed_policy(data, action))
            rows.append(
                {"llm": label, "router": ACTION_LABELS[action], "layout": "", **metrics}
            )
        first = {f"{r}|{lay}": only(p, llm) for (r, lay), p in runs[0].items()}
        estimates, draws = bootstrap_draws(data, first, n_boot=N_BOOT)
        for router, layout in runs[0]:
            key = f"{router}|{layout}"
            row = {"llm": label, "router": router, "layout": layout}
            row.update(estimates.loc[key])
            if layout != "shared":
                shared = f"{router}|shared"
                diff = draws[key, "brier"] - draws[shared, "brier"]
                by_seed = [
                    evaluate_policy(data, only(run[router, layout], llm))["brier"]
                    - evaluate_policy(data, only(run[router, "shared"], llm))["brier"]
                    for run in runs
                ]
                row["brier_vs_shared"] = row["brier"] - estimates.loc[shared, "brier"]
                row["brier_vs_shared_low"] = np.quantile(diff, 0.025)
                row["brier_vs_shared_high"] = np.quantile(diff, 0.975)
                row["brier_vs_shared_seed_min"] = min(by_seed)
                row["brier_vs_shared_seed_max"] = max(by_seed)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_panels(development: pd.DataFrame, policies: dict, scores: dict):
    """One cost-quality panel per LLM, plus one for all LLMs together."""
    colors = {
        "shared": OTHER_COLORS[1],
        "per LLM": OTHER_COLORS[2],
        "left out": OTHER_COLORS[3],
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), layout="constrained")
        for ax, llm in zip(axes.flat, [*MODELS, None], strict=True):
            data = (
                development if llm is None else development[development["model"] == llm]
            )
            curves, points, styles = {}, {}, {}
            for layout in LAYOUTS:
                rows = scores[SHOWN, layout]
                rows = rows if llm is None else rows[rows["model"] == llm]
                curves[f"{SHOWN}, {layout}"] = frontier(data, rows, LAMBDAS)
                rule = evaluate_policy(data, only(policies["simple rule", layout], llm))
                points[f"simple rule, {layout}"] = rule
                styles[f"{SHOWN}, {layout}"] = {"color": colors[layout]}
                styles[f"simple rule, {layout}"] = {
                    "color": colors[layout],
                    "marker": "*",
                    "markersize": 9,
                    "markeredgecolor": "white",
                }
            for action in ACTIONS:
                fixed = evaluate_policy(data, fixed_policy(data, action))
                points[ACTION_LABELS[action]] = fixed
            plot_frontier(curves=curves, points=points, styles=styles, ax=ax)
            ax.get_legend().remove()
            ax.set_title(llm or "all LLMs")
            ax.set_xlabel("Mean agent cost (USD)")
            ax.set_ylabel("Mean Brier")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
        fig.suptitle(
            "Routers shared, per LLM, or trained without the LLM, held-out folds"
        )
    return fig


def main() -> None:
    """Cross-validate every layout on every fold seed, then write table and figure."""
    development = select_split(load_core(), "train", "validation")
    runs, first_scores = [], None
    for seed in FOLD_SEEDS:
        policies, scores = held_out_policies(development, int(seed))
        runs.append(policies)
        if first_scores is None:
            first_scores = scores
        print(f"fold seed {seed} done", flush=True)

    table = per_llm_table(development, runs)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "per_llm.csv", index=False)
    shown = table[table["layout"].isin(["per LLM", "left out"])]
    shown = shown.set_index(["llm", "router", "layout"])
    print("\nBrier minus shared, held-out, lam=0:")
    print(
        shown[
            [
                "brier_vs_shared",
                "brier_vs_shared_low",
                "brier_vs_shared_high",
                "brier_vs_shared_seed_min",
                "brier_vs_shared_seed_max",
            ]
        ]
        .round(4)
        .to_string()
    )

    fig = plot_panels(development, runs[0], first_scores)
    path = save_figure(fig, "per_llm_frontier")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
