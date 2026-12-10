"""Method D: choose its settings and test it (issue #15).

Run from the repository root:

    python -m scripts.run_method_d

Method D predicts the best option directly, so each ``lam`` needs its own
model, like method C. The script reuses method C's settings and figures and
does five things:

1. Counts how often each option is best and how often the label is a
   (near-)tie, on the 185 train and validation questions
   (``results/method_d_labels.csv``).
2. Chooses the model size by 5-fold cross-validation on the same questions,
   without and with ``weight_by_margin`` (``results/method_d_cv.csv``,
   ``reports/figures/method_d_fit_check``).
3. Trains the chosen settings on train and draws them on validation
   (``reports/figures/frontier_method_d``).
4. Picks two ``lam`` values on the held-out folds and compares them with the
   simple rule on validation (``results/method_d_validation.csv``).
5. Trains those models again with five seeds, to see how much the seed
   alone changes the result (``results/method_d_seeds.csv``).
"""

from __future__ import annotations

import itertools
from functools import partial

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import pandas as pd

from mlproject.baselines import (
    choose_threshold,
    fixed_policy,
    market_rows,
    threshold_frontier,
    threshold_router,
)
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    evaluate_policy,
    frontier,
    select_actions,
)
from mlproject.methods import (
    best_option_labels,
    fit_cost_sensitive_classifier,
    predict_cost_sensitive_scores,
)
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts.make_frontier_figure import ORACLE_LAMBDAS, rule_thresholds
from scripts.run_method_a import (
    N_BOOT,
    RESULTS_DIR,
    bootstrap_table,
    in_range,
    rule_held_out,
)
from scripts.run_method_c import (
    LAMBDAS,
    SIZE_SETTING,
    SIZES,
    choose_sizes,
    plot_fit_check,
    policy_result,
)

# A margin below this counts as a near-tie.
NEAR_TIE = 0.01
SEEDS = [0, 1, 7, 42, 123]
# Method C's variant columns, plus the weighting.
VARIANT = ["estimator", "new_features", "weight_by_margin"]


def label_table(development: pd.DataFrame) -> pd.DataFrame:
    """Share of each best option, of exact ties and of near-ties, per ``lam``."""
    rows = []
    for lam in LAMBDAS:
        labels = best_option_labels(development, lam)
        shares = labels["label"].value_counts(normalize=True)
        rows.append(
            {
                "lam": lam,
                **{f"share_{a}": shares.get(a, 0.0) for a in ACTIONS},
                "share_exact_tie": (labels["margin"] == 0).mean(),
                "share_near_tie": (labels["margin"] < NEAR_TIE).mean(),
            }
        )
    return pd.DataFrame(rows)


def fit_d(
    train: pd.DataFrame,
    estimator: str,
    new_features: bool,
    size,
    lam: float,
    weight_by_margin: bool,
    seed: int = 42,
):
    """Train method D with one model size at one ``lam``.

    ``int`` is needed because sizes read back from a table are floats.
    """
    return fit_cost_sensitive_classifier(
        train,
        lam=lam,
        estimator=estimator,
        new_features=new_features,
        settings={SIZE_SETTING[estimator]: int(size)},
        weight_by_margin=weight_by_margin,
        seed=seed,
    )


def cross_validation_table(
    development: pd.DataFrame, weight_by_margin: bool
) -> pd.DataFrame:
    """Cross-validate every variant, size and ``lam``, all on the same folds.

    Returns:
        One row per variant, size and ``lam``: Brier, cost and loss on the
        training folds (``train_*``) and on the held-out folds (``held_out_*``).
    """
    folds = question_folds(development)
    rows = []
    for estimator, new_features in itertools.product(SIZES, (False, True)):
        for size, lam in itertools.product(SIZES[estimator], LAMBDAS):
            fit = partial(
                fit_d,
                estimator=estimator,
                new_features=new_features,
                size=size,
                lam=lam,
                weight_by_margin=weight_by_margin,
            )
            held_out, in_sample = cross_validate(
                development, fit, predict_cost_sensitive_scores, folds
            )
            train = policy_result(in_sample, development, lam, per_fold=True)
            check = policy_result(held_out, development, lam, per_fold=False)
            rows.append(
                {
                    "estimator": estimator,
                    "new_features": new_features,
                    "weight_by_margin": weight_by_margin,
                    "size": size,
                    "lam": lam,
                    **{f"train_{key}": value for key, value in train.items()},
                    **{f"held_out_{key}": value for key, value in check.items()},
                }
            )
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def variant_name(estimator: str, new_features: bool, weight_by_margin: bool) -> str:
    """Label such as ``D*, random forest, weighted`` (* = new features)."""
    star = "*" if new_features else ""
    weighted = ", weighted" if weight_by_margin else ""
    return f"D{star}, {estimator.replace('_', ' ')}{weighted}"


def validation_part(core: pd.DataFrame, chosen: pd.DataFrame) -> None:
    """Train the chosen settings on train and test them on validation."""
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    development = select_split(core, "train", "validation")

    threshold = choose_threshold(train)
    rule = threshold_router(validation, threshold)
    rule_cv = rule_held_out(development)
    budgets = {
        "best Brier within the D2 budget": evaluate_policy(
            development, fixed_policy(development, "routed_D2_T2")
        )["cost"],
        "best Brier within the rule's cost": rule_cv["cost"],
    }

    curves, picked_for, settings_of = {}, {}, {}
    policies = {
        "always direct": fixed_policy(validation, DIRECT_ACTION),
        "simple rule": rule,
    }
    for key, rows in chosen.groupby(VARIANT):
        name = variant_name(*key)
        picks, points = {}, []
        for _, row in rows.iterrows():
            model = fit_d(train, *key[:2], row["size"], row["lam"], key[2])
            picks[row["lam"]] = select_actions(
                predict_cost_sensitive_scores(model, validation), lam=0
            )
            points.append(evaluate_policy(validation, picks[row["lam"]]))
        curves[name] = pd.DataFrame(points, index=pd.Index(rows["lam"], name="lam"))

        # Pick lam on the held-out folds, like methods A and C.
        held_out = rows.set_index("lam")[["held_out_brier", "held_out_cost"]]
        held_out.columns = ["brier", "cost"]
        for budget, limit in budgets.items():
            lam = best_within_budget(held_out, limit).name
            label = f"{name}, lam={lam:.3g}"
            policies[label] = picks[lam]
            size = rows.set_index("lam").loc[lam, "size"]
            settings_of[label] = (*key, size, lam)
            # If both budgets pick the same lam, one row serves both.
            picked_for[label] = " and ".join(
                filter(None, [picked_for.get(label), budget])
            )

    estimates, draws = bootstrap_draws(validation, policies, n_boot=N_BOOT)
    table = pd.concat(
        [
            bootstrap_table(estimates, draws, "simple rule", "rule"),
            bootstrap_table(estimates, draws, "always direct", "direct").filter(
                like="_vs_"
            ),
            pd.Series(picked_for, name="picked_for"),
        ],
        axis=1,
    )
    table.to_csv(RESULTS_DIR / "method_d_validation.csv")
    print("\nValidation, Brier with 95% bootstrap ranges:")
    print(
        pd.DataFrame(
            {
                "Brier": table.apply(lambda r: in_range(r, "brier"), axis=1),
                "cost": table["cost"].map("${:.4f}".format),
                "vs. rule": table.apply(lambda r: in_range(r, "brier_vs_rule"), axis=1),
                "vs. direct": table.apply(
                    lambda r: in_range(r, "brier_vs_direct"), axis=1
                ),
            }
        ).to_string()
    )

    seed_table(train, validation, settings_of)

    # One curve per estimator: the variant with the lowest mean held-out loss.
    mean_loss = chosen.groupby(VARIANT)["held_out_loss"].mean()
    best = mean_loss.groupby(level="estimator").idxmin()
    shown = {variant_name(*key): curves[variant_name(*key)] for key in best}
    fixed = {
        ACTION_LABELS[a]: evaluate_policy(validation, fixed_policy(validation, a))
        for a in ACTIONS
    }
    rule_curve = threshold_frontier(validation, rule_thresholds(train, threshold))
    oracle = frontier(
        validation, validation, ORACLE_LAMBDAS, brier_col="brier", cost_col="agent_cost"
    )
    ax = plot_frontier(
        curves={"simple rule": rule_curve, **shown, "oracle (hindsight)": oracle},
        points={
            **fixed,
            "simple rule, threshold from train": evaluate_policy(validation, rule),
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={
            "oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"},
            "simple rule, threshold from train": {
                "color": OTHER_COLORS[0],
                "marker": "*",
                "markersize": 9,
                "markeredgecolor": "white",
            },
        },
    )
    ax.set_title("Method D does not beat the simple rule")
    path = save_figure(ax.figure, "frontier_method_d")
    print(f"Wrote {path} and .png")


def seed_table(
    train: pd.DataFrame, validation: pd.DataFrame, settings_of: dict[str, tuple]
) -> None:
    """Train every validation row again with each seed in ``SEEDS``.

    The spread shows how much of a difference can come from the seed alone.
    """
    rows = []
    for label, (estimator, new_features, weighted, size, lam) in settings_of.items():
        briers = []
        for seed in SEEDS:
            model = fit_d(train, estimator, new_features, size, lam, weighted, seed)
            picks = select_actions(
                predict_cost_sensitive_scores(model, validation), lam=0
            )
            briers.append(evaluate_policy(validation, picks)["brier"])
        rows.append(
            {
                "policy": label,
                "brier_min": min(briers),
                "brier_max": max(briers),
                "brier_spread": max(briers) - min(briers),
            }
        )
    table = pd.DataFrame(rows).set_index("policy")
    table.to_csv(RESULTS_DIR / "method_d_seeds.csv")
    print(f"\nValidation Brier over seeds {SEEDS}:")
    print(table.round(3).to_string())


def main() -> None:
    """Run the five steps of the module docstring."""
    core = load_core()
    development = select_split(core, "train", "validation")
    RESULTS_DIR.mkdir(exist_ok=True)

    labels = label_table(development)
    labels.to_csv(RESULTS_DIR / "method_d_labels.csv", index=False)
    print("\nBest option per lam, and share of (near-)ties:")
    print(labels.round(3).to_string(index=False))

    table = pd.concat(
        [cross_validation_table(development, weighted) for weighted in (False, True)],
        ignore_index=True,
    )
    table.to_csv(RESULTS_DIR / "method_d_cv.csv", index=False)
    # Choose the sizes separately for each weighting.
    chosen = pd.concat(
        [choose_sizes(part) for _, part in table.groupby("weight_by_margin")],
        ignore_index=True,
    )
    print("\nChosen by held-out Brier + lam * cost:")
    print(chosen.round(4).to_string(index=False))

    rule = rule_held_out(development)
    direct = evaluate_policy(development, fixed_policy(development, DIRECT_ACTION))
    references = {
        "simple rule, held-out": rule["brier"],
        "always direct": direct["brier"],
    }
    # Weighting did better in cross-validation, so the figure shows it.
    weighted = table["weight_by_margin"]
    fig = plot_fit_check(
        table[weighted], chosen[chosen["weight_by_margin"]], references
    )
    fig.suptitle("Contexts weighted by margin", fontsize=9)
    path = save_figure(fig, "method_d_fit_check")
    print(f"Wrote {path} and .png")

    validation_part(core, chosen)


if __name__ == "__main__":
    main()
