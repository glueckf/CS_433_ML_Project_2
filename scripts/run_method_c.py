"""Method C: choose its settings and check how well it works (issue #14).

Run from the repository root:

    python -m scripts.run_method_c

Method C looks at every pair of options and predicts which one is better
after the cost penalty. The option that wins the most pairs gets picked.
Because ``lam`` decides who wins a pair, every ``lam`` needs its own model.

This script first chooses the settings with cross-validation on the 185 train
and validation questions, as decided in #8. Method A was chosen by how well it
predicts the Brier score. Method C predicts no Brier score, so we judge it by
the options it picks: their mean ``Brier + lam * cost`` on the held-out fold.
For every variant, model size and ``lam``, the table in
``results/method_c_cv.csv`` has that number on the training folds and on the
held-out fold. The over/underfitting figure is
``reports/figures/method_c_fit_check``.

Then it refits the chosen settings on train and draws method C on validation,
next to the baselines, in ``reports/figures/frontier_method_c``. At two
values of ``lam``, both picked on the held-out folds, it compares C with the
simple rule using the question bootstrap (``results/method_c_validation.csv``).
Last, it counts how often the three pair answers go round in a circle, such
as direct beats D2, D2 beats D3 and D3 beats direct
(``results/method_c_cycles.csv``).
"""

from __future__ import annotations

import itertools
from functools import partial

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import pandas as pd

from mlproject.baselines import (
    choose_threshold,
    fixed_policy,
    market_rows,
    threshold_frontier,
    threshold_router,
)
from mlproject.config import N_BOOT
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    evaluate_policy,
    frontier,
    select_actions,
)
from mlproject.methods import (
    fit_pairwise_models,
    predict_pair_probabilities,
    predict_pairwise_scores,
)
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    VALIDATION_YLIM,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts.make_frontier_figure import ORACLE_LAMBDAS, rule_thresholds
from scripts.run_method_a import (
    RESULTS_DIR,
    bootstrap_table,
    in_range,
    rule_held_out,
)

# The one setting per model type that controls how flexible it is. The tree
# gets more flexible as max_depth grows, the forest as min_samples_leaf falls.
SIZE_SETTING = {"decision_tree": "max_depth", "random_forest": "min_samples_leaf"}
SIZE_NAMES = {"decision_tree": "max. depth", "random_forest": "min. leaf size"}
SIZES = {
    "decision_tree": [1, 2, 3, 4, 6, 8],
    "random_forest": [1, 3, 5, 10, 20, 50, 100],
}
FLEXIBLE_WHEN_SMALL = {"random_forest"}
VARIANT_COLUMNS = ["estimator", "new_features"]
# Cost penalties in Brier points per USD, one model each. At 0 only quality
# counts and the three options are each best for about a third of the
# contexts. At 30 the direct answer is best for about 85 percent.
LAMBDAS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]


def policy_result(
    scores: pd.DataFrame, df: pd.DataFrame, lam: float, per_fold: bool
) -> dict[str, float]:
    """Brier, cost and ``Brier + lam * cost`` of the options method C picks.

    Args:
        scores: Score table from :func:`cross_validate`, with a ``fold`` column.
        df: The core rows the scores belong to.
        lam: Cost penalty the model was trained with. It is only used to add
            up the loss, the pick itself is always made at ``lam=0``.
        per_fold: Average over the folds instead of pooling all rows. Needed
            for the training scores, where every context shows up four times.

    Returns:
        ``brier``, ``cost`` and ``loss``.
    """
    groups = scores.groupby("fold") if per_fold else [(None, scores)]
    results = pd.DataFrame(
        [evaluate_policy(df, select_actions(part, lam=0)) for _, part in groups]
    ).mean()
    return {
        "brier": results["brier"],
        "cost": results["cost"],
        "loss": results["brier"] + lam * results["cost"],
    }


def fit_c(train: pd.DataFrame, estimator: str, new_features: bool, size, lam: float):
    """Fit method C with one model size at one cost penalty.

    Both size settings are whole numbers. ``int`` keeps them so when they are
    read back from a table as floats.
    """
    return fit_pairwise_models(
        train,
        lam=lam,
        estimator=estimator,
        new_features=new_features,
        settings={SIZE_SETTING[estimator]: int(size)},
    )


def cross_validation_table(development: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate every variant, model size and ``lam`` of method C.

    Returns:
        One row per variant, size and ``lam`` with the Brier, cost and loss
        of the picked options, on the training folds (``train_*``) and on
        the held-out fold (``held_out_*``). Every row uses the same five folds.
    """
    folds = question_folds(development)
    rows = []
    for estimator, new_features in itertools.product(SIZES, (False, True)):
        for size, lam in itertools.product(SIZES[estimator], LAMBDAS):
            fit = partial(
                fit_c,
                estimator=estimator,
                new_features=new_features,
                size=size,
                lam=lam,
            )
            held_out, in_sample = cross_validate(
                development, fit, predict_pairwise_scores, folds
            )
            train = policy_result(in_sample, development, lam, per_fold=True)
            check = policy_result(held_out, development, lam, per_fold=False)
            rows.append(
                {
                    "estimator": estimator,
                    "new_features": new_features,
                    "size": size,
                    "lam": lam,
                    **{f"train_{key}": value for key, value in train.items()},
                    **{f"held_out_{key}": value for key, value in check.items()},
                }
            )
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def choose_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the best size per estimator, feature set and ``lam``.

    Best means the lowest held-out ``Brier + lam * cost``. Each ``lam`` is
    its own model, so each gets its own size.
    """
    best = table.loc[table.groupby([*VARIANT_COLUMNS, "lam"])["held_out_loss"].idxmin()]
    return best.reset_index(drop=True)


def plot_fit_check(
    table: pd.DataFrame, chosen: pd.DataFrame, references: dict[str, float]
) -> plt.Figure:
    """Training vs held-out Brier of the picks over model size, at ``lam=0``.

    One panel per estimator, each with the feature set that did better on
    the held-out folds. The x-axis runs from simple (left) to flexible
    (right). ``references`` are drawn as horizontal lines.
    """
    at_zero = chosen[chosen["lam"] == 0]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(SINGLE_COLUMN * 2, 2.4), sharey=True, layout="constrained"
        )
        for ax, estimator in zip(axes, SIZES, strict=True):
            options = at_zero[at_zero["estimator"] == estimator]
            best = options.loc[options["held_out_loss"].idxmin()]
            same = (table[VARIANT_COLUMNS] == best[VARIANT_COLUMNS]).all(axis=1)
            rows = table[same & (table["lam"] == 0)].sort_values("size")
            for column, color, label in (
                ("train_brier", OTHER_COLORS[2], "training folds"),
                ("held_out_brier", OTHER_COLORS[0], "held-out fold"),
            ):
                ax.plot(
                    rows["size"],
                    rows[column],
                    "o-",
                    color=color,
                    markersize=3,
                    label=label,
                )
            for (label, value), linestyle in zip(
                references.items(), (":", "--"), strict=True
            ):
                ax.axhline(
                    value,
                    color=REFERENCE_COLOR,
                    linestyle=linestyle,
                    linewidth=1.2,
                    label=label,
                )
            ax.axvline(best["size"], color=REFERENCE_COLOR, linewidth=0.8)
            ax.set_xscale("log")
            # Plain numbers at the sizes we tried, not powers of ten.
            ax.set_xticks(SIZES[estimator], [str(s) for s in SIZES[estimator]])
            ax.minorticks_off()
            if estimator in FLEXIBLE_WHEN_SMALL:
                ax.invert_xaxis()
            features = "+ new features" if best["new_features"] else "CSV features"
            ax.set_title(f"{estimator.replace('_', ' ')}, {features}")
            ax.set_xlabel(f"{SIZE_NAMES[estimator]} (right = more flexible)")
        axes[0].set_ylabel("Brier score of the picked actions")
        axes[0].legend(frameon=False)
    return fig


def variant_name(estimator: str, new_features: bool) -> str:
    """Short label such as ``C*, random forest``. The star marks new features."""
    star = "*" if new_features else ""
    return f"C{star}, {estimator.replace('_', ' ')}"


def cycle_share(p_first_wins: pd.Series) -> float:
    """Share of contexts where the three pair answers go round in a circle.

    Args:
        p_first_wins: Output of ``predict_pair_probabilities``.

    Returns:
        The share of contexts with direct > D2 > D3 > direct, or the same
        circle the other way round. There no option wins two pairs, and the
        pick only depends on how sure each pair answer is.
    """
    direct, d2, d3 = ACTIONS
    direct_beats_d2 = p_first_wins.loc[(direct, d2)] > 0.5
    d2_beats_d3 = p_first_wins.loc[(d2, d3)] > 0.5
    direct_beats_d3 = p_first_wins.loc[(direct, d3)] > 0.5
    circle = direct_beats_d2 & d2_beats_d3 & ~direct_beats_d3
    other_way = ~direct_beats_d2 & ~d2_beats_d3 & direct_beats_d3
    return float((circle | other_way).mean())


def validation_part(core: pd.DataFrame, chosen: pd.DataFrame) -> None:
    """Refit the chosen settings on train, draw and bootstrap them on validation."""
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

    curves, cycles, picked_for = {}, [], {}
    policies = {
        "always direct": fixed_policy(validation, DIRECT_ACTION),
        "simple rule": rule,
    }
    for (estimator, new_features), rows in chosen.groupby(VARIANT_COLUMNS):
        name = variant_name(estimator, new_features)
        picks, points = {}, []
        for _, row in rows.iterrows():
            model = fit_c(train, estimator, new_features, row["size"], row["lam"])
            picks[row["lam"]] = select_actions(
                predict_pairwise_scores(model, validation), lam=0
            )
            points.append(evaluate_policy(validation, picks[row["lam"]]))
            share = cycle_share(predict_pair_probabilities(model, validation))
            cycles.append({"variant": name, "lam": row["lam"], "cycle_share": share})
        curves[name] = pd.DataFrame(points, index=pd.Index(rows["lam"], name="lam"))

        # Pick lam on the held-out folds, the same way as for method A.
        held_out = rows.set_index("lam")[["held_out_brier", "held_out_cost"]]
        held_out.columns = ["brier", "cost"]
        for budget, limit in budgets.items():
            lam = best_within_budget(held_out, limit).name
            label = f"{name}, lam={lam:.3g}"
            policies[label] = picks[lam]
            # Both budgets can pick the same lam. Then the row serves both.
            picked_for[label] = " and ".join(
                filter(None, [picked_for.get(label), budget])
            )

    cycles = pd.DataFrame(cycles)
    cycles.to_csv(RESULTS_DIR / "method_c_cycles.csv", index=False)
    print("\nShare of validation contexts where the pair answers go in a circle:")
    shares = cycles.pivot(index="lam", columns="variant", values="cycle_share")
    print(shares.round(3).to_string())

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
    table.to_csv(RESULTS_DIR / "method_c_validation.csv")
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

    # One curve per estimator: the feature set with the lower held-out loss,
    # averaged over the lam values.
    mean_loss = chosen.groupby(VARIANT_COLUMNS)["held_out_loss"].mean()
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
            "simple rule, train threshold": evaluate_policy(validation, rule),
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={
            "oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"},
            "simple rule, train threshold": {
                "color": OTHER_COLORS[0],
                "marker": "*",
                "markersize": 9,
                "markeredgecolor": "white",
            },
        },
        ylim=VALIDATION_YLIM,
    )
    path = save_figure(ax.figure, "frontier_method_c")
    print(f"Wrote {path} and .png")


def main() -> None:
    """Choose the settings, then check the chosen ones on validation."""
    core = load_core()
    development = select_split(core, "train", "validation")

    table = cross_validation_table(development)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "method_c_cv.csv", index=False)
    chosen = choose_sizes(table)
    print("\nChosen by held-out Brier + lam * cost:")
    print(chosen.round(4).to_string(index=False))

    rule = rule_held_out(development)
    direct = evaluate_policy(development, fixed_policy(development, DIRECT_ACTION))
    references = {
        "simple rule, held-out": rule["brier"],
        "always direct": direct["brier"],
    }
    fig = plot_fit_check(table, chosen, references)
    path = save_figure(fig, "method_c_fit_check")
    print(f"Wrote {path} and .png")

    validation_part(core, chosen)


if __name__ == "__main__":
    main()
