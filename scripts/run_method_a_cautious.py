"""Compare ordinary and cautious routing with Method A.

The cautious wrapper refits Method A on bootstrap samples of whole questions.
It only credits a routed action with the lower-percentile Brier gain over direct,
so routing needs to look worthwhile even under an unfavorable model refit.
Cross-validation chooses the caution percentile and cost penalty. Validation
then compares ordinary and cautious Method A with paired question-bootstrap
ranges. Run from the repository root with ``python -m scripts.run_method_a_cautious``.
"""

from __future__ import annotations

import itertools
from functools import partial

import numpy as np
import pandas as pd

from mlproject.baselines import (
    choose_threshold,
    fixed_policy,
    market_rows,
    rule_held_out,
    threshold_frontier,
    threshold_router,
)
from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    evaluate_policy,
    frontier,
    select_actions,
)
from mlproject.methods import (
    cautious_scores,
    cautious_scores_grid,
    fit_outcome_models,
    predict_action_scores,
)
from mlproject.plotting import (
    ACTION_LABELS,
    REFERENCE_COLOR,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts.make_frontier_figure import ORACLE_LAMBDAS, rule_thresholds
from scripts.run_method_a import (
    LAMBDAS,
    RESULTS_DIR,
    SIZE_SETTING,
    SIZES,
    bootstrap_table,
    brier_error,
    choose_variants,
    in_range,
    size_of,
    variant_name,
)

CAUTIOUS_ESTIMATORS = ("random_forest", "gradient_boosting")
CAUTIOUS_QUANTILES = (0.05, 0.1, 0.2, 0.3)
N_CAUTION_BOOT = 30
N_VALIDATION_BOOT = 100


def fit_selected_variant(variant: pd.Series, train: pd.DataFrame):
    """Fit one selected Method A candidate with its cross-validated settings."""
    settings = {SIZE_SETTING[variant["estimator"]]: size_of(variant)}
    return fit_outcome_models(
        train,
        estimator=variant["estimator"],
        new_features=bool(variant["new_features"]),
        per_option=bool(variant["per_option"]),
        settings=settings,
    )


def method_a_cv_subset(development: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate only the approved Random Forest and Gradient Boosting models."""
    folds = question_folds(development)
    rows = []
    for estimator, new_features, per_option in itertools.product(
        CAUTIOUS_ESTIMATORS, (False, True), (False, True)
    ):
        for size in SIZES[estimator]:
            variant = pd.Series(
                {
                    "estimator": estimator,
                    "new_features": new_features,
                    "per_option": per_option,
                    "size": size,
                }
            )
            print(
                f"Selecting {estimator}, "
                f"{'new features' if new_features else 'CSV features'}, "
                f"{'per-option' if per_option else 'shared'}, size={size}: "
                "five CV folds",
                flush=True,
            )
            held_out, in_sample = cross_validate(
                development,
                partial(fit_selected_variant, variant),
                predict_action_scores,
                folds,
            )
            policy = evaluate_policy(development, select_actions(held_out, lam=0))
            rows.append(
                {
                    **variant.to_dict(),
                    "train_error": brier_error(in_sample, development),
                    "held_out_error": brier_error(held_out, development),
                    "held_out_brier_lam0": policy["brier"],
                    "held_out_cost_lam0": policy["cost"],
                }
            )
            print(
                f"  completed {estimator}, size={size}: "
                f"held-out MSE={rows[-1]['held_out_error']:.4f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def choose_ordinary_lambdas(
    development: pd.DataFrame,
    variant: pd.Series,
    budgets: dict[str, float],
) -> dict[str, float]:
    """Choose ordinary Method A cost penalties using five folds."""
    held_out, _ = cross_validate(
        development,
        partial(fit_selected_variant, variant),
        predict_action_scores,
        question_folds(development),
    )
    curve = frontier(development, held_out, LAMBDAS)
    return {
        name: float(best_within_budget(curve, budget).name)
        for name, budget in budgets.items()
    }


def choose_cautious_settings(
    development: pd.DataFrame,
    variant: pd.Series,
    budgets: dict[str, float],
) -> tuple[float, dict[str, float]]:
    """Choose caution and cost settings using held-out question folds.

    Each fold reuses its bootstrap refits across all gain percentiles. For each
    percentile, cross-validation chooses a cost penalty at each spending
    budget; the percentile with the lowest average held-out Brier across those
    budgets is kept. Validation outcomes do not enter this choice.
    """
    folds = question_folds(development)
    scores_by_quantile = {quantile: [] for quantile in CAUTIOUS_QUANTILES}
    fit = partial(fit_selected_variant, variant)
    for fold, (train_positions, check_positions) in enumerate(folds):
        train = development.iloc[train_positions]
        check = development.iloc[check_positions]
        label = (
            f"{variant['estimator']} / "
            f"{'new features' if variant['new_features'] else 'CSV features'} / "
            f"{'per-option' if variant['per_option'] else 'shared'} / "
            f"size={variant['size']}"
        )
        print(
            f"[CV fold {fold + 1}/{len(folds)}] {label}; fitting "
            f"{N_CAUTION_BOOT} question-bootstrap models for "
            f"{len(CAUTIOUS_QUANTILES)} caution levels"
        )

        def show_progress(
            completed: int,
            total: int,
            fold_index: int = fold,
            model_label: str = label,
            fold_total: int = len(folds),
        ) -> None:
            if completed % 10 == 0 or completed == total:
                print(
                    f"  CV fold {fold_index + 1}/{fold_total}: bootstrap refit "
                    f"{completed}/{total} ({model_label})",
                    flush=True,
                )

        # One set of refits supplies all four percentiles, avoiding duplicated
        # fitting while keeping each candidate on identical bootstrap draws.
        grid = cautious_scores_grid(
            train,
            check,
            fit,
            predict_action_scores,
            CAUTIOUS_QUANTILES,
            n_boot=N_CAUTION_BOOT,
            seed=RANDOM_SEED + fold,
            progress=show_progress,
        )
        for quantile, scores in grid.items():
            scores_by_quantile[quantile].append(scores)

    choices = {}
    for quantile, fold_scores in scores_by_quantile.items():
        curve = frontier(
            development, pd.concat(fold_scores, ignore_index=True), LAMBDAS
        )
        choices[quantile] = {
            name: best_within_budget(curve, budget) for name, budget in budgets.items()
        }
    quantile = min(
        choices,
        key=lambda q: np.mean([row["brier"] for row in choices[q].values()]),
    )
    lambdas = {name: float(row.name) for name, row in choices[quantile].items()}
    return quantile, lambdas


def validation_report(core: pd.DataFrame, variants: pd.DataFrame) -> None:
    """Compare ordinary and cautious policies for RF and GB on validation."""
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    development = select_split(core, "train", "validation")

    threshold = choose_threshold(train)
    rule = threshold_router(validation, threshold)
    rule_cv = rule_held_out(development)
    budgets = {
        "D2 budget": evaluate_policy(
            development, fixed_policy(development, "routed_D2_T2")
        )["cost"],
        "simple-rule budget": rule_cv["cost"],
    }

    policies = {
        "always direct": fixed_policy(validation, DIRECT_ACTION),
        "simple rule": rule,
    }
    picked_for = {}
    model_scores = {}
    ordinary_references = {}
    for _, variant in variants.iterrows():
        name = variant_name(variant)
        tag = variant["estimator"]
        label = (
            f"{tag} / "
            f"{'new features' if variant['new_features'] else 'CSV features'} / "
            f"{'per-option' if variant['per_option'] else 'shared'} / "
            f"size={variant['size']}"
        )
        print(f"\n[{tag}] Refitting ordinary Method A model: {label}")
        ordinary_scores = predict_action_scores(
            fit_selected_variant(variant, train), validation
        )
        print(f"[{tag}] Choosing ordinary cost penalties with five-fold CV")
        ordinary_lambdas = choose_ordinary_lambdas(development, variant, budgets)

        quantile, cautious_lambdas = choose_cautious_settings(
            development, variant, budgets
        )
        print(
            f"[{tag}] Refitting cautious model on {N_VALIDATION_BOOT} "
            f"bootstrap samples; selected gain percentile {quantile:.0%}"
        )

        def validation_progress(
            completed: int, total: int, model_tag: str = tag
        ) -> None:
            if completed % 10 == 0 or completed == total:
                print(
                    f"  [{model_tag}] validation bootstrap refit {completed}/{total}",
                    flush=True,
                )

        cautious_validation = cautious_scores(
            train,
            validation,
            partial(fit_selected_variant, variant),
            predict_action_scores,
            n_boot=N_VALIDATION_BOOT,
            gain_quantile=quantile,
            progress=validation_progress,
        )
        model_scores[tag] = (name, ordinary_scores, cautious_validation)

        for budget, lam in ordinary_lambdas.items():
            policy_label = f"{name}, ordinary, lambda={lam:.3g}"
            policies[policy_label] = select_actions(ordinary_scores, lam)
            picked_for[policy_label] = " and ".join(
                filter(None, [picked_for.get(policy_label), budget])
            )
        for budget, lam in cautious_lambdas.items():
            policy_label = f"{name}, cautious, lambda={lam:.3g}"
            policies[policy_label] = select_actions(cautious_validation, lam)
            picked_for[policy_label] = " and ".join(
                filter(None, [picked_for.get(policy_label), budget])
            )
        # Compare cautious results with this model's ordinary policy at the
        # D2 budget, using the same validation-question resamples below.
        ordinary_references[tag] = next(
            policy_label
            for policy_label, selected_budgets in picked_for.items()
            if policy_label.startswith(f"{name}, ordinary,")
            and "D2 budget" in selected_budgets
        )

    # Shared question resamples make the ordinary/cautious comparison paired.
    estimates, draws = bootstrap_draws(validation, policies, n_boot=2_000)
    report = pd.concat(
        [
            bootstrap_table(estimates, draws, "simple rule", "rule"),
            bootstrap_table(estimates, draws, "always direct", "direct").filter(
                like="_vs_"
            ),
            *[
                bootstrap_table(estimates, draws, reference, f"ordinary_{tag}").filter(
                    like="_vs_"
                )
                for tag, reference in ordinary_references.items()
            ],
            pd.Series(picked_for, name="picked_for"),
        ],
        axis=1,
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    report.to_csv(RESULTS_DIR / "method_a_cautious_validation.csv")
    print("\nValidation Brier with 95% question-bootstrap ranges:")
    print(
        report.apply(lambda row: in_range(row, "brier"), axis=1)
        .rename("Brier")
        .to_string()
    )
    print("\nCautious minus ordinary Brier (95% paired bootstrap ranges):")
    difference_columns = [
        column
        for column in report.columns
        if column.startswith("brier_vs_ordinary_")
        and not column.endswith("_low")
        and not column.endswith("_high")
    ]
    print(
        report.loc[
            report.index.str.contains(", cautious,", regex=False),
            [
                column
                for metric in difference_columns
                for column in (
                    metric,
                    f"{metric}_low",
                    f"{metric}_high",
                )
            ],
        ].to_string()
    )

    curves = {}
    for _tag, (name, ordinary_scores, cautious_validation) in model_scores.items():
        curves[f"{name}, ordinary"] = frontier(validation, ordinary_scores, LAMBDAS)
        curves[f"{name}, cautious"] = frontier(validation, cautious_validation, LAMBDAS)
    rule_curve = threshold_frontier(validation, rule_thresholds(train, threshold))
    oracle = frontier(
        validation,
        validation,
        ORACLE_LAMBDAS,
        brier_col="brier",
        cost_col="agent_cost",
    )
    fixed_points = {
        ACTION_LABELS[action]: evaluate_policy(
            validation, fixed_policy(validation, action)
        )
        for action in ACTIONS
    }
    ax = plot_frontier(
        curves={
            "simple rule": rule_curve,
            **curves,
            "oracle (hindsight)": oracle,
        },
        points={
            **fixed_points,
            "simple rule, threshold from train": evaluate_policy(validation, rule),
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={"oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"}},
    )
    ax.set_title("Method A: ordinary and cautious routing")
    path = save_figure(ax.figure, "frontier_method_a_cautious")
    print(f"Wrote {path} and .png")


def main() -> None:
    """Choose Method A settings, then compare ordinary and cautious policies."""
    core = load_core()
    development = select_split(core, "train", "validation")
    RESULTS_DIR.mkdir(exist_ok=True)
    method_a_cv = RESULTS_DIR / "method_a_cv.csv"
    if method_a_cv.exists():
        # The cautious wrapper changes the uncertainty rule, not the underlying
        # Method A model search. Reuse the ordinary Method A CV table when it
        # has already been produced.
        print(f"Reusing Method A model selection from {method_a_cv}")
        cv_table = pd.read_csv(method_a_cv)
        required = {
            "estimator",
            "new_features",
            "per_option",
            "size",
            "held_out_error",
        }
        # Ignore cached candidates outside the two approved estimator families.
        expected = {
            (estimator, features, per_option, size)
            for estimator in CAUTIOUS_ESTIMATORS
            for features in (False, True)
            for per_option in (False, True)
            for size in SIZES[estimator]
        }
        if required.issubset(cv_table.columns):
            compatible_rows = cv_table.loc[
                cv_table["estimator"].isin(CAUTIOUS_ESTIMATORS)
                & cv_table.apply(
                    lambda row: row["size"] in SIZES.get(row["estimator"], []),
                    axis=1,
                )
            ]
            observed = {
                (row.estimator, row.new_features, row.per_option, row.size)
                for row in compatible_rows[
                    ["estimator", "new_features", "per_option", "size"]
                ].itertuples(index=False)
            }
        else:
            compatible_rows = cv_table.iloc[0:0]
            observed = set()
        compatible = expected.issubset(observed)
        if compatible:
            if len(compatible_rows) != len(cv_table):
                print(
                    "Ignoring cached candidates unsupported by this checkout; "
                    "reusing its complete CV results for supported models."
                )
            cv_table = compatible_rows
        else:
            print(
                "Cached CV table is missing Random Forest or Gradient Boosting "
                "settings; computing CV for those two models only."
            )
            cv_table = method_a_cv_subset(development)
            cv_table.to_csv(RESULTS_DIR / "method_a_cautious_cv.csv", index=False)
    else:
        print(
            "Method A CV results not found; selecting settings for Random Forest "
            "and Gradient Boosting only."
        )
        cv_table = method_a_cv_subset(development)
        cv_table.to_csv(RESULTS_DIR / "method_a_cautious_cv.csv", index=False)

    cv_table = cv_table[cv_table["estimator"].isin(CAUTIOUS_ESTIMATORS)]

    chosen_variants = choose_variants(cv_table)
    chosen_by_estimator = chosen_variants.loc[
        chosen_variants.groupby("estimator")["held_out_error"].idxmin()
    ].reset_index(drop=True)
    print(
        "The existing method_a_validation.csv contains validation scores, not the "
        "training settings needed to refit a model. CV selects the settings so the "
        "validation questions remain an independent check."
    )
    print("Models selected by cross-validation (one best configuration per model):")
    for _, variant in chosen_by_estimator.iterrows():
        print(
            f"  {variant['estimator']}: "
            f"{'new features' if variant['new_features'] else 'CSV features'}, "
            f"{'per-option' if variant['per_option'] else 'shared'}, "
            f"size={variant['size']}, "
            f"held-out prediction MSE={variant['held_out_error']:.4f}"
        )
    validation_report(core, chosen_by_estimator)


if __name__ == "__main__":
    main()
