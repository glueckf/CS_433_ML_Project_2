"""Two extra checks on method A's neural net (#43, review of #44).

Run from the repository root:

    python -m scripts.check_neural_net

It takes about 2 hours on an M1 Pro Mac, mostly for the biggest nets. So it
has its own target, ``make check-neural-net``, and is not part of
``make reproduce-all``.

The first check asks whether a bigger net does better. It cross-validates
wider and deeper nets over a range of weight penalties ``alpha``, on the same
five folds as ``scripts/run_method_a.py``. One row per net size, feature set
and ``alpha`` goes to ``results/neural_net_sizes.csv``.

The second check asks how much the result depends on the seed. It refits the
two nets that ``run_method_a.py`` chooses with seeds 0 to 4. One row per
variant and seed goes to ``results/neural_net_seeds.csv``.

Both tables hold the training and held-out error of the predicted Brier, and
the held-out Brier of the options the net picks at ``lam=0``.
"""

from __future__ import annotations

import warnings
from functools import partial

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from mlproject.config import RESULTS_DIR
from mlproject.data import load_core, select_split
from mlproject.evaluation import evaluate_policy, select_actions
from mlproject.methods import fit_outcome_models, predict_action_scores
from mlproject.validation import cross_validate, question_folds
from scripts.run_method_a import brier_error

HIDDEN_LAYERS = [(16,), (64,), (256,), (64, 64), (128, 128, 128)]
ALPHAS = [0.1, 1, 10, 30, 100]
# (new_features, per_option): the layouts run_method_a.py chooses for the net.
LAYOUTS = [(False, False), (True, True)]
CHOSEN_ALPHA = 10.0
SEEDS = range(5)


def score(development: pd.DataFrame, folds, **settings) -> dict[str, float]:
    """Cross-validate one net of method A and return its three numbers."""
    fit = partial(fit_outcome_models, estimator="mlp", **settings)
    held_out, in_sample = cross_validate(development, fit, predict_action_scores, folds)
    picks = select_actions(held_out, lam=0)
    return {
        "train_error": brier_error(in_sample, development),
        "held_out_error": brier_error(held_out, development),
        "held_out_brier_lam0": evaluate_policy(development, picks)["brier"],
    }


def size_table(development: pd.DataFrame, folds) -> pd.DataFrame:
    """Every net size, layout and ``alpha`` with its three numbers."""
    rows = []
    for hidden in HIDDEN_LAYERS:
        for new_features, per_option in LAYOUTS:
            for alpha in ALPHAS:
                numbers = score(
                    development,
                    folds,
                    new_features=new_features,
                    per_option=per_option,
                    settings={"alpha": alpha, "hidden_layer_sizes": hidden},
                )
                rows.append(
                    {
                        "hidden_layers": str(hidden),
                        "new_features": new_features,
                        "per_option": per_option,
                        "alpha": alpha,
                        **numbers,
                    }
                )
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def seed_table(development: pd.DataFrame, folds) -> pd.DataFrame:
    """The two chosen nets with seeds 0 to 4."""
    rows = []
    for new_features, per_option in LAYOUTS:
        for seed in SEEDS:
            numbers = score(
                development,
                folds,
                new_features=new_features,
                per_option=per_option,
                settings={"alpha": CHOSEN_ALPHA},
                seed=seed,
            )
            rows.append(
                {
                    "new_features": new_features,
                    "per_option": per_option,
                    "seed": seed,
                    **numbers,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run both checks and print the summary of each."""
    development = select_split(load_core(), "train", "validation")
    folds = question_folds(development)
    RESULTS_DIR.mkdir(exist_ok=True)

    # With a small alpha the biggest nets stop at the 5,000 step limit. Their
    # held-out error is already far worse than with alpha 10, so we accept it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sizes = size_table(development, folds)
    sizes.to_csv(RESULTS_DIR / "neural_net_sizes.csv", index=False)
    best = sizes.loc[
        sizes.groupby(["hidden_layers", "new_features"], sort=False)[
            "held_out_error"
        ].idxmin()
    ]
    print("\nBest alpha per net size, by held-out error of the predicted Brier:")
    print(best.round(4).to_string(index=False))

    seeds = seed_table(development, folds)
    seeds.to_csv(RESULTS_DIR / "neural_net_seeds.csv", index=False)
    print(f"\nChosen nets (alpha {CHOSEN_ALPHA:g}) with seeds 0 to 4:")
    print(seeds.round(4).to_string(index=False))
    spread = seeds.groupby("new_features")[
        ["held_out_error", "held_out_brier_lam0"]
    ].agg(["min", "max"])
    print(spread.round(4).to_string())


if __name__ == "__main__":
    main()
