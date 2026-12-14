import pandas as pd

from mlproject.data import CONTEXT_KEYS, select_split
from mlproject.methods import fit_outcome_models, predict_action_scores
from mlproject.validation import (
    cross_validate,
    leave_one_llm_out,
    question_folds,
    subsample_folds,
)


def test_every_question_lies_in_exactly_one_fold(toy_core: pd.DataFrame) -> None:
    dev = select_split(toy_core, "train", "validation")
    folds = question_folds(dev, n_splits=3)
    held_out = []
    for train_pos, val_pos in folds:
        train_q = set(dev.iloc[train_pos]["question_id"])
        val_q = set(dev.iloc[val_pos]["question_id"])
        assert not train_q & val_q
        held_out.extend(val_q)
    assert sorted(held_out) == sorted(dev["question_id"].unique())


def test_cross_validation_scores_every_row_once_from_a_model_without_it(
    toy_core: pd.DataFrame,
) -> None:
    dev = select_split(toy_core, "train", "validation")
    dev = dev.replace({"model": {"a": "deepseek", "b": "gemini"}})
    folds = question_folds(dev, n_splits=3)
    seen_by_fold = {}

    def fit(train: pd.DataFrame):
        seen_by_fold[len(seen_by_fold)] = set(train["question_id"])
        return fit_outcome_models(train, estimator="ridge")

    held_out, in_sample = cross_validate(dev, fit, predict_action_scores, folds)

    keys = [*CONTEXT_KEYS, "action"]
    assert len(held_out) == len(dev)
    assert not held_out.duplicated(keys).any()
    assert held_out.index.is_unique
    for fold, questions in seen_by_fold.items():
        assert (
            not set(held_out.loc[held_out["fold"] == fold, "question_id"]) & questions
        )
        assert set(in_sample.loc[in_sample["fold"] == fold, "question_id"]) == questions


def test_subsampling_keeps_whole_training_questions_and_every_held_out_row(
    toy_core: pd.DataFrame,
) -> None:
    dev = select_split(toy_core, "train", "validation")
    folds = question_folds(dev, n_splits=3)
    smaller = subsample_folds(dev, folds, fraction=0.5, seed=0)

    for (train_pos, val_pos), (small_train, small_val) in zip(
        folds, smaller, strict=True
    ):
        assert list(small_val) == list(val_pos)
        assert set(small_train) <= set(train_pos)
        kept = set(dev.iloc[small_train]["question_id"])
        assert len(kept) == 1  # half of the two training questions
        assert len(small_train) == dev["question_id"].isin(kept).sum()


def test_leave_one_llm_out_never_trains_on_the_held_out_llm_or_question(
    toy_core: pd.DataFrame,
) -> None:
    dev = select_split(toy_core, "train", "validation")
    folds = question_folds(dev, n_splits=3)
    split = leave_one_llm_out(dev, folds)

    assert len(split) == len(folds) * dev["model"].nunique()
    held_out = []
    for train_pos, val_pos in split:
        train, val = dev.iloc[train_pos], dev.iloc[val_pos]
        assert val["model"].nunique() == 1
        assert not set(train["model"]) & set(val["model"])
        assert not set(train["question_id"]) & set(val["question_id"])
        held_out.extend(val_pos)
    assert sorted(held_out) == list(range(len(dev)))
