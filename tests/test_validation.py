import pandas as pd

from mlproject.data import select_split
from mlproject.validation import question_folds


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
