"""Checks on the frozen final strategy in models/final_rule.json (#20)."""

import json
import math

import pandas as pd
from conftest import requires_data

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    short_threshold,
    threshold_router,
)
from mlproject.config import FINAL_RULE_JSON
from mlproject.data import DIRECT_ACTION, load_core, select_split


def frozen() -> dict:
    return json.loads(FINAL_RULE_JSON.read_text())


def test_frozen_rule_is_the_simple_rule() -> None:
    rule = frozen()
    assert rule["feature"] == RULE_FEATURE
    assert rule["action_above_threshold"] == RULE_ACTION
    assert rule["action_otherwise"] == DIRECT_ACTION
    assert math.isfinite(rule["threshold"])
    # The test split has no outcomes, so it can never be fitting data.
    assert set(rule["fit_on"]["splits"]) <= {"train", "validation"}


@requires_data
def test_frozen_threshold_matches_a_refit() -> None:
    # Fails if the data or choose_threshold() changed after the freeze. Then
    # rerun scripts/freeze_final_strategy.py and check the report numbers.
    rule = frozen()
    fit_on = select_split(load_core(), *rule["fit_on"]["splits"])
    assert short_threshold(fit_on, choose_threshold(fit_on)) == rule["threshold"]


@requires_data
def test_short_threshold_keeps_the_picks() -> None:
    # The stored threshold is shortened. It must still pick exactly what the
    # unshortened one picks, on the fitting data and on the test split.
    rule = frozen()
    core = load_core()
    fit_on = select_split(core, *rule["fit_on"]["splits"])
    exact = choose_threshold(fit_on)
    for df in (fit_on, select_split(core, "test")):
        pd.testing.assert_series_equal(
            threshold_router(df, rule["threshold"]), threshold_router(df, exact)
        )
