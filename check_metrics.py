"""Metric arithmetic, and metrics.json is exactly what the committed run files give."""

from __future__ import annotations

import json

from cropdx import config, metrics


def test_accuracy_and_macro_f1_on_a_known_case():
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "a"]
    assert metrics.accuracy(y_true, y_pred) == 0.6
    # F1: a = 2*1/(2+1+1) = 0.5, b = 2*2/(4+1+0) = 0.8, c = 0
    assert abs(metrics.macro_f1(y_true, y_pred) - (0.5 + 0.8 + 0.0) / 3) < 1e-12
    assert metrics.recall_per_class(y_true, y_pred) == {"a": 0.5, "b": 1.0, "c": 0.0}
    assert metrics.confusion(y_true, y_pred, ["a", "b", "c"]) == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_dumps_sorts_keys_and_rounds():
    text = metrics.dumps({"b": 1 / 3, "a": [2 / 3, {"d": 1, "c": 0.123456789}]})
    assert text == json.dumps({"a": [0.6667, {"c": 0.1235, "d": 1}], "b": 0.3333}, indent=1, sort_keys=True) + "\n"
    assert metrics.dumps({"x": 1 / 7}) == metrics.dumps({"x": 1 / 7})


def test_committed_metrics_json_is_reproduced_from_the_runs():
    rebuilt = metrics.dumps(metrics.build_metrics())
    assert rebuilt == config.METRICS_JSON.read_text(encoding="utf-8")


def test_keep_rule_needs_a_gain_larger_than_the_seed_range_for_every_model():
    ref = {"m1": [0.70, 0.72, 0.71], "m2": [0.60, 0.61, 0.62]}
    up = {"m1": [0.76, 0.77, 0.75], "m2": [0.66, 0.65, 0.67]}  # +0.05 on each, ranges 0.02
    small = {"m1": [0.72, 0.73, 0.72], "m2": [0.66, 0.65, 0.67]}  # m1 gains 0.0133 < 0.02
    assert metrics.decide(ref, up)["keep"] is True
    assert metrics.decide(ref, small)["keep"] is False


def test_spearman_on_a_known_case():
    assert abs(metrics.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(metrics.spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-12
    assert abs(metrics.spearman([1, 2, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-9
