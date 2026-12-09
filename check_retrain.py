"""Re-train round 4 (strategy A, seed 0) for each model and compare with metrics.json.

GPU training is not bit-exact, so the check allows config.RETRAIN_TOLERANCE on
accuracy and macro-F1. It skips without a CUDA GPU or without the image cache.
"""

from __future__ import annotations

import json

import pytest

from cropdx import config


def _skip_reason() -> str | None:
    try:
        import torch
    except ImportError:
        return "torch is not installed"
    if not torch.cuda.is_available():
        return "no CUDA GPU: check_retrain needs one"
    if not config.CACHE.is_dir() or not any(config.CACHE.iterdir()):
        return "no image cache: run `python -m cropdx fetch` and `python -m cropdx manifest` first"
    return None


@pytest.mark.parametrize("model", config.MODELS)
def test_retrain_final_round_within_tolerance(model, tmp_path):
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    from cropdx import metrics, train
    from cropdx.manifest import read_manifest

    spec = train.RunSpec(model, "A", config.FINAL_ROUND, 0)
    result = train.train_run(spec, read_manifest(), out_dir=tmp_path)
    expected = json.loads(config.METRICS_JSON.read_text())["runs"][spec.name]
    got = {
        "accuracy": metrics.accuracy(result["y_true"], result["y_pred"]),
        "macro_f1": metrics.macro_f1(result["y_true"], result["y_pred"]),
    }
    print(f"{spec.name}: recorded {expected['accuracy']:.4f} / {expected['macro_f1']:.4f}, "
          f"re-trained {got['accuracy']:.4f} / {got['macro_f1']:.4f}, tolerance {config.RETRAIN_TOLERANCE}")
    for key in ("accuracy", "macro_f1"):
        assert abs(got[key] - expected[key]) <= config.RETRAIN_TOLERANCE, (key, got[key], expected[key])
