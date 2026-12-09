"""No code path that chooses a model or a setting reads a test-set run file.

Run files evaluated on the validation split end in `_val`; every other run file holds
predictions on the fixed test set. The model shown in detail is a constant
(config.DETAIL_MODEL), strategy B runs for every model, and the follow-up changes are
judged on validation runs only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cropdx import config, metrics


def _test_run_files(paths: list[Path], runs_dir: Path) -> list[str]:
    return sorted({p.name for p in paths if p.parent == runs_dir and p.suffix == ".json" and not p.stem.endswith("_val")})


@pytest.fixture()
def reads(monkeypatch):
    """Record every file read through Path.read_text while the test runs."""
    seen: list[Path] = []
    original = Path.read_text

    def spy(self, *args, **kwargs):
        seen.append(Path(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    return seen


def test_detail_model_is_a_fixed_constant():
    assert config.DETAIL_MODEL in config.MODELS
    m = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    assert "best_model" not in m
    assert m["detail_model"] == m["confusion_final"]["model"] == config.DETAIL_MODEL
    assert sorted(m["strategies"]["models"]) == sorted(config.MODELS)


def test_setting_selection_reads_validation_runs_only(reads):
    result = metrics.iterations()
    assert result["final_setup"]
    run_files = [p for p in reads if p.parent == config.RUNS]
    assert run_files, "iterations() read no run file"
    assert _test_run_files(reads, config.RUNS) == []


def test_error_analysis_loop_reads_validation_runs_only(reads, monkeypatch):
    from cropdx import train

    def no_training(spec, *args, **kwargs):
        raise AssertionError(f"{spec.name} would be trained: a validation run file is missing")

    monkeypatch.setattr(train, "train_run", no_training)
    final_setup = train.run_error_analysis()
    assert final_setup == "base"  # no change was kept, so the test set is not evaluated again
    assert _test_run_files(reads, config.RUNS) == []


def test_strategy_b_runs_for_every_model_without_a_choice(monkeypatch, tmp_path):
    from cropdx import train

    assert not hasattr(train, "best_model")
    trained = []

    def fake_train_run(spec, rows, init_checkpoint=None, save_checkpoint=False, **kwargs):
        trained.append(spec)
        if save_checkpoint:
            (tmp_path / f"{spec.name}.pt").write_bytes(b"")
        return {}

    for model in config.MODELS:
        (tmp_path / f"{train.RunSpec(model, 'A', config.ROUNDS[0], 0).name}.pt").write_bytes(b"")
    monkeypatch.setattr(config, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(train, "train_run", fake_train_run)
    monkeypatch.setattr(train, "load_run", lambda name, out_dir=None: None)
    monkeypatch.setattr(train, "read_manifest", lambda: [])
    monkeypatch.setattr(train, "run_error_analysis", lambda force=False, save_weights=False: "base")
    train.run_all()
    got = sorted((s.model, s.round) for s in trained if s.strategy == "B")
    assert got == sorted((m, r) for m in config.MODELS for r in config.ROUNDS[1:])


def test_choices_do_not_move_when_the_test_runs_change(tmp_path):
    """Make the transformer perfect and the CNN always wrong on the test set: nothing chosen may follow."""
    runs = tmp_path / "runs"
    shutil.copytree(config.RUNS, runs)
    for path in sorted(runs.glob("*.json")):
        if path.stem.endswith("_val"):
            continue
        run = json.loads(path.read_text())
        labels = run["labels"]
        if run["model"] == "swin_t":
            run["y_pred"] = list(run["y_true"])
        else:
            run["y_pred"] = [labels[(labels.index(y) + 1) % len(labels)] for y in run["y_true"]]
        path.write_text(json.dumps(run))
    original = metrics.build_metrics()
    changed = metrics.build_metrics(runs)
    final = changed["models"]
    assert final["swin_t"]["final"]["macro_f1"]["mean"] > final["convnext_tiny"]["final"]["macro_f1"]["mean"]
    assert changed["detail_model"] == original["detail_model"] == config.DETAIL_MODEL
    assert changed["confusion_final"]["model"] == config.DETAIL_MODEL
    assert changed["iterations"] == original["iterations"]
    assert sorted(changed["strategies"]["models"]) == sorted(config.MODELS)
