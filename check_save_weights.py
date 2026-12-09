"""--save-weights keeps every run's checkpoint in data/checkpoints; without it nothing is written."""

from __future__ import annotations

import pytest

from cropdx import __main__ as cli
from cropdx import config


def _skip_reason() -> str | None:
    try:
        import torch
    except ImportError:
        return "torch is not installed"
    if not torch.cuda.is_available():
        return "no CUDA GPU: this check trains one tiny synthetic run"
    return None


def test_checkpoints_are_written_only_with_the_flag(tmp_path):
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    from cropdx import manifest, train
    from cropdx.fixture import make_tree

    raw, labels = make_tree(tmp_path / "tree")
    cache = tmp_path / "cache"
    rows, _ = manifest.build(raw, labels, cache=cache)
    spec = train.RunSpec("convnext_tiny", "A", 1, 0)

    ckpts = tmp_path / "checkpoints"
    train.train_run(spec, rows, out_dir=tmp_path / "runs", cache=cache,
                    checkpoints=ckpts, save_checkpoint=True)
    assert sorted(p.name for p in ckpts.iterdir()) == [f"{spec.name}.pt"]

    plain = tmp_path / "plain"
    train.train_run(spec, rows, out_dir=tmp_path / "runs2", cache=cache,
                    checkpoints=plain, save_checkpoint=False)
    assert not plain.exists() or list(plain.iterdir()) == []


def test_the_flag_reaches_run_all(monkeypatch):
    import cropdx.fetch as fetch_module
    import cropdx.figures as figures_module
    import cropdx.manifest as manifest_module
    import cropdx.metrics as metrics_module
    from cropdx import train

    seen: dict = {}
    calls: list = []

    def fake_run_all(**kwargs):
        calls.append("train")
        seen.update(kwargs)

    # Every step of `all` is replaced, so nothing is downloaded or written.
    monkeypatch.setattr(fetch_module, "fetch", lambda: calls.append("fetch"))
    monkeypatch.setattr(manifest_module, "run", lambda: calls.append("manifest"))
    monkeypatch.setattr(train, "run_all", fake_run_all)
    monkeypatch.setattr(metrics_module, "run", lambda: calls.append("evaluate"))
    monkeypatch.setattr(figures_module, "run", lambda: calls.append("figures"))
    chain = ["fetch", "manifest", "train", "evaluate", "figures"]

    cli.main(["train", "--save-weights"])
    assert seen["save_weights"] is True
    calls.clear()
    cli.main(["all", "--save-weights"])
    assert seen["save_weights"] is True
    assert calls == chain
    calls.clear()
    cli.main(["all"])
    assert seen["save_weights"] is False
    assert calls == chain
