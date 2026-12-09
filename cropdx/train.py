"""Train and evaluate the two models, round by round, under strategies A and B.

Strategy A (retrain): start from the ImageNet weights and train on every image so far.
Strategy B (fine-tune): start from the previous round's model and train on the new batch only.
Both strategies run for both models. Every run writes results/runs/<name>.json with its
predictions; `evaluate` turns those files into results/metrics.json without a GPU. No
code path that chooses a model or a setting reads a test-set run file: the model shown
in detail is config.DETAIL_MODEL, and changes are judged on the validation split only.
"""

from __future__ import annotations

import gc
import json
import os
import random
import subprocess
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

from . import config

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TORCH_HOME", str(config.TORCH_HOME))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import models  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from .manifest import cache_path, labels_seen, read_manifest, validation_paths  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WEIGHTS = {
    "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    "swin_t": models.Swin_T_Weights.IMAGENET1K_V1,
}


class TrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunSpec:
    model: str
    strategy: str  # "A" retrain on all data so far, "B" fine-tune on the new batch only
    round: int
    seed: int
    setup: str = "base"  # "base" or "base+<change>+<change>", see config.CHANGES
    on: str = "test"  # evaluate on the fixed "test" set, or on the "val" split of the training images

    @property
    def name(self) -> str:
        base = f"{self.strategy}_{self.model}_r{self.round}_s{self.seed}"
        if self.setup == "base" and self.on == "test":
            return base
        return f"{base}_{self.setup}_{self.on}"


def setup_params(setup: str) -> dict:
    """The training settings of a setup: the base budget plus each named change, in order."""
    params = dict(config.BASE_SETUP)
    names = setup.split("+")
    if names[0] != "base":
        raise TrainError(f"setup {setup!r} must start with 'base'")
    for change in names[1:]:
        if change not in config.CHANGES:
            raise TrainError(f"unknown change {change!r}; choose from {', '.join(sorted(config.CHANGES))}")
        params.update(config.CHANGES[change]["overrides"])
    return params


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


class CachedImages(Dataset):
    def __init__(self, rows: list[dict], label_index: dict[str, int], transform, cache: Path):
        self.items = [(cache_path(r["sha256"], cache), label_index[r["label"]]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, y = self.items[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), y


def transforms(train: bool, params: dict | None = None):
    p = params or config.BASE_SETUP
    if train:
        steps = [
            v2.RandomResizedCrop(p["input_size"], scale=(p["crop_scale_min"], 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.ColorJitter(brightness=p["color_jitter"], contrast=p["color_jitter"], saturation=p["color_jitter"]),
        ]
        if p["vertical_flip"]:
            steps.append(v2.RandomVerticalFlip())
        if p["rotation"]:
            steps.append(v2.RandomRotation(p["rotation"]))
    else:
        steps = [v2.CenterCrop(p["input_size"])]
    return v2.Compose([v2.ToImage(), *steps, v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


def _head(model: nn.Module, name: str) -> nn.Linear:
    return model.classifier[2] if name == "convnext_tiny" else model.head


def _set_head(model: nn.Module, name: str, layer: nn.Linear) -> None:
    if name == "convnext_tiny":
        model.classifier[2] = layer
    else:
        model.head = layer


def build_model(name: str, n_classes: int) -> nn.Module:
    if name not in WEIGHTS:
        raise TrainError(f"unknown model {name!r}; choose from {', '.join(sorted(WEIGHTS))}")
    builder = getattr(models, name)
    model = builder(weights=WEIGHTS[name])
    old = _head(model, name)
    _set_head(model, name, nn.Linear(old.in_features, n_classes))
    return model


def expand_head(model: nn.Module, name: str, old_labels: list[str], new_labels: list[str]) -> None:
    """Grow the classifier to the new label list, keeping the trained rows of old labels."""
    old = _head(model, name)
    layer = nn.Linear(old.in_features, len(new_labels))
    with torch.no_grad():
        for i, label in enumerate(new_labels):
            if label in old_labels:
                j = old_labels.index(label)
                layer.weight[i] = old.weight[j]
                layer.bias[i] = old.bias[j]
    _set_head(model, name, layer.to(old.weight.device))


def free_mb() -> tuple[int, str]:
    text = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
    mem = next(line for line in text.splitlines() if line.startswith("Mem:")).split()
    return int(mem[6]), text.rstrip()


def check_memory() -> int:
    available, text = free_mb()
    print(text, flush=True)
    if available < config.MIN_AVAILABLE_MB:
        raise TrainError(
            f"only {available} MB of RAM available (< {config.MIN_AVAILABLE_MB} MB): stopping before this round"
        )
    return available


def class_weights(rows: list[dict], labels: list[str]) -> torch.Tensor:
    counts = {label: 0 for label in labels}
    for r in rows:
        counts[r["label"]] += 1
    present = [c for c in counts.values() if c > 0]
    total, k = sum(present), len(present)
    return torch.tensor([total / (k * counts[label]) if counts[label] else 1.0 for label in labels])


def _loader(ds: Dataset, batch: int, shuffle: bool, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=False,
        persistent_workers=False,
        worker_init_fn=_worker_init,
        generator=g,
        drop_last=False,
    )


def _fit(model, name, train_rows, labels, seed, batch, cache, device, params) -> float:
    index = {label: i for i, label in enumerate(labels)}
    loader = _loader(CachedImages(train_rows, index, transforms(True, params), cache), batch, True, seed)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_rows, labels).to(device), label_smoothing=params["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=config.WEIGHT_DECAY)
    epochs = params["epochs"]
    steps = epochs * len(loader)
    warm = config.WARMUP_EPOCHS * len(loader)

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    model.train()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(epochs):
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(y)
            n += len(y)
        print(f"  epoch {epoch + 1}/{epochs} loss {total / n:.4f}", flush=True)
    torch.cuda.synchronize()
    return time.perf_counter() - start


@torch.no_grad()
def predict(model, test_rows, labels, batch, cache, device, params=None) -> list[str]:
    index = {label: i for i, label in enumerate(labels)}
    loader = _loader(CachedImages(test_rows, index, transforms(False, params), cache), batch, False, 0)
    model.eval()
    preds = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x.to(device))
        preds += [labels[i] for i in out.float().argmax(1).tolist()]
    return preds


def cpu_ms_per_image(model: nn.Module, input_size: int = config.INPUT_SIZE) -> float:
    threads = torch.get_num_threads()
    torch.set_num_threads(config.CPU_THREADS)
    try:
        m = model.float().cpu().eval()
        x = torch.randn(1, 3, input_size, input_size)
        times = []
        with torch.inference_mode():
            for _ in range(5):
                m(x)
            for _ in range(config.CPU_TIMING_RUNS):
                t = time.perf_counter()
                m(x)
                times.append((time.perf_counter() - t) * 1000)
        return float(np.median(times))
    finally:
        torch.set_num_threads(threads)


def train_run(
    spec: RunSpec,
    rows: list[dict],
    out_dir: Path = config.RUNS,
    cache: Path = config.CACHE,
    checkpoints: Path = config.CHECKPOINTS,
    init_checkpoint: Path | None = None,
    save_checkpoint: bool = False,
    time_cpu: bool = False,
) -> dict:
    if not torch.cuda.is_available():
        raise TrainError("training needs a CUDA GPU; none is visible to torch")
    labels = labels_seen(rows, spec.round)
    params = setup_params(spec.setup)
    if spec.on == "val":
        if spec.strategy != "A":
            raise TrainError("the validation split is only used with strategy A")
        held_out = validation_paths(rows, spec.round)
        rows = [r for r in rows if r["split"] == "train" and r["round"] <= spec.round]
        rows = [{**r, "split": "test" if r["path"] in held_out else "train"} for r in rows]
    elif spec.on != "test":
        raise TrainError(f"unknown evaluation split {spec.on!r}")
    if spec.strategy == "A":
        train_rows = [r for r in rows if r["split"] == "train" and r["round"] <= spec.round]
    elif spec.strategy == "B":
        if init_checkpoint is None:
            raise TrainError(f"{spec.name}: strategy B needs the previous round's checkpoint")
        train_rows = [r for r in rows if r["split"] == "train" and r["round"] == spec.round]
    else:
        raise TrainError(f"unknown strategy {spec.strategy!r}")
    test_rows = [r for r in rows if r["split"] == "test" and r["label"] in set(labels)]
    missing = [r["path"] for r in train_rows + test_rows if not cache_path(r["sha256"], cache).exists()]
    if missing:
        raise TrainError(f"{len(missing)} images missing from {cache}: run `python -m cropdx manifest` first")

    available = check_memory()
    device = torch.device("cuda")
    batch = config.BATCH_SIZE
    while True:
        seed_everything(spec.seed)
        model = None
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if init_checkpoint is None:
                    model = build_model(spec.model, len(labels))
                else:
                    state = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
                    model = build_model(spec.model, len(state["labels"]))
                    model.load_state_dict(state["model"])
                    expand_head(model, spec.model, state["labels"], labels)
                model.to(device)
                print(f"{spec.name}: {len(train_rows)} train images, {len(labels)} labels, batch {batch}", flush=True)
                seconds = _fit(model, spec.model, train_rows, labels, spec.seed, batch, cache, device, params)
                preds = predict(model, test_rows, labels, batch, cache, device, params)
            break
        except torch.OutOfMemoryError:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            if batch <= 4:
                raise
            batch //= 2
            print(f"{spec.name}: CUDA out of memory, retrying with batch {batch}", flush=True)

    nondeterministic = sorted({str(w.message).split("\n")[0][:200] for w in caught if "deterministic" in str(w.message)})
    result = {
        "name": spec.name,
        "model": spec.model,
        "strategy": spec.strategy,
        "round": spec.round,
        "seed": spec.seed,
        "setup": spec.setup,
        "evaluated_on": spec.on,
        "eval_paths": [r["path"] for r in test_rows] if spec.on == "val" else None,
        "labels": labels,
        "n_train": len(train_rows),
        "batch_size": batch,
        "epochs": params["epochs"],
        "train_seconds": round(seconds, 1),
        "ram_available_mb_before": available,
        "params": sum(p.numel() for p in model.parameters()),
        "y_true": [r["label"] for r in test_rows],
        "y_pred": preds,
        "nondeterministic_ops": nondeterministic,
        "versions": {"torch": torch.__version__, "cudnn": torch.backends.cudnn.version()},
    }
    if save_checkpoint:
        checkpoints.mkdir(parents=True, exist_ok=True)
        torch.save({"labels": labels, "model": model.state_dict()}, checkpoints / f"{spec.name}.pt")
    if time_cpu:
        result["cpu_ms_per_image"] = round(cpu_ms_per_image(model, params["input_size"]), 1)
        result["cpu_threads"] = config.CPU_THREADS
    del model
    gc.collect()
    torch.cuda.empty_cache()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{spec.name}.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    correct = sum(a == b for a, b in zip(result["y_true"], preds))
    print(f"{spec.name}: accuracy {correct / len(preds):.4f} on {len(preds)} test images, {seconds:.0f} s", flush=True)
    return result


def load_run(name: str, out_dir: Path = config.RUNS) -> dict | None:
    path = out_dir / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def plan() -> list[tuple[RunSpec, dict]]:
    """Strategy A runs for both models, in the order they are trained."""
    steps = []
    for model in config.MODELS:
        for rnd in config.ROUNDS:
            steps.append((RunSpec(model, "A", rnd, 0), {"save_checkpoint": rnd == config.ROUNDS[0], "time_cpu": rnd == config.FINAL_ROUND}))
        for seed in config.SEEDS[1:]:
            steps.append((RunSpec(model, "A", config.FINAL_ROUND, seed), {}))
    return steps


def run_all(force: bool = False, save_weights: bool = False) -> None:
    """Train every run. With save_weights, each run's checkpoint is kept in
    data/checkpoints/<run>.pt; without it, the checkpoints strategy B needs to
    start from live in a temporary folder and data/checkpoints is untouched."""
    import tempfile

    rows = read_manifest()
    checkpoints: Path = config.CHECKPOINTS
    tmp: tempfile.TemporaryDirectory | None = None
    if not save_weights:
        tmp = tempfile.TemporaryDirectory(prefix="cropdx-checkpoints-")
        checkpoints = Path(tmp.name)
    def _resolve(name: str) -> Path:
        """The checkpoint a B run starts from: the run's own folder first,
        then the committed data/checkpoints (untouched without the flag)."""
        cand = checkpoints / name
        if cand.exists() or checkpoints == config.CHECKPOINTS:
            return cand
        return config.CHECKPOINTS / name

    try:
        for spec, opts in plan():
            if not force and load_run(spec.name) is not None:
                print(f"{spec.name}: already in results/runs, skipped")
                continue
            train_run(spec, rows, checkpoints=checkpoints,
                      save_checkpoint=save_weights or opts.get("save_checkpoint", False),
                      time_cpu=opts.get("time_cpu", False))
        for model in config.MODELS:  # strategy B for both models: no choice of model
            previous = _resolve(f"{RunSpec(model, 'A', config.ROUNDS[0], 0).name}.pt")
            for rnd in config.ROUNDS[1:]:
                spec = RunSpec(model, "B", rnd, 0)
                ckpt = checkpoints / f"{spec.name}.pt"
                if not force and load_run(spec.name) is not None and _resolve(f"{spec.name}.pt").exists():
                    print(f"{spec.name}: already in results/runs, skipped")
                else:
                    if not previous.exists():
                        raise TrainError(f"{previous} is missing: re-run `python -m cropdx train --force`")
                    train_run(spec, rows, checkpoints=checkpoints,
                              init_checkpoint=previous, save_checkpoint=True)
                previous = ckpt if ckpt.exists() else _resolve(f"{spec.name}.pt")
        run_error_analysis(force, save_weights=save_weights)
    finally:
        if tmp is not None:
            tmp.cleanup()


def val_specs(setup: str) -> list[RunSpec]:
    return [RunSpec(m, "A", config.FINAL_ROUND, s, setup, "val") for m in config.MODELS for s in config.SEEDS]


def _run_missing(specs: list[RunSpec], rows: list[dict], force: bool, save_weights: bool = False, **opts) -> None:
    for spec in specs:
        if not force and load_run(spec.name) is not None:
            print(f"{spec.name}: already in results/runs, skipped")
            continue
        train_run(spec, rows, save_checkpoint=save_weights,
                  time_cpu=opts.get("time_cpu", False) and spec.seed == config.SEEDS[0])


def run_error_analysis(force: bool = False, save_weights: bool = False) -> str:
    """Follow-up: judge each change on the validation split, then test the final setup once."""
    from .metrics import decide, val_scores

    rows = read_manifest()
    current = "base"
    _run_missing(val_specs(current), rows, force, save_weights=save_weights)
    for change in config.CHANGES:
        candidate = f"{current}+{change}"
        _run_missing(val_specs(candidate), rows, force, save_weights=save_weights)
        verdict = decide(val_scores(current), val_scores(candidate))
        print(f"{candidate}: {'kept' if verdict['keep'] else 'not kept'} {verdict['per_model']}")
        if verdict["keep"]:
            current = candidate
    print(f"final setup: {current}")
    if current != "base":
        final = [RunSpec(m, "A", config.FINAL_ROUND, s, current, "test") for m in config.MODELS for s in config.SEEDS]
        _run_missing(final, rows, force, time_cpu=True, save_weights=save_weights)
    return current

