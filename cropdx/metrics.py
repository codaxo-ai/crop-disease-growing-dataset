"""Turn the committed run files and manifest into results/metrics.json (no GPU, no images)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import config
from .manifest import SOURCES, labels_seen, read_excluded, read_manifest, validation_paths, version_digest


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)


def recall_per_class(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    total, hit = Counter(y_true), Counter(a for a, b in zip(y_true, y_pred, strict=True) if a == b)
    return {label: hit[label] / total[label] for label in sorted(total)}


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Mean F1 over the labels present in y_true (the classes being evaluated)."""
    labels = sorted(set(y_true))
    scores = []
    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == label and b != label)
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def confusion(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[list[int]]:
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for a, b in zip(y_true, y_pred, strict=True):
        matrix[index[a]][index[b]] += 1
    return matrix


def subset_accuracy(run: dict, labels: set[str]) -> float | None:
    pairs = [(a, b) for a, b in zip(run["y_true"], run["y_pred"], strict=True) if a in labels]
    if not pairs:
        return None
    return sum(a == b for a, b in pairs) / len(pairs)


def rounded(obj, digits: int = config.ROUND_DIGITS):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {str(k): rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    return obj


def dumps(obj) -> str:
    return json.dumps(rounded(obj), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _spread(values: list[float]) -> dict:
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "values": values}


def val_scores(setup: str, runs_dir: Path = config.RUNS) -> dict[str, list[float]]:
    """Validation macro-F1 per model, one value per seed, for a setup."""
    out = {}
    for model in config.MODELS:
        values = []
        for seed in config.SEEDS:
            path = runs_dir / f"A_{model}_r{config.FINAL_ROUND}_s{seed}_{setup}_val.json"
            if not path.exists():
                raise FileNotFoundError(f"{path.name} is missing: run `python -m cropdx train` first")
            run = json.loads(path.read_text())
            values.append(macro_f1(run["y_true"], run["y_pred"]))
        out[model] = values
    return out


def decide(reference: dict[str, list[float]], candidate: dict[str, list[float]]) -> dict:
    """Keep a change only if, for every model, the mean validation macro-F1 gain is larger
    than the reference setup's seed range (max - min over the seeds)."""
    per_model = {}
    for model in sorted(reference):
        ref, cand = reference[model], candidate[model]
        gain = sum(cand) / len(cand) - sum(ref) / len(ref)
        seed_range = max(ref) - min(ref)
        per_model[model] = {"gain": round(gain, 4), "seed_range": round(seed_range, 4), "keep": gain > seed_range}
    return {"keep": all(v["keep"] for v in per_model.values()), "per_model": per_model}


def _load_runs(runs_dir: Path) -> dict[str, dict]:
    runs = {}
    for path in sorted(runs_dir.glob("*.json")):
        runs[path.stem] = json.loads(path.read_text())
    if not runs:
        raise FileNotFoundError(f"no run files in {runs_dir}: run `python -m cropdx train` first")
    return runs


def data_summary(rows: list[dict], excluded: list[dict]) -> dict:
    out: dict = {"sources": {}, "excluded": {}, "rounds": {}, "test": {}}
    for source in SOURCES:
        src = [r for r in rows if r["source"] == source]
        found = len(src) + sum(1 for e in excluded if e["source"] == source)
        clusters = Counter(r["cluster"] for r in src)
        multi = [c for c, n in clusters.items() if n > 1]
        mixed = [c for c in multi if len({r["label"] for r in src if r["cluster"] == c}) > 1]
        out["sources"][source] = {
            "files_found": found,
            "images_kept": len(src),
            "labels": len({r["label"] for r in src}),
            "near_duplicate_clusters": len(multi),
            "images_in_near_duplicate_clusters": sum(clusters[c] for c in multi),
            "near_duplicate_clusters_mixed_labels": len(mixed),
            "largest_cluster": max(clusters.values()),
        }
    reasons = Counter((e["source"], e["reason"].split(":", 1)[0]) for e in excluded)
    for (source, reason), n in sorted(reasons.items()):
        out["excluded"].setdefault(source, {})[reason] = n
    previous: set[str] = set()
    for rnd in config.ROUNDS:
        seen = labels_seen(rows, rnd)
        new_rows = [r for r in rows if r["split"] == "train" and r["round"] == rnd]
        out["rounds"][str(rnd)] = {
            "labels_seen": len(seen),
            "new_labels": sorted(set(seen) - previous),
            "new_train_images": len(new_rows),
            "new_images_of_seen_labels": sum(1 for r in new_rows if r["label"] in previous),
            "train_images_so_far": sum(1 for r in rows if r["split"] == "train" and r["round"] <= rnd),
            "test_images_of_seen_labels": sum(1 for r in rows if r["split"] == "test" and r["label"] in set(seen)),
            "manifest_version_sha256": version_digest(rows, rnd),
        }
        previous = set(seen)
    test = Counter(r["label"] for r in rows if r["split"] == "test")
    train = Counter(r["label"] for r in rows if r["split"] == "train")
    out["test"] = {
        "images": sum(test.values()),
        "per_label": {label: {"test": test[label], "train": train[label]} for label in sorted(test)},
        "smallest_label_test_images": min(test.values()),
        "labels_under_threshold": sorted(label for label, n in test.items() if n < config.SMALL_TEST_CLASS),
    }
    return out


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var


def error_analysis(rows: list[dict], runs: dict[str, dict], setup: str = "base", top: int = 10) -> dict:
    """Where the models fail on the validation split (final round, all seeds), never on the test set."""
    final = config.FINAL_ROUND
    held_out = validation_paths(rows, final)
    source = {r["path"]: r["source"] for r in rows}
    n_train = Counter(r["label"] for r in rows if r["split"] == "train" and r["path"] not in held_out)
    older = set(labels_seen(rows, final - 1))
    out: dict = {"setup": setup, "validation_images": len(held_out), "models": {}}
    for model in config.MODELS:
        vruns = [runs[f"A_{model}_r{final}_s{s}_{setup}_val"] for s in config.SEEDS]
        pairs: Counter = Counter()
        for r in vruns:
            pairs.update((a, b) for a, b in zip(r["y_true"], r["y_pred"], strict=True) if a != b)
        recalls = [recall_per_class(r["y_true"], r["y_pred"]) for r in vruns]
        labels = sorted(recalls[0])
        mean_recall = {label: sum(rc[label] for rc in recalls) / len(recalls) for label in labels}
        by_source, by_age = {}, {}
        for name, keep in (("ibean", lambda p, l: source[p] == "ibean"), ("plantdoc", lambda p, l: source[p] == "plantdoc")):
            by_source[name] = _spread([
                sum(a == b for p, a, b in zip(r["eval_paths"], r["y_true"], r["y_pred"]) if keep(p, a))
                / sum(1 for p, a in zip(r["eval_paths"], r["y_true"]) if keep(p, a))
                for r in vruns
            ])
        for name, keep in (("added_last_round", lambda l: l not in older), ("earlier_rounds", lambda l: l in older)):
            by_age[name] = _spread([
                sum(a == b for a, b in zip(r["y_true"], r["y_pred"]) if keep(a)) / sum(1 for a in r["y_true"] if keep(a))
                for r in vruns
            ])
        out["models"][model] = {
            "accuracy": _spread([accuracy(r["y_true"], r["y_pred"]) for r in vruns]),
            "macro_f1": _spread([macro_f1(r["y_true"], r["y_pred"]) for r in vruns]),
            "accuracy_by_source": by_source,
            "accuracy_by_round_added": by_age,
            "top_confused_pairs": [
                {"true": a, "predicted": b, "count_over_seeds": n}
                for (a, b), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
            ],
            "recall_vs_train_images": {
                "per_label": {label: {"recall": mean_recall[label], "train_images": n_train[label]} for label in labels},
                "spearman": spearman([n_train[label] for label in labels], [mean_recall[label] for label in labels]),
            },
        }
    return out


def iterations(runs_dir: Path = config.RUNS) -> dict:
    """Each change from config.CHANGES, judged on validation macro-F1 against the setup kept so far."""
    current = "base"
    steps = [{"setup": "base", "change": None, "val_macro_f1": {m: _spread(v) for m, v in val_scores(current, runs_dir).items()}}]
    for change, spec in config.CHANGES.items():
        candidate = f"{current}+{change}"
        try:
            scores = val_scores(candidate, runs_dir)
        except FileNotFoundError:
            break
        verdict = decide(val_scores(current, runs_dir), scores)
        steps.append({
            "setup": candidate,
            "change": change,
            "finding": spec["finding"],
            "overrides": spec["overrides"],
            "val_macro_f1": {m: _spread(v) for m, v in scores.items()},
            "decision": verdict,
        })
        if verdict["keep"]:
            current = candidate
    return {"steps": steps, "final_setup": current, "rule": "keep a change only if, for both models, the mean validation macro-F1 gain over 3 seeds is larger than the seed range of the setup kept so far"}


def final_test(runs: dict[str, dict], final_setup: str) -> dict:
    """Before (base setup) and after (final setup) on the fixed test set, 3 seeds each."""
    out = {"final_setup": final_setup, "models": {}}
    for model in config.MODELS:
        entry = {}
        for when, setup in (("before", "base"), ("after", final_setup)):
            suffix = "" if setup == "base" else f"_{setup}_test"
            rs = [runs[f"A_{model}_r{config.FINAL_ROUND}_s{s}{suffix}"] for s in config.SEEDS]
            entry[when] = {
                "setup": setup,
                "accuracy": _spread([accuracy(r["y_true"], r["y_pred"]) for r in rs]),
                "macro_f1": _spread([macro_f1(r["y_true"], r["y_pred"]) for r in rs]),
            }
        out["models"][model] = entry
    return out


def build_metrics(runs_dir: Path = config.RUNS, manifest_csv: Path = config.MANIFEST_CSV, excluded_csv: Path = config.EXCLUDED_CSV) -> dict:
    rows = read_manifest(manifest_csv)
    excluded = read_excluded(excluded_csv)
    runs = _load_runs(runs_dir)
    final = config.FINAL_ROUND

    per_run = {}
    for name, run in sorted(runs.items()):
        if run.get("evaluated_on", "test") != "test":
            continue
        per_run[name] = {
            "accuracy": accuracy(run["y_true"], run["y_pred"]),
            "macro_f1": macro_f1(run["y_true"], run["y_pred"]),
            "test_images": len(run["y_true"]),
            "labels": len(run["labels"]),
            "train_images": run["n_train"],
            "train_seconds": run["train_seconds"],
            "batch_size": run["batch_size"],
        }

    models = {}
    for model in config.MODELS:
        finals = [runs[f"A_{model}_r{final}_s{s}"] for s in config.SEEDS]
        recalls = [recall_per_class(r["y_true"], r["y_pred"]) for r in finals]
        seed0 = runs[f"A_{model}_r{final}_s0"]
        models[model] = {
            "params": seed0["params"],
            "cpu_ms_per_image": seed0["cpu_ms_per_image"],
            "cpu_threads": seed0["cpu_threads"],
            "final": {
                "accuracy": _spread([accuracy(r["y_true"], r["y_pred"]) for r in finals]),
                "macro_f1": _spread([macro_f1(r["y_true"], r["y_pred"]) for r in finals]),
                "train_seconds": _spread([r["train_seconds"] for r in finals]),
                "recall": {label: _spread([rc[label] for rc in recalls]) for label in sorted(recalls[0])},
            },
            "rounds": {
                str(rnd): {
                    "accuracy": per_run[f"A_{model}_r{rnd}_s0"]["accuracy"],
                    "macro_f1": per_run[f"A_{model}_r{rnd}_s0"]["macro_f1"],
                    "labels": per_run[f"A_{model}_r{rnd}_s0"]["labels"],
                }
                for rnd in config.ROUNDS
            },
        }
    detail = config.DETAIL_MODEL  # fixed in config.py; nothing here chooses a model
    seed0 = runs[f"A_{detail}_r{final}_s0"]
    labels = sorted(seed0["labels"])
    recall = models[detail]["final"]["recall"]
    weakest = sorted(sorted(recall, key=lambda label: (recall[label]["mean"], label))[: config.CONFUSION_WEAKEST])
    cm = {
        "model": detail,
        "seed": 0,
        "labels": labels,
        "matrix": confusion(seed0["y_true"], seed0["y_pred"], labels),
        "weakest_labels": weakest,
    }

    first = set(labels_seen(rows, config.ROUNDS[0]))
    strategies: dict = {"seed": 0, "models": {}}
    for model in config.MODELS:
        per_model: dict = {"rounds": {}}
        for rnd in config.ROUNDS[1:]:
            old = set(labels_seen(rows, rnd - 1))
            new = set(labels_seen(rows, rnd)) - old
            entry = {}
            for strategy in ("A", "B"):
                run = runs[f"{strategy}_{model}_r{rnd}_s0"]
                entry[strategy] = {
                    "accuracy_all_seen": accuracy(run["y_true"], run["y_pred"]),
                    "accuracy_old_labels": subset_accuracy(run, old),
                    "accuracy_new_labels": subset_accuracy(run, new),
                    "accuracy_round1_labels": subset_accuracy(run, first),
                    "macro_f1": macro_f1(run["y_true"], run["y_pred"]),
                    "train_images": run["n_train"],
                    "train_seconds": run["train_seconds"],
                }
            per_model["rounds"][str(rnd)] = entry
        r1 = runs[f"A_{model}_r{config.ROUNDS[0]}_s0"]
        per_model["round1"] = {"accuracy": accuracy(r1["y_true"], r1["y_pred"])}
        strategies["models"][model] = per_model

    iters = iterations(runs_dir)
    return {
        "detail_model": detail,
        "error_analysis": error_analysis(rows, runs),
        "final_test": final_test(runs, iters["final_setup"]),
        "iterations": iters,
        "budget": {
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS,
            "input_size": config.INPUT_SIZE,
            "label_smoothing": config.LABEL_SMOOTHING,
            "learning_rate": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
        },
        "confusion_final": cm,
        "data": data_summary(rows, excluded),
        "models": models,
        "runs": per_run,
        "strategies": strategies,
        "versions": seed0["versions"],
    }


def run(out: Path = config.METRICS_JSON) -> dict:
    metrics = build_metrics()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(metrics), encoding="utf-8")
    print(f"wrote {out.relative_to(config.ROOT)}")
    final = config.FINAL_ROUND
    print(f"final round {final}, {len(config.SEEDS)} seeds: mean [min, max]")
    for model in sorted(metrics["models"]):
        f = metrics["models"][model]["final"]
        print(
            f"  {model:14s} accuracy {f['accuracy']['mean']:.4f} [{f['accuracy']['min']:.4f}, {f['accuracy']['max']:.4f}]"
            f"  macro-F1 {f['macro_f1']['mean']:.4f} [{f['macro_f1']['min']:.4f}, {f['macro_f1']['max']:.4f}]"
        )
    return metrics
