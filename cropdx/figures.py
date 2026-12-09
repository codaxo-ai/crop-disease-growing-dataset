"""Draw the page's figures from results/metrics.json (and three iBean photos) as WebP.

Matplotlib (Agg) renders a PNG with no software tag, Pillow re-encodes it as WebP:
lossless for the charts, lossy (quality PHOTO_QUALITY) for the photo figure. With
the pinned versions the bytes are identical on every run, which is what
check_figures.py tests.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from PIL import Image  # noqa: E402

from . import config  # noqa: E402
from .manifest import open_rgb, read_manifest  # noqa: E402

FILES = (
    "ibean-examples.webp",
    "accuracy-by-round.webp",
    "cnn-vs-transformer.webp",
    "confusion-matrix.webp",
    "retrain-vs-finetune.webp",
    "confused-pairs.webp",
)
DPI = 100
MAX_WIDTH = 1200
PHOTO_QUALITY = 82  # lossy WebP for the three photographs; the charts stay lossless
CONFUSION_CELL_PX = 25.65  # the cell size of the earlier 30 x 30 matrix
IBEAN_CREDIT = "Images: iBean, Makerere AI Lab. \u00a9 2020 AIR Lab Makerere University, MIT license"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"convnext_tiny": "#257de0", "swin_t": "#f47230"}
MODEL_NAME = {"convnext_tiny": "ConvNeXt-Tiny (CNN)", "swin_t": "Swin-T (transformer)"}
STRATEGY_COLOR = {"A": "#6a4ce2", "B": "#00b894"}
STRATEGY_NAME = {"A": "A: retrain on all data so far", "B": "B: fine-tune on the new batch only"}


def pretty(label: str) -> str:
    crop, condition = label.split("__", 1)
    return f"{crop.replace('_', ' ')}: {condition.replace('_', ' ')}"


def _style() -> None:
    matplotlib.rc_file_defaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig, path: Path, lossless: bool = True) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        if im.width > MAX_WIDTH:
            raise ValueError(f"{path.name} is {im.width} px wide (max {MAX_WIDTH})")
        if lossless:
            im.convert("RGB").save(path, format="WEBP", lossless=True, quality=100, method=6)
        else:
            im.convert("RGB").save(path, format="WEBP", quality=PHOTO_QUALITY, method=6)


def _label_points(ax, xs, ys, others, fmt, first=True):
    """Value label above the point when it is the higher one at that x, below otherwise."""
    for i, (x, y) in enumerate(zip(xs, ys)):
        rival = max((o[i] for o in others), default=None)
        above = rival is None or y > rival or (y == rival and first)
        ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 10 if above else -18), ha="center", fontsize=10, color=TEXT)


def fig_examples(rows: list[dict], raw: Path, path: Path) -> bool:
    picks = {}
    for r in rows:  # rows are sorted by path, so the pick is stable
        if r["source"] == "ibean" and r["split"] == "train" and r["round"] == 1 and r["label"] not in picks:
            picks[r["label"]] = r
    if any(not (raw / r["path"]).exists() for r in picks.values()):
        return False
    fig, axes = plt.subplots(1, len(picks), figsize=(9, 3.6))
    for ax, label in zip(axes, sorted(picks)):
        img = open_rgb(raw / picks[label]["path"])
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((300, 300), Image.Resampling.LANCZOS)
        ax.imshow(img)
        ax.set_title(pretty(label), fontsize=12)
        ax.axis("off")
    fig.text(0.5, 0.03, IBEAN_CREDIT, ha="center", color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.06)
    _save(fig, path, lossless=False)
    return True


def fig_rounds(m: dict, path: Path) -> None:
    rounds = sorted(int(k) for k in m["data"]["rounds"])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    models = sorted(m["models"])
    series = {mm: [m["models"][mm]["rounds"][str(r)]["accuracy"] for r in rounds] for mm in models}
    for k, model in enumerate(models):
        acc = series[model]
        ax.plot(rounds, acc, color=MODEL_COLOR[model], linewidth=2, marker="o", markersize=8, label=MODEL_NAME[model])
        f = m["models"][model]["final"]["accuracy"]
        x = rounds[-1] + (0.14 if k else -0.14)
        ax.errorbar([x], [f["mean"]], yerr=[[f["mean"] - f["min"]], [f["max"] - f["mean"]]], fmt="none", ecolor=MODEL_COLOR[model], elinewidth=2, capsize=4)
        _label_points(ax, rounds, acc, [series[o] for o in models if o != model], "{:.1%}")
    ax.set_xticks(rounds, [f"Round {r}\n{m['data']['rounds'][str(r)]['labels_seen']} classes, {m['data']['rounds'][str(r)]['train_images_so_far']:,} images" for r in rounds])
    ax.set_ylim(0.5, 1.04)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Accuracy on the test images of the classes seen so far")
    ax.set_title("Accuracy as the data grows (seed 0; bars beside round 4 = min to max over 3 seeds)", loc="left")
    ax.set_xlim(rounds[0] - 0.35, rounds[-1] + 0.35)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    _save(fig, path)


def fig_compare(m: dict, path: Path) -> None:
    models = sorted(m["models"])
    last = m["data"]["rounds"][max(m["data"]["rounds"], key=int)]
    panels = [
        (f"Accuracy\n{m['data']['test']['images']} test images", lambda f, mm: f["accuracy"], "{:.1%}", True),
        (f"Macro-F1\n{last['labels_seen']} classes", lambda f, mm: f["macro_f1"], "{:.3f}", True),
        (f"Training time (s)\n{m['budget']['epochs']} epochs, {last['train_images_so_far']:,} images", lambda f, mm: f["train_seconds"], "{:.0f} s", True),
        (f"CPU time per image (ms)\nbatch 1, {m['models'][models[0]]['cpu_threads']} threads", None, "{:.0f} ms", False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 4.2))
    for ax, (title, getter, fmt, ranged) in zip(axes, panels):
        for i, model in enumerate(models):
            if getter is None:
                value, lo, hi = m["models"][model]["cpu_ms_per_image"], None, None
            else:
                s = getter(m["models"][model]["final"], model)
                value, lo, hi = s["mean"], s["min"], s["max"]
            ax.bar(i, value, width=0.6, color=MODEL_COLOR[model])
            if ranged and lo is not None:
                ax.vlines(i, lo, hi, color=TEXT, linewidth=1.5)
            top = hi if hi is not None else value
            ax.annotate(fmt.format(value), (i, top), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10)
        ax.set_xticks(range(len(models)), [MODEL_NAME[mm].replace(" (", "\n(") for mm in models], fontsize=9)
        ax.set_title(title, fontsize=10, loc="left", wrap=True)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    fig.suptitle(
        "Round 4: accuracy, macro-F1 and training time = mean of 3 seeds (black line = min\u2013max); CPU time = seed 0",
        x=0.01, ha="left", fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, path)


def fig_confusion(m: dict, path: Path) -> None:
    """The rows and columns of the weakest classes only; the last column sums every other prediction."""
    cm = m["confusion_final"]
    labels, matrix, keep = cm["labels"], cm["matrix"], cm["weakest_labels"]
    idx = [labels.index(label) for label in keep]
    counts = [[matrix[i][j] for j in idx] + [sum(matrix[i]) - sum(matrix[i][j] for j in idx)] for i in idx]
    rates = [[v / max(1, sum(matrix[i])) for v in row] for i, row in zip(idx, counts)]
    rows, cols = len(keep), len(keep) + 1
    left, right, top, bottom = 230, 20, 70, 230  # px around the matrix
    cell = CONFUSION_CELL_PX
    width, height = left + cols * cell + right, top + rows * cell + bottom
    fig = plt.figure(figsize=(width / DPI, height / DPI))
    ax = fig.add_axes((left / width, bottom / height, cols * cell / width, rows * cell / height))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(counts):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color="white" if rates[i][j] > 0.6 else TEXT)
    ax.axvline(len(keep) - 0.5, color=TEXT, linewidth=1)
    names = [pretty(label) for label in keep]
    ax.set_xticks(range(cols), names + [f"other {len(labels) - len(keep)} classes"], rotation=90, fontsize=10)
    ax.set_yticks(range(rows), names, fontsize=10)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    fig.text(0.01, 1 - 12 / height, f"Confusion matrix, round 4, {MODEL_NAME[cm['model']]}, seed {cm['seed']}", ha="left", va="top", fontsize=12, fontweight="bold")
    fig.text(0.01, 1 - 36 / height, f"The {len(keep)} classes with the lowest recall (counts; shade = share of the row)", ha="left", va="top", fontsize=10, color=MUTED)
    _save(fig, path)


def fig_strategies(m: dict, path: Path) -> None:
    """One row of panels per model: old classes on the left, classes new in each round on the right."""
    s = m["strategies"]
    models = sorted(s["models"])
    panels = [("accuracy_old_labels", "classes seen in earlier rounds"), ("accuracy_new_labels", "classes new in this round")]
    fig, axes = plt.subplots(len(models), 2, figsize=(10.5, 4.2 * len(models)), sharey=True)
    for row, model in zip(axes, models):
        rounds = sorted(int(k) for k in s["models"][model]["rounds"])
        for ax, (key, title) in zip(row, panels):
            series = {st: [s["models"][model]["rounds"][str(r)][st][key] for r in rounds] for st in ("A", "B")}
            for strategy in ("A", "B"):
                vals = series[strategy]
                ax.plot(rounds, vals, color=STRATEGY_COLOR[strategy], linewidth=2, marker="o", markersize=8, label=STRATEGY_NAME[strategy])
                other = series["B" if strategy == "A" else "A"]
                _label_points(ax, rounds, vals, [other], "{:.0%}", first=strategy == "A")
            ax.set_xticks(rounds, [f"Round {r}" for r in rounds])
            ax.set_xlim(rounds[0] - 0.3, rounds[-1] + 0.3)
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.set_title(f"{MODEL_NAME[model]}: {title}", loc="left", fontsize=11)
        row[0].set_ylabel("Test accuracy")
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=10)
    fig.suptitle(f"Retrain vs fine-tune on new data only, both models (seed {s['seed']})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def fig_confused(m: dict, path: Path) -> None:
    ea = m["error_analysis"]
    model = m["detail_model"]
    pairs = ea["models"][model]["top_confused_pairs"]
    names = [f"{pretty(p['true'])}  \u2192  {pretty(p['predicted'])}" for p in pairs][::-1]
    counts = [p["count_over_seeds"] for p in pairs][::-1]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.barh(range(len(counts)), counts, height=0.6, color=MODEL_COLOR[model])
    for i, c in enumerate(counts):
        ax.annotate(str(c), (c, i), textcoords="offset points", xytext=(4, -4), fontsize=10)
    ax.set_yticks(range(len(names)), names, fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(f"Misclassified validation images, {len(config.SEEDS)} seeds summed")
    fig.suptitle(f"Most confused pairs on the validation split, true \u2192 predicted ({MODEL_NAME[model]}, round 4)", x=0.01, ha="left", fontweight="bold")
    ax.margins(x=0.1)
    fig.tight_layout()
    _save(fig, path)


def draw_all(metrics: dict, out_dir: Path, raw: Path = config.RAW, manifest_csv: Path = config.MANIFEST_CSV) -> list[str]:
    """Draw every figure into out_dir; returns the file names drawn (the photo figure needs data/raw)."""
    _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    drawn = []
    if fig_examples(read_manifest(manifest_csv), raw, out_dir / FILES[0]):
        drawn.append(FILES[0])
    fig_rounds(metrics, out_dir / FILES[1])
    fig_compare(metrics, out_dir / FILES[2])
    fig_confusion(metrics, out_dir / FILES[3])
    fig_strategies(metrics, out_dir / FILES[4])
    fig_confused(metrics, out_dir / FILES[5])
    return sorted(drawn + list(FILES[1:]))


def sha256_lines(out_dir: Path, names: list[str]) -> list[str]:
    return [f"{hashlib.sha256((out_dir / n).read_bytes()).hexdigest()}  {n}" for n in sorted(names)]


def run() -> None:
    metrics = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    drawn = draw_all(metrics, config.FIGURES_DIR)
    if FILES[0] not in drawn:
        raise FileNotFoundError("the iBean example photos are missing: run `python -m cropdx fetch` first")
    lines = sha256_lines(config.FIGURES_DIR, drawn)
    config.FIGURES_SHA.write_text("\n".join(lines) + "\n")
    for line in lines:
        print(line)


def redraw_and_compare(tmp: Path | None = None) -> tuple[list[str], list[str]]:
    """Redraw into a temporary folder; return (names that differ from figures.sha256, names skipped)."""
    expected = dict(reversed(line.split("  ", 1)) for line in config.FIGURES_SHA.read_text().splitlines())
    metrics = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        out = Path(d)
        drawn = draw_all(metrics, out)
        got = dict(reversed(line.split("  ", 1)) for line in sha256_lines(out, drawn))
    differ = sorted(n for n in drawn if got[n] != expected.get(n))
    skipped = sorted(set(FILES) - set(drawn))
    return differ, skipped
