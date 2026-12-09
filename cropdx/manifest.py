"""Build the versioned manifest: one row per kept image, with its label, split and round.

The manifest is the study's database. A row never moves between train and test;
a new round only appends rows. Version k of the data set is every test row plus
the train rows with round <= k.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from . import config
from .fetch import sha256_file

MANIFEST_FIELDS = ("path", "sha256", "source", "label", "split", "round", "cluster", "phash")
EXCLUDED_FIELDS = ("path", "sha256", "source", "folder", "reason")
SOURCES = ("ibean", "plantdoc")


class ManifestError(RuntimeError):
    pass


@dataclass(frozen=True)
class LabelRule:
    source: str
    folder: str
    label: str
    use: bool


def crop_of(label: str) -> str:
    return label.split("__", 1)[0]


def load_labels(path: Path = config.LABELS_CSV) -> dict[tuple[str, str], LabelRule]:
    rules: dict[tuple[str, str], LabelRule] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["source"], row["folder"])
            if key in rules:
                raise ManifestError(f"{path.name}: folder listed twice: {key}")
            label = row["label"]
            if label.count("__") != 1 or label != label.lower() or " " in label:
                raise ManifestError(f"{path.name}: label {label!r} is not <crop>__<condition>")
            rules[key] = LabelRule(row["source"], row["folder"], label, row["use"] == "1")
    return rules


def intro_round(crop: str) -> int:
    for rnd in config.ROUNDS:
        if crop in config.ROUND_CROPS[rnd]:
            return rnd
    raise ManifestError(f"crop {crop!r} is not in any round of config.ROUND_CROPS")


def scan(raw: Path) -> list[tuple[str, str, str]]:
    """(relative path, source, class folder) for every image file, sorted by path."""
    found = []
    for source in SOURCES:
        base = raw / source
        if not base.is_dir():
            raise ManifestError(f"{base} is missing: run `python -m cropdx fetch` first")
        for split_dir in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                for f in sorted(class_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in config.IMAGE_SUFFIXES:
                        found.append((f.relative_to(raw).as_posix(), source, class_dir.name))
    return sorted(found)


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def cache_path(sha: str, cache: Path = config.CACHE) -> Path:
    return cache / f"{sha}.png"


def write_cache(img: Image.Image, dest: Path, side: int = config.CACHE_SIDE) -> None:
    w, h = img.size
    scale = side / min(w, h)
    size = (max(side, round(w * scale)), max(side, round(h * scale)))
    small = img.resize(size, Image.Resampling.BICUBIC)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    small.save(tmp, format="PNG", compress_level=1)
    tmp.replace(dest)


def _order_key(*parts: str) -> str:
    return hashlib.sha256("|".join((config.SPLIT_SALT, *parts)).encode()).hexdigest()


def _clusters(phashes: list[int], max_distance: int) -> list[int]:
    """Union-find over all pairs within max_distance bits; returns a root per index."""
    n = len(phashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.array(phashes, dtype=np.uint64)
    for i in range(n - 1):
        dist = np.bitwise_count(arr[i + 1 :] ^ arr[i])
        for j in np.nonzero(dist <= max_distance)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(i) for i in range(n)]


def build(
    raw: Path = config.RAW,
    labels_csv: Path = config.LABELS_CSV,
    cache: Path | None = config.CACHE,
    max_distance: int = config.PHASH_MAX_DISTANCE,
) -> tuple[list[dict], list[dict]]:
    rules = load_labels(labels_csv)
    files = scan(raw)
    if not files:
        raise ManifestError(f"no images found under {raw}")

    candidates, excluded = [], []
    for rel, source, folder in files:
        rule = rules.get((source, folder))
        if rule is None:
            raise ManifestError(f"{rel}: folder {folder!r} of {source} is not in {labels_csv.name}")
        sha = sha256_file(raw / rel)
        base = {"path": rel, "sha256": sha, "source": source}
        if not rule.use:
            excluded.append({**base, "folder": folder, "reason": "class_not_used"})
            continue
        try:
            img = open_rgb(raw / rel)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is excluded, with its reason
            excluded.append({**base, "folder": folder, "reason": f"unreadable:{type(exc).__name__}"})
            continue
        ph = str(imagehash.phash(img))
        if cache is not None and not cache_path(sha, cache).exists():
            write_cache(img, cache_path(sha, cache))
        candidates.append({**base, "folder": folder, "label": rule.label, "phash": ph})

    # Exact duplicates: keep one copy (the first path); drop all copies if their labels disagree.
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_sha[row["sha256"]].append(row)
    kept = []
    for sha in sorted(by_sha):
        group = sorted(by_sha[sha], key=lambda r: r["path"])
        if len({r["label"] for r in group}) > 1:
            excluded += [{k: r[k] for k in EXCLUDED_FIELDS[:-1]} | {"reason": "label_conflict"} for r in group]
            continue
        kept.append(group[0])
        excluded += [{k: r[k] for k in EXCLUDED_FIELDS[:-1]} | {"reason": f"exact_duplicate_of:{group[0]['path']}"} for r in group[1:]]
    kept.sort(key=lambda r: r["path"])

    # Near-duplicate clusters on the perceptual hash.
    roots = _clusters([int(r["phash"], 16) for r in kept], max_distance)
    members: dict[int, list[int]] = defaultdict(list)
    for i, root in enumerate(roots):
        members[root].append(i)
    for idx in members.values():
        cid = min(kept[i]["sha256"] for i in idx)[:12]
        for i in idx:
            kept[i]["cluster"] = cid

    # Fixed test set: per label, whole clusters in a salted-hash order until the share is reached.
    cluster_rows: dict[str, list[dict]] = defaultdict(list)
    for row in kept:
        cluster_rows[row["cluster"]].append(row)
    cluster_label = {}
    for cid, rows in cluster_rows.items():
        counts = Counter(r["label"] for r in rows)
        cluster_label[cid] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    by_label: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(cluster_rows):
        by_label[cluster_label[cid]].append(cid)
    test_clusters = set()
    for label in sorted(by_label):
        cids = sorted(by_label[label], key=lambda c: _order_key("test", c))
        total = sum(len(cluster_rows[c]) for c in cids)
        target = math.ceil(config.TEST_FRACTION * total)
        taken = 0
        for cid in cids:
            if taken >= target:
                break
            test_clusters.add(cid)
            taken += len(cluster_rows[cid])

    # Rounds: a label's training images arrive FIRST_SHARE in its crop's round, the rest one round later.
    train_by_label: dict[str, list[dict]] = defaultdict(list)
    for row in kept:
        if row["cluster"] in test_clusters:
            row["split"], row["round"] = "test", 0
        else:
            row["split"] = "train"
            train_by_label[row["label"]].append(row)
    for label in sorted(train_by_label):
        first = intro_round(crop_of(label))
        later = min(first + 1, config.FINAL_ROUND)
        rows = sorted(train_by_label[label], key=lambda r: (_order_key("round", r["cluster"]), r["path"]))
        n_first = math.ceil(config.FIRST_SHARE * len(rows)) if later != first else len(rows)
        for k, row in enumerate(rows):
            row["round"] = first if k < n_first else later

    manifest = sorted(({k: row[k] for k in MANIFEST_FIELDS} for row in kept), key=lambda r: r["path"])
    excluded = sorted(excluded, key=lambda r: (r["path"], r["reason"]))
    return manifest, excluded


def validation_paths(rows: list[dict], rnd: int = config.FINAL_ROUND) -> set[str]:
    """A validation split of the training images seen up to `rnd`: VAL_FRACTION of each label,
    whole near-duplicate clusters at a time, in a salted-hash order. The test set is not touched."""
    train = [r for r in rows if r["split"] == "train" and r["round"] <= rnd]
    cluster_rows: dict[str, list[dict]] = defaultdict(list)
    for row in train:
        cluster_rows[row["cluster"]].append(row)
    by_label: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(cluster_rows):
        counts = Counter(r["label"] for r in cluster_rows[cid])
        by_label[sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]].append(cid)
    held_out: set[str] = set()
    for label in sorted(by_label):
        cids = sorted(by_label[label], key=lambda c: _order_key("val", c))
        target = math.ceil(config.VAL_FRACTION * sum(len(cluster_rows[c]) for c in cids))
        taken = 0
        for cid in cids:
            if taken >= target:
                break
            held_out.update(r["path"] for r in cluster_rows[cid])
            taken += len(cluster_rows[cid])
    return held_out


def write_csv(rows: list[dict], fields: tuple[str, ...], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})


def read_manifest(path: Path = config.MANIFEST_CSV) -> list[dict]:
    if not path.exists():
        raise ManifestError(f"{path} is missing: run `python -m cropdx manifest` first")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["round"] = int(row["round"])
    return rows


def read_excluded(path: Path = config.EXCLUDED_CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def labels_seen(rows: list[dict], rnd: int) -> list[str]:
    return sorted({r["label"] for r in rows if r["split"] == "train" and r["round"] <= rnd})


def version_rows(rows: list[dict], rnd: int) -> list[dict]:
    """Version `rnd` of the data set: the fixed test set plus every train row up to that round."""
    return [r for r in rows if r["split"] == "test" or r["round"] <= rnd]


def version_digest(rows: list[dict], rnd: int) -> str:
    h = hashlib.sha256()
    for r in version_rows(rows, rnd):
        h.update(f"{r['path']},{r['sha256']},{r['label']},{r['split']},{r['round']}\n".encode())
    return h.hexdigest()


def summary(rows: list[dict], excluded: list[dict]) -> list[str]:
    lines = []
    for source in SOURCES:
        src = [r for r in rows if r["source"] == source]
        clusters = Counter(r["cluster"] for r in src)
        multi = sorted(c for c, n in clusters.items() if n > 1)
        lines.append(
            f"{source}: kept {len(src)}, labels {len({r['label'] for r in src})}, "
            f"near-duplicate clusters {len(multi)} holding {sum(clusters[c] for c in multi)} images"
        )
    reasons = Counter(e["reason"].split(":", 1)[0] for e in excluded)
    for reason in sorted(reasons):
        lines.append(f"excluded {reason}: {reasons[reason]}")
    for rnd in config.ROUNDS:
        train = sum(1 for r in rows if r["split"] == "train" and r["round"] <= rnd)
        lines.append(f"round {rnd}: labels {len(labels_seen(rows, rnd))}, train images so far {train}")
    lines.append(f"test images {sum(1 for r in rows if r['split'] == 'test')}")
    return lines


def run(raw: Path = config.RAW) -> None:
    rows, excluded = build(raw)
    write_csv(rows, MANIFEST_FIELDS, config.MANIFEST_CSV)
    write_csv(excluded, EXCLUDED_FIELDS, config.EXCLUDED_CSV)
    for line in summary(rows, excluded):
        print(line)
