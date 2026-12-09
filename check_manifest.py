"""Label mapping, manifest order and stability, near-duplicates, the fixed test set."""

from __future__ import annotations

import re
from collections import defaultdict

import pytest

from cropdx import config, manifest
from cropdx.fixture import make_tree

LABEL_RE = re.compile(r"^[a-z_]+__[a-z_]+$")


@pytest.fixture()
def tree(tmp_path):
    return make_tree(tmp_path)


def _build(tree, tmp_path, **kw):
    raw, labels = tree
    return manifest.build(raw, labels, cache=tmp_path / "cache", **kw)


def test_label_mapping_is_complete_and_well_formed():
    rules = manifest.load_labels()
    used = sorted({r.label for r in rules.values() if r.use})
    assert len(used) == 30
    assert all(LABEL_RE.match(label) for label in used)
    assert len(used) == len({r.label for r in rules.values() if r.use})  # one folder per label
    crops = {crop for crops in config.ROUND_CROPS.values() for crop in crops}
    assert {manifest.crop_of(label) for label in used} == crops
    # every folder in the committed manifest and exclusion list is mapped
    for row in manifest.read_manifest() + manifest.read_excluded():
        folder = row["path"].split("/")[2]
        assert (row["source"], folder) in rules


def test_manifest_sorted_and_stable(tree, tmp_path):
    rows_a, excl_a = _build(tree, tmp_path)
    rows_b, excl_b = _build(tree, tmp_path)
    assert rows_a == rows_b and excl_a == excl_b
    assert [r["path"] for r in rows_a] == sorted(r["path"] for r in rows_a)
    manifest.write_csv(rows_a, manifest.MANIFEST_FIELDS, tmp_path / "a.csv")
    manifest.write_csv(rows_b, manifest.MANIFEST_FIELDS, tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_exact_duplicates_kept_once_and_unused_class_dropped(tree, tmp_path):
    rows, excluded = _build(tree, tmp_path)
    shas = [r["sha256"] for r in rows]
    assert len(shas) == len(set(shas))
    reasons = defaultdict(int)
    for e in excluded:
        reasons[e["reason"].split(":", 1)[0]] += 1
    assert reasons["exact_duplicate_of"] == 7  # one byte copy in each of the 7 used classes
    assert reasons["class_not_used"] == 14  # the whole "Unused leaf" folder
    assert not any("Unused leaf" in r["path"] for r in rows)


def test_near_duplicate_clusters_never_split(tree, tmp_path):
    rows, _ = _build(tree, tmp_path)
    near = {r["path"]: r for r in rows if r["path"].endswith(("img_00.png", "img_00_near.png"))}
    for path, row in near.items():
        twin = path.replace("img_00.png", "img_00_near.png") if path.endswith("img_00.png") else path.replace("_near", "")
        assert near[twin]["cluster"] == row["cluster"]
    splits = defaultdict(set)
    for r in rows:
        splits[r["cluster"]].add(r["split"])
    assert all(len(s) == 1 for s in splits.values())


def test_committed_manifest_keeps_clusters_together():
    splits = defaultdict(set)
    for r in manifest.read_manifest():
        splits[r["cluster"]].add(r["split"])
    assert all(len(s) == 1 for s in splits.values())


def test_test_set_does_not_depend_on_the_rounds(tree, tmp_path, monkeypatch):
    rows, _ = _build(tree, tmp_path)
    monkeypatch.setattr(config, "ROUND_CROPS", {1: ("apple", "bean"), 2: ("corn",), 3: ("tomato",)})
    monkeypatch.setattr(config, "ROUNDS", (1, 2, 3))
    monkeypatch.setattr(config, "FINAL_ROUND", 3)
    monkeypatch.setattr(config, "FIRST_SHARE", 0.3)
    other, _ = _build(tree, tmp_path)
    test_a = [r["path"] for r in rows if r["split"] == "test"]
    test_b = [r["path"] for r in other if r["split"] == "test"]
    assert test_a == test_b and test_a
    assert [r["round"] for r in rows] != [r["round"] for r in other]


def test_committed_test_set_is_fixed_across_versions():
    rows = manifest.read_manifest()
    assert [r["path"] for r in rows] == sorted(r["path"] for r in rows)
    assert all((r["split"] == "test") == (r["round"] == 0) for r in rows)
    test = [r["path"] for r in rows if r["split"] == "test"]
    for rnd in config.ROUNDS:
        version = manifest.version_rows(rows, rnd)
        assert [r["path"] for r in version if r["split"] == "test"] == test
    # every label has a test share, and each version only adds rows
    labels = {r["label"] for r in rows}
    assert labels == {r["label"] for r in rows if r["split"] == "test"}
    sizes = [len(manifest.version_rows(rows, rnd)) for rnd in config.ROUNDS]
    assert sizes == sorted(sizes)


def test_validation_split_comes_from_training_images_only(tree, tmp_path):
    rows, _ = _build(tree, tmp_path)
    held_out = manifest.validation_paths(rows)
    by_path = {r["path"]: r for r in rows}
    assert held_out and all(by_path[p]["split"] == "train" for p in held_out)
    sides = defaultdict(set)
    for r in rows:
        if r["split"] == "train":
            sides[r["cluster"]].add(r["path"] in held_out)
    assert all(len(s) == 1 for s in sides.values())
    assert manifest.validation_paths(rows) == held_out


def test_committed_validation_split_never_touches_the_test_set():
    rows = manifest.read_manifest()
    held_out = manifest.validation_paths(rows)
    test = {r["path"] for r in rows if r["split"] == "test"}
    assert held_out and not (held_out & test)
    sides = defaultdict(set)
    for r in rows:
        if r["split"] == "train":
            sides[r["cluster"]].add(r["path"] in held_out)
    assert all(len(s) == 1 for s in sides.values())
