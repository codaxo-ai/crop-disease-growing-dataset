"""The figures are redrawn from metrics.json and compared byte for byte (no GPU)."""

from __future__ import annotations

import warnings

from PIL import Image

from cropdx import config, figures


def test_figures_reproduce_byte_for_byte(tmp_path):
    differ, skipped = figures.redraw_and_compare(tmp_path)
    assert differ == []
    if skipped:
        warnings.warn(f"not compared (needs `python -m cropdx fetch`): {', '.join(skipped)}", stacklevel=1)


def test_committed_figures_match_the_hash_list():
    lines = config.FIGURES_SHA.read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == sorted(figures.FILES)
    assert figures.sha256_lines(config.FIGURES_DIR, list(figures.FILES)) == lines


def test_figures_are_webp_and_at_most_1200_px():
    for name in figures.FILES:
        with Image.open(config.FIGURES_DIR / name) as im:
            assert im.format == "WEBP"
            assert im.width <= figures.MAX_WIDTH
