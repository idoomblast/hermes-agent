"""``classify_items._parse_scores`` score-domain hardening (shared cron script)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _script():
    path = Path(__file__).resolve().parents[2] / "cron" / "scripts" / "classify_items.py"
    spec = importlib.util.spec_from_file_location("classify_items_script_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


def test_bad_scores_do_not_abort_valid_siblings():
    content = json.dumps(
        [
            {"index": 0, "score": 8, "reason": "urgent"},
            {"index": 1, "score": "1e309", "reason": "bad string"},
            {"index": 2, "score": "9", "reason": "string integer"},
            {"index": 3, "score": True, "reason": "bool"},
            {"index": 4, "score": 11, "reason": "out of range"},
        ]
    )
    # JSON ``1e309`` decodes to ``inf`` — must be rejected per-row, never reach int().
    content = content.replace('"1e309"', "1e309")
    scores = script._parse_scores(content, 5)

    assert set(scores) == {0, 2}
    assert scores[0]["score"] == 8
    assert scores[2]["score"] == 9


def test_non_finite_float_and_overflowing_string_rejected():
    content = (
        '[{"index": 0, "score": 1e309}, {"index": 1, "score": 7.9}, '
        '{"index": 2, "score": "999999999999999999999"}, '
        '{"index": 3, "score": 10.9}, {"index": 4, "score": -0.5}]'
    )
    scores = script._parse_scores(content, 5)

    assert set(scores) == {1}
    assert scores[1]["score"] == 7


def test_missing_index_falls_back_to_position_but_bad_score_skips_row():
    content = '[{"score": 6}, {"score": 2}, {"score": 9}]'
    scores = script._parse_scores(content, 3)

    assert scores[0]["index"] == 0 and scores[0]["score"] == 6
    assert scores[2]["index"] == 2 and scores[2]["score"] == 9


def test_duplicate_index_is_skipped_after_first_valid_row():
    content = '[{"index": 1, "score": 5}, {"index": 1, "score": 9}, {"index": 2, "score": 10}]'
    scores = script._parse_scores(content, 3)

    assert scores[1]["score"] == 5
    assert scores[2]["score"] == 10
