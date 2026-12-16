"""Offline tests for scripts/prepare_crac_raw.py."""
from __future__ import annotations

from pathlib import Path

import pytest

import prepare_crac_raw as pcr

ROOT = Path(__file__).resolve().parents[1]
CRAC_RAW = ROOT / "data/raw/crac-all.txt"


def test_join_continuation_preserves_cjk_and_ascii_spacing():
    assert pcr._join_continuation("[Q]我国对无线电管理术语做出定义的法规文", "件是：") == (
        "[Q]我国对无线电管理术语做出定义的法规文件是："
    )
    assert pcr._join_continuation("[A]14.000 MHz to", "14.350 MHz") == "[A]14.000 MHz to 14.350 MHz"


@pytest.mark.skipif(not CRAC_RAW.exists(), reason="gitignored CRAC raw file absent")
def test_extracted_crac_raw_passes_full_inventory_and_choice_checks():
    stats = pcr.verify_crac_raw(CRAC_RAW, root=ROOT)
    assert stats["n_pool_unique"] == 1375
    assert stats["n_eval_total"] == 281
    assert stats["n_eval_crac"] == 138
    assert stats["crac_official_a"] == 121
