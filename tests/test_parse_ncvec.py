"""Offline checks that official NCVEC items next to deletions still parse."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest

from build_seeds import RAW_DIR, parse_ncvec

_OFFICIAL = ("technician-official.txt", "general-official.txt", "extra-official.txt")
_MISSING = [n for n in _OFFICIAL if not (RAW_DIR / n).is_file()]

# data/raw/*-official.txt is gitignored; skip in a clean checkout.
pytestmark = pytest.mark.skipif(
    bool(_MISSING), reason=f"official NCVEC raw files not present: {_MISSING}"
)

RECOVERED = {
    "G1A03": "B",
    "G1C07": "C",
    "G1E08": "B",
    "G2E02": "B",
    "G6B08": "D",
    "G8B13": "C",
    "G9C05": "A",
    "G9D12": "A",
    "E2A12": "C",
    "E4D04": "B",
    "E6D06": "D",
    "E9E09": "C",
}
DELETED = {
    "G1A04", "G1C08", "G1C09", "G1C10", "G1E09", "G6B09", "G8C01", "G9C06", "G9D13",
    "E2A13", "E4D05", "E6D07", "E9E10",
}


def _all():
    return (
        parse_ncvec(RAW_DIR / "technician-official.txt")
        + parse_ncvec(RAW_DIR / "general-official.txt")
        + parse_ncvec(RAW_DIR / "extra-official.txt")
    )


def test_official_active_counts():
    tech = parse_ncvec(RAW_DIR / "technician-official.txt")
    gen = parse_ncvec(RAW_DIR / "general-official.txt")
    extra = parse_ncvec(RAW_DIR / "extra-official.txt")
    assert len(tech) == 409
    assert len(gen) == 423
    assert len(extra) == 599
    assert len(tech) + len(gen) + len(extra) == 1431


def test_items_beside_deletions_are_kept():
    by_id = {it["source_id"]: it for it in _all()}
    for qid, letter in RECOVERED.items():
        assert qid in by_id, qid
        assert by_id[qid]["letter"] == letter
        assert len(by_id[qid]["choices"]) == 4
        assert by_id[qid]["gold"]


def test_deleted_items_are_not_seeds():
    ids = {it["source_id"] for it in _all()}
    assert not (ids & DELETED)


def test_g2e02_accepts_official_missing_space_after_letter():
    item = next(it for it in parse_ncvec(RAW_DIR / "general-official.txt") if it["source_id"] == "G2E02")
    assert item["choices"]["D"].startswith("A DX spotting system")
