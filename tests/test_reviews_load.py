"""Unit tests for the review sampler's pure logic (no network)."""

from __future__ import annotations

import json

from data.reviews_load import (
    MIN_TEXT_CHARS,
    Review,
    parse_chunk,
    review_id,
    select_stratified,
    stratified_offsets,
    to_review,
)


def _raw(**overrides: object) -> dict:
    base = {
        "user_id": "U1",
        "parent_asin": "B000PARENT",
        "asin": "B000CHILD",
        "timestamp": 1_600_000_000_000,
        "rating": 4.0,
        "title": "Solid",
        "text": "Battery lasts all day and the sound is clear.",
        "helpful_vote": 3,
        "verified_purchase": True,
        "images": [],
    }
    base.update(overrides)
    return base


def test_offsets_one_per_stratum_and_in_bounds() -> None:
    size, strata, read = 10_000_000, 50, 4096
    offsets = stratified_offsets(size, strata, read, seed=7)
    assert len(offsets) == strata
    span = (size - read) // strata
    for i, off in enumerate(offsets):
        assert i * span <= off < (i + 1) * span  # each offset stays in its own slice
        assert off + read <= size


def test_offsets_are_deterministic_per_seed() -> None:
    a = stratified_offsets(1_000_000, 10, 1024, seed=1)
    assert a == stratified_offsets(1_000_000, 10, 1024, seed=1)
    assert a != stratified_offsets(1_000_000, 10, 1024, seed=2)


def test_parse_chunk_drops_partial_edge_lines() -> None:
    full = [json.dumps({"n": i}).encode() for i in range(3)]
    buf = b'tial": 1}\n' + b"\n".join(full) + b'\n{"cut'
    assert [r["n"] for r in parse_chunk(buf, at_file_start=False)] == [0, 1, 2]


def test_parse_chunk_keeps_first_line_at_file_start() -> None:
    buf = b'{"n": 0}\n{"n": 1}\n{"cut'
    assert [r["n"] for r in parse_chunk(buf, at_file_start=True)] == [0, 1]


def test_review_id_is_stable_and_prefixed() -> None:
    a = review_id("ELEC", "U1", "B0", 123)
    assert a == review_id("ELEC", "U1", "B0", 123)
    assert a.startswith("ELEC-") and len(a) == len("ELEC-") + 12
    assert a != review_id("ELEC", "U2", "B0", 123)


def test_to_review_maps_fields_and_drops_reviewer_id() -> None:
    r = to_review(_raw(images=["x.jpg"]), "Electronics", "ELEC")
    assert r is not None
    assert r.category == "Electronics" and r.parent_asin == "B000PARENT"
    assert r.has_images is True and r.verified_purchase is True
    assert r.review_ts.year == 2020
    assert not hasattr(r, "user_id")


def _reviews(*ids: str) -> list[Review]:
    out = []
    for i in ids:
        r = to_review(_raw(user_id=i), "Electronics", "ELEC")
        assert r is not None
        out.append(r)
    return out


def test_select_stratified_caps_each_slice_then_tops_up() -> None:
    a1, a2, a3, b1 = _reviews("a1", "a2", "a3", "b1")
    # Slice A has a reserve; slice B is short. Per-slice cap 2, total 4.
    picked = select_stratified([[a1, a2, a3], [b1]], per_stratum=2, total=4)
    assert [r.review_id for r in picked] == [r.review_id for r in (a1, a2, b1, a3)]


def test_select_stratified_drops_duplicates_across_slices() -> None:
    a1, a2 = _reviews("a1", "a2")
    picked = select_stratified([[a1, a2], [a1]], per_stratum=2, total=10)
    assert len(picked) == 2 and len({r.review_id for r in picked}) == 2


def test_to_review_filters_short_text() -> None:
    assert to_review(_raw(text="x" * (MIN_TEXT_CHARS - 1)), "Electronics", "ELEC") is None
    assert to_review(_raw(text="  "), "Electronics", "ELEC") is None
