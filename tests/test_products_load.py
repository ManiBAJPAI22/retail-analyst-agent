"""Unit tests for the metadata loader's parsing and range scanning (no network)."""

from __future__ import annotations

import json
import random

import pytest

from data.products_load import extract_parent_asin, scan_range, to_row


def _file(n: int, trailing_newline: bool = True, seed: int = 0) -> tuple[bytes, list[str]]:
    rng = random.Random(seed)
    asins = [f"B{i:09d}" for i in range(n)]
    lines = [
        json.dumps(
            {
                "main_category": "Amazon Home",
                "title": "x" * rng.randrange(1, 200),  # uneven line lengths
                "categories": ["Home & Kitchen", "Bedding"],
                "parent_asin": a,
                "price": "None",
            }
        ).encode()
        for a in asins
    ]
    data = b"\n".join(lines) + (b"\n" if trailing_newline else b"")
    return data, asins


def _scan_all(data: bytes, wanted: set[str], n_ranges: int, block: int) -> list[str]:
    def read_block(offset: int, n: int) -> bytes:
        return data[offset : offset + n]

    bounds = [len(data) * i // n_ranges for i in range(n_ranges + 1)]
    found: list[str] = []
    for i in range(n_ranges):
        rows = scan_range(read_block, bounds[i], bounds[i + 1], wanted, "Home", block)
        found.extend(r["parent_asin"] for r in rows)
    return found


def test_extract_parent_asin() -> None:
    assert extract_parent_asin(b'{"a": 1, "parent_asin": "B0XYZ", "b": 2}') == "B0XYZ"
    assert extract_parent_asin(b'{"a": 1}') is None


@pytest.mark.parametrize("n_ranges", [1, 2, 7, 64])
@pytest.mark.parametrize("block", [37, 256, 1 << 16])  # 37 B is smaller than any line
@pytest.mark.parametrize("trailing_newline", [True, False])
def test_every_wanted_line_found_exactly_once(
    n_ranges: int, block: int, trailing_newline: bool
) -> None:
    data, asins = _file(300, trailing_newline)
    wanted = set(asins[::3]) | {asins[0], asins[-1]}  # include first and last lines
    found = _scan_all(data, wanted, n_ranges, block)
    assert sorted(found) == sorted(wanted)  # no loss, no duplicates


def test_range_boundary_exactly_at_line_start() -> None:
    data, asins = _file(10)
    second_line_start = data.index(b"\n") + 1

    def read_block(offset: int, n: int) -> bytes:
        return data[offset : offset + n]

    wanted = set(asins)
    first = scan_range(read_block, 0, second_line_start, wanted, "Home", 64)
    rest = scan_range(read_block, second_line_start, len(data), wanted, "Home", 64)
    assert [r["parent_asin"] for r in first] == [asins[0]]
    assert [r["parent_asin"] for r in rest] == asins[1:]


def test_to_row_coerces_price_and_lists() -> None:
    row = to_row({"parent_asin": "B1", "price": "None", "categories": None}, "Home")
    assert row["price"] is None and row["categories"] == []
    assert to_row({"parent_asin": "B1", "price": "19.99"}, "Home")["price"] == 19.99
