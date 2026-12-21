"""Unit tests for the category mapping (no warehouse needed)."""

from __future__ import annotations

from collections import Counter

import pytest

from data.build_mapping import Rule, load_rules, match

RULES = [
    Rule("Electronics", (), "Electronics", None),
    Rule("Electronics", ("Electronics", "Camera & Photo"), "Electronics", "cameras"),
    Rule("Electronics", ("Electronics", "Camera & Photo", "Video"), "Electronics", "camcorders"),
    Rule("Home_and_Kitchen", (), "Home", None),
]


def test_longest_prefix_wins() -> None:
    path = ["Electronics", "Camera & Photo", "Video", "Camcorders"]
    assert match("Electronics", path, RULES).tpcds_class == "camcorders"


def test_shorter_prefix_when_deeper_rule_does_not_apply() -> None:
    path = ["Electronics", "Camera & Photo", "Lenses"]
    assert match("Electronics", path, RULES).tpcds_class == "cameras"


def test_unmatched_or_empty_path_falls_back_to_category_default() -> None:
    for path in ([], ["Electronics", "Computers & Accessories"]):
        rule = match("Electronics", path, RULES)
        assert rule.path == () and rule.tpcds_category == "Electronics"
        assert rule.tpcds_class is None


def test_rules_only_apply_to_their_source_category() -> None:
    # A Home product with an Electronics-looking path must not pick up an Electronics class.
    rule = match("Home_and_Kitchen", ["Electronics", "Camera & Photo"], RULES)
    assert rule.tpcds_category == "Home" and rule.tpcds_class is None


def test_missing_default_is_an_error() -> None:
    with pytest.raises(ValueError):
        match("Toys", ["Toys"], RULES)


def test_shipped_map_has_one_default_per_source_and_keeps_commas() -> None:
    rules = load_rules()
    defaults = Counter(r.source_category for r in rules if not r.path)
    assert defaults == {"Electronics": 1, "Home_and_Kitchen": 1}
    # Amazon category names contain commas; CSV quoting must keep them intact.
    assert ("Electronics", "Headphones, Earbuds & Accessories") in {r.path for r in rules}
    # No duplicate (source, path) rules: the longest-prefix choice would be ambiguous.
    keys = Counter((r.source_category, r.path) for r in rules)
    assert max(keys.values()) == 1
