"""BIRD prompt format: schemas render in the analyst's layout, names quoted for SQLite."""

from __future__ import annotations

from training.bird import messages, quote, render_schema

TABLES = {
    "db_id": "schools",
    "table_names_original": ["schools", "frpm"],
    "column_names_original": [[-1, "*"], [0, "CDSCode"], [0, "School"], [1, "CDSCode"],
                              [1, "Free Meal Count (K-12)"]],
    "column_types": ["text", "text", "text", "text", "real"],
    "primary_keys": [1, [3]],
    "foreign_keys": [[3, 1]],
}


def test_schema_renders_keys_joins_and_quotes() -> None:
    text = render_schema(TABLES)
    assert text == (
        "TABLE schools\n  CDSCode: text, primary key\n  School: text\n\n"
        "TABLE frpm\n  CDSCode: text, primary key, joins schools.CDSCode\n"
        "  `Free Meal Count (K-12)`: real"
    )


def test_quote_only_when_needed() -> None:
    assert quote("School") == "School" and quote("Percent (%)") == "`Percent (%)`"


def test_hint_is_appended_only_when_present() -> None:
    assert messages("S", "Q?", "  ")[1]["content"] == "Q?"
    assert messages("S", "Q?", "x refers to y")[1]["content"] == "Q?\nHint: x refers to y"
    assert messages("S", "Q?", None)[0]["content"].endswith("S\n")
