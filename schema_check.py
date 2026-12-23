"""Part A, Task 4: validate subscriber records against a schema.

The validator only REPORTS problems. It never normalises a value: a contract
written "One-Year" is a violation, not something to fix.

Run from the repository root:  python schema_check.py
Writes outputs/validation_report.csv: the raw-stage rows and, once
data/clean/subscribers.csv exists, the clean-stage rows.
"""
import csv
import os
from collections import Counter

import pandas as pd

# The schema exactly as given in the assignment.
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_MARKERS = {"", "NA", "null", "None"}   # text that means "no value"
RAW_PATH = os.path.join("data", "raw_subscribers.csv")
CLEAN_PATH = os.path.join("data", "clean", "subscribers.csv")
REPORT_PATH = os.path.join("outputs", "validation_report.csv")


def is_missing(value):
    """True for None, or text that is empty (after trimming) or NA / null / None."""
    if value is None:
        return True
    return str(value).strip() in MISSING_MARKERS


def safe_int(value):
    """Convert to int, or return None if that is impossible (never raises).

    Strict on purpose: "30" is fine but "30.0" is not an integer string.
    """
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Convert to float, or return None if that is impossible (never raises)."""
    try:
        number = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    return number if number == number and number not in (float("inf"), float("-inf")) else None


CONVERTERS = {"int": safe_int, "float": safe_float}


def validate_field(value, rules):
    """Return the first rule a single value breaks, or None if it passes.

    Order: required, type, min, max, allowed. A broken rule stops later checks.
    """
    if is_missing(value):
        # A missing value only breaks "required"; other rules are skipped.
        return "required" if rules.get("required") else None

    # Strings are compared exactly as given (no trimming, no case change).
    number = value
    if rules["type"] in CONVERTERS:
        number = CONVERTERS[rules["type"]](value)
        if number is None:
            return "type"

    if "min" in rules and number < rules["min"]:
        return "min"
    if "max" in rules and number > rules["max"]:
        return "max"
    if "allowed" in rules and value not in rules["allowed"]:
        return "allowed"
    return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs for every field of the record that fails."""
    problems = []
    for field, rules in schema.items():
        broken = validate_field(record.get(field), rules)
        if broken:
            problems.append((field, broken))
    return problems


def summarise(stage, records, schema=SCHEMA):
    """Validate every record; return report rows [stage, field, rule, violations].

    One row per (field, rule) pair that occurred, sorted by field then rule,
    followed by the ALL row with the number of records that have any violation.
    """
    counts, rows_with_violation = Counter(), 0
    for record in records:
        problems = validate_record(record, schema)
        counts.update(problems)
        rows_with_violation += bool(problems)
    rows = [[stage, field, rule, n] for (field, rule), n in sorted(counts.items())]
    rows.append([stage, "ALL", "rows_with_any_violation", rows_with_violation])
    return rows


def write_report(rows, path=REPORT_PATH):
    """Write the report (columns stage, field, rule, violations)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "field", "rule", "violations"])
        writer.writerows(rows)


def main():
    # dtype=str and keep_default_na=False keep placeholders such as "NA" visible.
    raw = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
    rows = summarise("raw", raw.to_dict("records"))
    if os.path.exists(CLEAN_PATH):
        clean = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
        rows += summarise("clean", clean.to_dict("records"))
    write_report(rows)
    for row in rows:
        print(*row, sep=",")
    print(f"Validation report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
