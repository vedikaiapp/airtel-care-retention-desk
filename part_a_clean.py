"""Part A, Tasks 3 and 5: subscriber audit and cleaning.

audit_subscribers() READS data/raw_subscribers.csv and reports what is wrong
with it. clean_subscribers() then cleans a copy in the ten steps of the
assignment. Neither function changes the raw file. (Ticket and usage cleaning
come later.)

Run from the repository root:  python part_a_clean.py
Writes outputs/audit_report.csv and data/clean/subscribers.csv.
"""
import csv
import os

import pandas as pd

from schema_check import MISSING_MARKERS, is_missing, safe_float

RAW_PATH = os.path.join("data", "raw_subscribers.csv")
PLANS_PATH = os.path.join("data", "plans.csv")
AUDIT_PATH = os.path.join("outputs", "audit_report.csv")
CLEAN_SUBSCRIBERS_PATH = os.path.join("data", "clean", "subscribers.csv")

# The 19 columns of data/clean/subscribers.csv, in order.
CLEAN_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
    "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
    "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
    "billing_mismatch", "signup_date_invalid",
]

TENURE_MIN, TENURE_MAX = 1, 72


def read_raw_subscribers(path=RAW_PATH):
    """Read the raw export as text only, so placeholders such as 'NA' stay visible."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def count_missing(series):
    """Count values that are empty after trimming, or NA / null / None."""
    return int(series.map(is_missing).sum())


def audit_subscribers(raw=None, plans=None):
    """Measure the data-quality problems of the raw subscriber export.

    Returns a list of (check, value) pairs in the exact order the assignment
    requires. The input DataFrames are only read, never modified.
    """
    if raw is None:
        raw = read_raw_subscribers()
    if plans is None:
        plans = pd.read_csv(PLANS_PATH, dtype=str, keep_default_na=False)

    # Duplicates: exact ones first, then repeated keys among what is left.
    without_exact = raw.drop_duplicates()
    exact_duplicates = len(raw) - len(without_exact)
    key_duplicates = int(without_exact.duplicated(subset="subscriber_id").sum())

    # Numeric views of the text columns; None where a value cannot be read.
    # Plain lists (not Series) so that None stays None instead of becoming NaN.
    tenure = [safe_float(v) for v in raw["tenure_months"]]
    charges = [safe_float(v) for v in raw["monthly_charges_inr"]]
    total = [safe_float(v) for v in raw["total_billed_inr"]]

    # Out of range / not positive only count values that are present and numeric.
    tenure_bad = sum(t is not None and not TENURE_MIN <= t <= TENURE_MAX for t in tenure)
    charges_bad = sum(c is not None and c <= 0 for c in charges)

    # Billing mismatch: only rows with a valid tenure and positive charges.
    mismatch = 0
    for t, c, tot in zip(tenure, charges, total):
        if t is None or c is None or not TENURE_MIN <= t <= TENURE_MAX or c <= 0:
            continue
        if tot is None or abs(tot - t * c) > 1e-9:
            mismatch += 1

    bad_dates = pd.to_datetime(raw["signup_date"], errors="coerce").isna()

    # Unknown plan: a plan_id that is present but not listed in plans.csv.
    known_plans = set(plans["plan_id"])
    unknown_plans = raw["plan_id"].map(lambda p: not is_missing(p) and p not in known_plans)

    return [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", count_missing(raw["tenure_months"])),
        ("missing_monthly_charges_inr", count_missing(raw["monthly_charges_inr"])),
        ("missing_support_calls_30d", count_missing(raw["support_calls_30d"])),
        ("missing_plan_id", count_missing(raw["plan_id"])),
        ("contract_distinct_raw", int(raw["contract"].nunique())),   # whitespace and case count
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", tenure_bad),
        ("monthly_charges_not_positive", charges_bad),
        ("billing_total_mismatch", mismatch),
        ("unparseable_signup_date", int(bad_dates.sum())),
        ("unknown_plan_id", int(unknown_plans.sum())),
    ]


def write_audit_report(results, path=AUDIT_PATH):
    """Write outputs/audit_report.csv with columns check,value."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["check", "value"])
        writer.writerows(results)


# ---------------------------------------------------------------------------
# Subscriber cleaning (the ten steps of the assignment, in order)
# ---------------------------------------------------------------------------

def trim_all(df):
    """Step 1: trim every column and collapse repeated inner spaces."""
    return df.apply(lambda col: col.map(lambda v: " ".join(v.split())))


def mark_missing(df):
    """Step 2: turn "", NA, null and None into missing, except in cancellation_reason
    (an empty string there is legitimate: the subscriber did not cancel)."""
    out = df.copy()
    for col in out.columns:
        if col != "cancellation_reason":
            out[col] = out[col].mask(out[col].isin(MISSING_MARKERS))
    return out


def standardise_text(df):
    """Step 3: name and city to title case, phone to its last 10 digits, contract to canonical form."""
    out = df.copy()
    out["name"] = out["name"].str.title()
    out["city"] = out["city"].str.title()
    out["phone"] = out["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    out["contract"] = (out["contract"].str.lower().str.replace(" ", "-", regex=False)
                       .str.replace("mnth-to-month", "month-to-month", regex=False))
    return out


def drop_duplicates(df):
    """Step 4: drop exact duplicates (keep first); for a repeated subscriber_id keep the
    row with the latest last_updated, and on a tie the one later in the file.

    Returns (frame, exact_dropped, stale_dropped).
    """
    unique = df.drop_duplicates()
    exact_dropped = len(df) - len(unique)

    ranked = unique.assign(
        _updated=pd.to_datetime(unique["last_updated"], errors="coerce").fillna(pd.Timestamp.min),
        _position=range(len(unique)),
    )
    # Sorting by (date, file position) puts the winner last in each key group.
    ranked = ranked.sort_values(["_updated", "_position"], kind="stable")
    kept = ranked.drop_duplicates(subset="subscriber_id", keep="last")
    kept = kept.sort_values("_position").drop(columns=["_updated", "_position"])
    return kept, exact_dropped, len(unique) - len(kept)


def reject_bad_plans(df, plans):
    """Step 5: reject rows whose plan_id is missing or not in plans.csv.

    Returns (kept_rows, rejected) where rejected has columns subscriber_id, reason.
    """
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(set(plans["plan_id"]))
    reason = pd.Series("", index=df.index).mask(missing, "missing_plan_id").mask(unknown, "unknown_plan_id")
    rejected = pd.DataFrame({"subscriber_id": df.loc[reason != "", "subscriber_id"],
                             "reason": reason[reason != ""]})
    return df[reason == ""].copy(), rejected.reset_index(drop=True)


def convert_numbers(df):
    """Step 6: convert numeric columns. A tenure outside 1 to 72 and charges of 0 or
    below become missing (NaN)."""
    out = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                "total_billed_inr", "retention_offer_declined", "churned"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out.loc[~out["tenure_months"].between(TENURE_MIN, TENURE_MAX), "tenure_months"] = float("nan")
    out.loc[out["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = float("nan")
    return out


def impute(df):
    """Step 7: fill missing tenure and support calls with the overall median, and missing
    charges with the median of the same plan. Each column gets a <column>_imputed flag
    that is true for every value that was missing after step 6."""
    out = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        out[col + "_imputed"] = out[col].isna()
    out["tenure_months"] = out["tenure_months"].fillna(out["tenure_months"].median())
    out["support_calls_30d"] = out["support_calls_30d"].fillna(out["support_calls_30d"].median())
    plan_median = out.groupby("plan_id")["monthly_charges_inr"].transform("median")
    out["monthly_charges_inr"] = out["monthly_charges_inr"].fillna(plan_median)
    return out


def clean_signup_date(df):
    """Step 8: write valid dates as YYYY-MM-DD; an unreadable date becomes "" and is flagged."""
    out = df.copy()
    parsed = pd.to_datetime(out["signup_date"], errors="coerce")
    out["signup_date_invalid"] = parsed.isna()
    out["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return out


def flag_billing_mismatch(df):
    """Step 9: true where total_billed_inr differs from tenure x charges, judged only on
    rows where neither value was imputed. total_billed_inr itself is never altered."""
    out = df.copy()
    judged = ~out["tenure_months_imputed"] & ~out["monthly_charges_inr_imputed"]
    differs = (out["total_billed_inr"] - out["tenure_months"] * out["monthly_charges_inr"]).abs() > 1e-9
    out["billing_mismatch"] = judged & differs
    return out


def finish_subscribers(df):
    """Step 10: sort by subscriber_id, reset the index, fix integer columns and column order."""
    out = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        out[col] = out[col].astype(int)
    return out[CLEAN_COLUMNS]


def clean_subscribers(raw=None, plans=None):
    """Clean the raw subscriber export. Works on copies, so the result is repeatable.

    Returns (clean_df, rejected_df, stats). stats holds the cleaning counts that
    outputs/clean_log.json will need later.
    """
    if raw is None:
        raw = read_raw_subscribers()
    if plans is None:
        plans = pd.read_csv(PLANS_PATH, dtype=str, keep_default_na=False)

    df = mark_missing(trim_all(raw))                    # steps 1 and 2
    df = standardise_text(df)                           # step 3
    df, exact_dropped, stale_dropped = drop_duplicates(df)      # step 4
    df, rejected = reject_bad_plans(df, plans)          # step 5
    df = convert_numbers(df)                            # step 6
    df = impute(df)                                     # step 7
    df = clean_signup_date(df)                          # step 8
    df = flag_billing_mismatch(df)                      # step 9
    clean = finish_subscribers(df)                      # step 10

    stats = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
    }
    return clean, rejected, stats


def write_clean_subscribers(clean, path=CLEAN_SUBSCRIBERS_PATH):
    """Write data/clean/subscribers.csv."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean.to_csv(path, index=False)


def main():
    results = audit_subscribers()
    write_audit_report(results)
    for check, value in results:
        print(f"{check}: {value}")
    print(f"Audit report written to {AUDIT_PATH}")

    clean, rejected, stats = clean_subscribers()
    write_clean_subscribers(clean)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Clean subscribers written to {CLEAN_SUBSCRIBERS_PATH}")


if __name__ == "__main__":
    main()
