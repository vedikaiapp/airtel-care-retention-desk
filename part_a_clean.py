"""Part A, Tasks 3 and 5: subscriber audit and cleaning.

audit_subscribers() READS data/raw_subscribers.csv and reports what is wrong
with it. clean_subscribers() then cleans a copy in the ten steps of the
assignment. Neither function changes the raw file. clean_tickets() fetches the
tickets through the mock API and keeps those of cleaned subscribers.
clean_usage() keeps the usage rows of cleaned subscribers.

Run from the repository root:  python part_a_clean.py
Writes outputs/audit_report.csv, data/clean/subscribers.csv, data/clean/tickets.csv and
data/clean/monthly_usage.csv, outputs/rejected_rows.csv,
outputs/clean_log.json, the clean stage of outputs/validation_report.csv and
outputs/imputation_experiment.csv.
"""
import csv
import hashlib
import json
import os
import random
import statistics

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_MARKERS, is_missing, safe_float, summarise, write_report

RAW_PATH = os.path.join("data", "raw_subscribers.csv")
PLANS_PATH = os.path.join("data", "plans.csv")
AUDIT_PATH = os.path.join("outputs", "audit_report.csv")
CLEAN_SUBSCRIBERS_PATH = os.path.join("data", "clean", "subscribers.csv")
CLEAN_TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
USAGE_PATH = os.path.join("data", "monthly_usage.csv")
CLEAN_USAGE_PATH = os.path.join("data", "clean", "monthly_usage.csv")
USAGE_COLUMNS = ["subscriber_id", "month", "data_gb"]
REJECTED_PATH = os.path.join("outputs", "rejected_rows.csv")
CLEAN_LOG_PATH = os.path.join("outputs", "clean_log.json")
IMPUTATION_PATH = os.path.join("outputs", "imputation_experiment.csv")
IMPUTATION_SEED = 7
IMPUTATION_SAMPLE_SIZE = 200

# Ticket columns exactly as in data/ticket_store.json, in order.
TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
    "city", "agent_id", "resolution_hours", "text",
]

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


# ---------------------------------------------------------------------------
# Ticket cleaning
# ---------------------------------------------------------------------------

def fetch_tickets():
    """Fetch the tickets through the mock API (Task 2); nothing really sleeps."""
    rows, _stats = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    return rows


def clean_tickets(tickets, clean_subs):
    """Keep the tickets of cleaned subscribers and parse created_at.

    tickets: list of ticket dicts (already de-duplicated by fetch_all).
    clean_subs: the cleaned subscribers table.
    Returns (clean_df, rejected_df, stats). rejected_df has columns record_id and
    reason; the reason is orphan_subscriber (the subscriber is not in the clean table).
    Open tickets keep an empty resolution_hours.
    """
    df = pd.DataFrame(tickets, columns=TICKET_COLUMNS)

    orphan = ~df["subscriber_id"].isin(set(clean_subs["subscriber_id"]))
    rejected = pd.DataFrame({"record_id": df.loc[orphan, "ticket_id"],
                             "reason": "orphan_subscriber"}).reset_index(drop=True)
    df = df[~orphan].copy()

    # created_at is parsed (and re-written in the same ISO form), so it is known to be valid.
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    df = df.sort_values("ticket_id").reset_index(drop=True)

    stats = {
        "tickets_in": len(tickets),
        "tickets_out": len(df),
        "rejected_tickets": len(rejected),
        "open_tickets": int(df["resolution_hours"].isna().sum()),
    }
    return df, rejected, stats


def write_clean_tickets(clean, path=CLEAN_TICKETS_PATH):
    """Write data/clean/tickets.csv (an open ticket's resolution_hours is left empty)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Monthly usage cleaning
# ---------------------------------------------------------------------------

def read_raw_usage(path=USAGE_PATH):
    """Read the usage export as strings so nothing is altered on the way in."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_usage(usage, clean_subs):
    """Drop usage rows whose subscriber is not in the clean subscriber table.

    This is the only usage rule in the brief; the other columns are left as
    they are. data_gb is converted to float (and must be numeric)."""
    df = usage[USAGE_COLUMNS].copy()
    orphan = ~df["subscriber_id"].isin(set(clean_subs["subscriber_id"]))
    rejected = pd.DataFrame({
        "record_id": df.loc[orphan, "subscriber_id"] + "|" + df.loc[orphan, "month"],
        "reason": "orphan_subscriber"}).reset_index(drop=True)
    df = df[~orphan].copy()
    df["data_gb"] = df["data_gb"].astype(float)
    df = df.reset_index(drop=True)
    stats = {"usage_rows_in": len(usage), "usage_rows_out": len(df),
             "rejected_usage_rows": len(rejected)}
    return df, rejected, stats


def write_clean_usage(clean, path=CLEAN_USAGE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Shared reports and clean-stage validation
# ---------------------------------------------------------------------------

def build_rejected_rows(sub_rejected, ticket_rejected, usage_rejected):
    """Combine the rejected records returned by the three cleaning functions.

    Columns entity, record_id, reason; subscribers first, then tickets, then
    monthly_usage, each sorted by record_id so the file is deterministic."""
    parts = []
    for entity, frame, id_col in (("subscriber", sub_rejected, "subscriber_id"),
                                  ("ticket", ticket_rejected, "record_id"),
                                  ("monthly_usage", usage_rejected, "record_id")):
        part = pd.DataFrame({"entity": entity, "record_id": frame[id_col],
                             "reason": frame["reason"]})
        parts.append(part.sort_values("record_id", kind="stable"))
    return pd.concat(parts, ignore_index=True)


def write_rejected_rows(rejected, path=REJECTED_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rejected.to_csv(path, index=False)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def run_subscriber_cleaning():
    """One complete, independent run: read raw, clean, write the file, hash it."""
    clean, rejected, stats = clean_subscribers()
    write_clean_subscribers(clean)
    return clean, rejected, stats, file_sha256(CLEAN_SUBSCRIBERS_PATH)


LOG_KEYS = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers",
            "imputed_tenure_months", "imputed_monthly_charges_inr", "imputed_support_calls_30d",
            "billing_mismatch_flagged", "signup_date_invalid_flagged", "subscribers_out",
            "tickets_out", "usage_rows_out", "rejected_tickets", "rejected_usage_rows"]


def build_clean_log(sub_stats, ticket_stats, usage_stats, sha_run1, sha_run2):
    merged = {**sub_stats, **ticket_stats, **usage_stats}
    log = {key: int(merged[key]) for key in LOG_KEYS}
    log["sha256_run1"] = sha_run1
    log["sha256_run2"] = sha_run2
    return log


def write_clean_log(log, path=CLEAN_LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
        f.write("\n")


def write_validation_report(raw, clean):
    """Validate raw and cleaned subscribers (clean as strings) and write both stages."""
    rows = summarise("raw", raw.to_dict("records"))
    rows += summarise("clean", clean.astype(str).to_dict("records"))
    write_report(rows)
    return rows


# ---------------------------------------------------------------------------
# Imputation experiment
# ---------------------------------------------------------------------------

def imputation_experiment(clean, seed=IMPUTATION_SEED, sample_size=IMPUTATION_SAMPLE_SIZE):
    """Measure what each way of imputing monthly_charges_inr costs, in rupees.

    Eligible rows are cleaned subscribers whose charges were neither missing nor
    invalid in the raw file, i.e. monthly_charges_inr_imputed is False (that flag
    is true for both cases), in subscriber_id order. random.Random(seed) draws
    rng.sample(range(n), 200); those charges are hidden. Each strategy then
    estimates them using only the remaining rows, and the same 200 rows are
    scored by every strategy. Returns a list of (strategy, mae_inr).
    """
    eligible = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id")
    plans = eligible["plan_id"].tolist()
    charges = [float(c) for c in eligible["monthly_charges_inr"]]
    n = len(eligible)

    rng = random.Random(seed)
    hidden = set(rng.sample(range(n), sample_size))
    kept = [i for i in range(n) if i not in hidden]       # the only rows estimates may use

    kept_charges = [charges[i] for i in kept]
    global_mean = statistics.mean(kept_charges)
    global_median = statistics.median(kept_charges)
    by_plan = {}
    for i in kept:
        by_plan.setdefault(plans[i], []).append(charges[i])
    plan_median = {plan: statistics.median(values) for plan, values in by_plan.items()}

    errors = {"global_mean": [], "global_median": [], "plan_median": []}
    for i in sorted(hidden):
        errors["global_mean"].append(abs(global_mean - charges[i]))
        errors["global_median"].append(abs(global_median - charges[i]))
        errors["plan_median"].append(abs(plan_median[plans[i]] - charges[i]))
    return [(name, sum(values) / len(values)) for name, values in errors.items()]


def write_imputation_experiment(results, path=IMPUTATION_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "mae_inr"])
        for strategy, mae in results:
            writer.writerow([strategy, round(mae, 2)])


def main():
    results = audit_subscribers()
    write_audit_report(results)
    for check, value in results:
        print(f"{check}: {value}")
    print(f"Audit report written to {AUDIT_PATH}")

    # Two separate full cleaning runs; the second leaves the final file in place.
    _, _, _, sha_run1 = run_subscriber_cleaning()
    clean, sub_rejected, sub_stats, sha_run2 = run_subscriber_cleaning()
    for key, value in sub_stats.items():
        print(f"{key}: {value}")
    print(f"Clean subscribers written to {CLEAN_SUBSCRIBERS_PATH}")

    tickets, ticket_rejected, ticket_stats = clean_tickets(fetch_tickets(), clean)
    write_clean_tickets(tickets)
    for key, value in ticket_stats.items():
        print(f"{key}: {value}")
    print(f"Clean tickets written to {CLEAN_TICKETS_PATH}")

    usage, usage_rejected, usage_stats = clean_usage(read_raw_usage(), clean)
    write_clean_usage(usage)
    for key, value in usage_stats.items():
        print(f"{key}: {value}")
    print(f"Clean usage written to {CLEAN_USAGE_PATH}")

    rejected_rows = build_rejected_rows(sub_rejected, ticket_rejected, usage_rejected)
    write_rejected_rows(rejected_rows)
    print(f"Rejected rows written to {REJECTED_PATH} ({len(rejected_rows)} rows)")

    log = build_clean_log(sub_stats, ticket_stats, usage_stats, sha_run1, sha_run2)
    write_clean_log(log)
    print(f"Clean log written to {CLEAN_LOG_PATH}")

    rows = write_validation_report(read_raw_subscribers(), clean)
    print(f"Validation report written ({len(rows)} rows)")

    experiment = imputation_experiment(clean)
    write_imputation_experiment(experiment)
    for strategy, mae in experiment:
        print(f"{strategy}: {mae:.2f}")
    print(f"Imputation experiment written to {IMPUTATION_PATH}")


if __name__ == "__main__":
    main()
