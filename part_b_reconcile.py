"""Part B, Task 4: reconcile the SQL answers with pandas and DuckDB.

Rounding note (why every comparison allows 0.01 plus floating-point error):
SQLite's ROUND(x, 2) rounds an exact half away from zero, while pandas (NumPy) rounds it to the
even digit, so the two engines can differ by exactly 0.01 on an exact half. The q08 row of
S1861 is -15.63 in SQLite and -15.62 in pandas, and abs(-15.63 - -15.62) is
0.010000000000001563. A literal abs(a - b) <= 0.01 fails on that row, so numbers are compared
with abs(a - b) <= 0.01 + 1e-9.

Run from the repository root, after build_db.py and run_queries.py:
    python part_b_reconcile.py
Writes outputs/sql_pandas_reconciliation.csv, outputs/q01_unpaged_rows.txt,
outputs/engine_comparison.csv and outputs/subscriber_features.csv (a copy of the q09 output).

The "pandas" and "duckdb" sides are computed from the clean CSV files, never from the SQL
output files. The SQL side is read from outputs/sql_<name>.csv as written by run_queries.py.
"""
import os
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOLERANCE = 0.01 + 1e-9
TIMING_REPEATS = 5  # each engine is timed this many times; the fastest run is recorded

SUBSCRIBERS_PATH = "data/clean/subscribers.csv"
TICKETS_PATH = "data/clean/tickets.csv"
USAGE_PATH = "data/clean/monthly_usage.csv"
PLANS_PATH = "data/plans.csv"
DB_PATH = "data/care.db"
QUERIES_PATH = "queries.sql"

RECONCILIATION_PATH = "outputs/sql_pandas_reconciliation.csv"
UNPAGED_PATH = "outputs/q01_unpaged_rows.txt"
ENGINE_PATH = "outputs/engine_comparison.csv"
Q09_PATH = "outputs/sql_q09_features.csv"
FEATURES_PATH = "outputs/subscriber_features.csv"

SORT_KEYS = {
    "q02_plan_summary": ["plan_id"],
    "q03_plan_leftjoin": ["plan_id"],
    "q05_set_operations": [],
    "q07_top_per_city": ["city", "row_num"],
    "q08_usage_trend": ["subscriber_id"],
}


# ---------------------------------------------------------------- inputs

def load_inputs():
    """The independent source: the clean CSV files (plans and usage as read by Part B)."""
    subscribers = pd.read_csv(SUBSCRIBERS_PATH, usecols=[
        "subscriber_id", "city", "plan_id", "monthly_charges_inr", "churned"])
    tickets = pd.read_csv(TICKETS_PATH, usecols=["ticket_id", "subscriber_id", "category"])
    usage = pd.read_csv(USAGE_PATH)
    plans = pd.read_csv(PLANS_PATH, usecols=["plan_id", "plan_name"])
    return subscribers, tickets, usage, plans


def read_sql_result(name):
    return pd.read_csv("outputs/sql_%s.csv" % name)


def read_queries():
    """Split queries.sql into {name: sql} exactly as run_queries.py does."""
    with open(QUERIES_PATH, encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


# ---------------------------------------------------------------- comparison

def frames_match(sql_df, other_df, sort_keys):
    """Same shape, same columns; numbers within TOLERANCE, NULL matches NULL only."""
    if len(sql_df) != len(other_df) or list(sql_df.columns) != list(other_df.columns):
        return False
    a, b = sql_df, other_df
    if sort_keys:
        a = a.sort_values(sort_keys).reset_index(drop=True)
        b = b.sort_values(sort_keys).reset_index(drop=True)
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            if not (np.isnan(x) == np.isnan(y)).all():
                return False
            both = ~np.isnan(x)
            if not (np.abs(x[both] - y[both]) <= TOLERANCE).all():
                return False
        else:
            if not ((x == y) | (x.isna() & y.isna())).all():
                return False
    return True


# ---------------------------------------------------------------- pandas versions

def pandas_q02(subscribers, plans):
    merged = subscribers.merge(plans, on="plan_id", how="inner")
    g = merged.groupby("plan_id")
    out = pd.DataFrame({
        "subscribers": g.size(),
        "avg_charges_inr": g["monthly_charges_inr"].mean().round(2),
        "churn_rate_pct": (100.0 * g["churned"].sum() / g.size()).round(2),
    }).reset_index()
    return out


def pandas_q03(subscribers, plans):
    merged = plans.merge(subscribers[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    counts = merged.groupby(["plan_id", "plan_name"])["subscriber_id"].count()  # skips NaN
    return counts.rename("subscribers").reset_index()


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),  # UNION ALL keeps the overlap twice
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                        ascending=[True, False, True])
    g = df.groupby("city")
    df["row_num"] = g.cumcount() + 1
    df["rnk"] = g["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = g["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = g["monthly_charges_inr"].transform("mean").round(2)
    top = df[df["row_num"] <= 3]
    return top.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    g = df.groupby("subscriber_id")["data_gb"]
    df["prev_gb"] = g.shift(1)
    df["avg3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    oct_rows = df[df["month"] == "2026-10"]
    return pd.DataFrame({
        "subscriber_id": oct_rows["subscriber_id"],
        "usage_oct_gb": oct_rows["data_gb"],
        "usage_sep_gb": oct_rows["prev_gb"],
        "usage_change_pct": (100.0 * (oct_rows["data_gb"] - oct_rows["prev_gb"])
                             / oct_rows["prev_gb"]).round(2),
        "usage_3m_avg_gb": oct_rows["avg3"].round(2),
    }).reset_index(drop=True)


# ---------------------------------------------------------------- DuckDB versions

def duckdb_q07(subscribers):
    # duckdb.sql finds the DataFrame called `subscribers` in this function's scope.
    return duckdb.sql("""
        WITH ranked AS (
            SELECT city, subscriber_id, monthly_charges_inr,
                   ROW_NUMBER() OVER (PARTITION BY city
                                      ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
                   RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                   DENSE_RANK() OVER (PARTITION BY city
                                      ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                   AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
               ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
        FROM ranked WHERE row_num <= 3
        ORDER BY city, row_num
    """).df()


def duckdb_q08(usage):
    # duckdb.sql finds the DataFrame called `usage` in this function's scope.
    return duckdb.sql("""
        WITH windowed AS (
            SELECT subscriber_id, month, data_gb,
                   LAG(data_gb) OVER w AS prev_gb,
                   AVG(data_gb) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg3_gb
            FROM usage
            WINDOW w AS (PARTITION BY subscriber_id ORDER BY month)
        )
        SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
               ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
               ROUND(avg3_gb, 2) AS usage_3m_avg_gb
        FROM windowed WHERE month = '2026-10'
        ORDER BY subscriber_id
    """).df()


# ---------------------------------------------------------------- SQLite + timing

def run_sqlite(con, sql):
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def fastest(fn):
    best = None
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best


def q01_unpaged_count(con, queries):
    """The q01 filter with its LIMIT/OFFSET clause removed, counted by SQLite."""
    unpaged, n = re.subn(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"],
                         flags=re.I)
    if n != 1:
        raise RuntimeError("q01_filter has no trailing LIMIT/OFFSET clause to remove")
    unpaged = re.sub(r"\s+ORDER BY[^()]*$", "", unpaged, flags=re.I)  # order is irrelevant to a count
    return con.execute("SELECT COUNT(*) FROM (%s)" % unpaged).fetchone()[0]


# ---------------------------------------------------------------- main

def main():
    os.makedirs("outputs", exist_ok=True)
    subscribers, tickets, usage, plans = load_inputs()
    queries = read_queries()
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    # --- reconciliation: SQL output against an independently computed frame
    others = [
        ("q02_plan_summary", "pandas", pandas_q02(subscribers, plans)),
        ("q03_plan_leftjoin", "pandas", pandas_q03(subscribers, plans)),
        ("q05_set_operations", "pandas", pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", pandas_q07(subscribers)),
        ("q08_usage_trend", "pandas", pandas_q08(usage)),
        ("q07_top_per_city", "duckdb", duckdb_q07(subscribers)),
    ]
    rows = []
    for query, engine, other in others:
        sql_df = read_sql_result(query)
        other = other[list(sql_df.columns)] if set(sql_df.columns) <= set(other.columns) else other
        match = frames_match(sql_df, other, SORT_KEYS[query])
        rows.append((query, engine, len(sql_df), len(other), str(match).lower()))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]) \
        .to_csv(RECONCILIATION_PATH, index=False, lineterminator="\n")

    # --- q01 without LIMIT/OFFSET
    with open(UNPAGED_PATH, "w", encoding="utf-8", newline="") as f:
        f.write("%d\n" % q01_unpaged_count(con, queries))

    # --- timings: q07 and q08 in each engine (query execution only, data already loaded)
    timings = [
        ("sqlite", "q07", fastest(lambda: run_sqlite(con, queries["q07_top_per_city"]))),
        ("sqlite", "q08", fastest(lambda: run_sqlite(con, queries["q08_usage_trend"]))),
        ("pandas", "q07", fastest(lambda: pandas_q07(subscribers))),
        ("pandas", "q08", fastest(lambda: pandas_q08(usage))),
        ("duckdb", "q07", fastest(lambda: duckdb_q07(subscribers))),
        ("duckdb", "q08", fastest(lambda: duckdb_q08(usage))),
    ]
    pd.DataFrame([(e, q, round(s, 6)) for e, q, s in timings],
                 columns=["engine", "query", "seconds"]) \
        .to_csv(ENGINE_PATH, index=False, lineterminator="\n")

    # --- the feature table is a byte copy of the q09 output
    shutil.copyfile(Q09_PATH, FEATURES_PATH)
    con.close()

    for r in rows:
        print(*r)
    for t in timings:
        print(*t)


if __name__ == "__main__":
    main()
