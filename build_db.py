"""Part B, Tasks 1 and 2: build data/care.db, load the clean files, prove the constraints.

Run from the repository root:  python build_db.py
Writes outputs/db_counts.csv and outputs/constraint_tests.csv.
Safe to re-run: schema.sql drops and recreates every table.
"""
import csv
import os
import sqlite3

DB_PATH = os.path.join("data", "care.db")
SCHEMA_PATH = "schema.sql"
COUNTS_PATH = os.path.join("outputs", "db_counts.csv")
TESTS_PATH = os.path.join("outputs", "constraint_tests.csv")

# Source file and the columns that go into each table, in table order.
# Bookkeeping columns of the clean subscribers file (*_imputed, billing_mismatch,
# signup_date_invalid) are deliberately absent. subscribers.country is absent too:
# it is filled by its DEFAULT.
SOURCES = {
    "plans": ("data/plans.csv",
              ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]),
    "agents": ("data/agents.csv",
               ["agent_id", "agent_name", "city", "hours_before", "hours_after"]),
    "subscribers": ("data/clean/subscribers.csv",
                    ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
                     "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
                     "signup_date", "cancellation_reason", "retention_offer_declined",
                     "churned"]),
    "tickets": ("data/clean/tickets.csv",
                ["ticket_id", "subscriber_id", "created_at", "category", "channel",
                 "priority", "city", "agent_id", "resolution_hours", "text"]),
    "monthly_usage": ("data/clean/monthly_usage.csv",
                      ["subscriber_id", "month", "data_gb"]),
}
LOAD_ORDER = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]  # parents first

INT_COLUMNS = {"monthly_price_inr", "data_cap_gb", "tenure_months", "support_calls_30d",
               "retention_offer_declined", "churned"}
FLOAT_COLUMNS = {"hours_before", "hours_after", "monthly_charges_inr", "resolution_hours",
                 "data_gb"}
NULLABLE_COLUMNS = {"signup_date", "cancellation_reason", "resolution_hours"}
AUTOPAY = {"Yes": 1, "No": 0}


def connect(path=DB_PATH):
    """Open a connection with foreign-key enforcement on. Every connection goes through here."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def convert(column, value):
    """Turn one CSV string into the Python value stored in SQLite."""
    if value == "":
        if column in NULLABLE_COLUMNS:
            return None
        raise ValueError("empty value in NOT NULL column %s" % column)
    if column == "autopay":
        return AUTOPAY[value]  # KeyError on anything but Yes / No
    if column in INT_COLUMNS:
        return int(value)
    if column in FLOAT_COLUMNS:
        return float(value)
    return value


def read_rows(table):
    path, columns = SOURCES[table]
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in columns if c not in reader.fieldnames]
        if missing:
            raise ValueError("%s lacks columns %s" % (path, missing))
        return [tuple(convert(c, r[c]) for c in columns) for r in reader]


def create_schema(con):
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        con.executescript(f.read())


def load_tables(con):
    """Load every table in one transaction; any failure rolls the whole load back."""
    source_counts = {}
    try:
        for table in LOAD_ORDER:
            rows = read_rows(table)
            columns = SOURCES[table][1]
            sql = "INSERT INTO %s (%s) VALUES (%s)" % (
                table, ", ".join(columns), ", ".join("?" * len(columns)))
            con.executemany(sql, rows)
            source_counts[table] = len(rows)
        con.commit()
    except Exception:
        con.rollback()
        raise
    return source_counts


def count_rows(con):
    return [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in LOAD_ORDER]


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def one_row(con, sql):
    return con.execute(sql).fetchone()


def run_constraint_tests(con):
    """Five invalid inserts that must raise IntegrityError, plus the defaults check.

    Every attempt runs in its own transaction and is rolled back, so no test row survives.
    """
    plan_id = one_row(con, "SELECT plan_id FROM plans ORDER BY plan_id LIMIT 1")[0]
    existing_phone = one_row(con, "SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1")[0]
    agent_id = one_row(con, "SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1")[0]
    existing_id = one_row(con, "SELECT subscriber_id FROM subscribers ORDER BY subscriber_id LIMIT 1")[0]

    sub_sql = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
               "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
               "VALUES (?, ?, ?, 'Delhi', ?, 'month-to-month', 12, 499.0, 1, 0, 0)")
    ticket_sql = ("INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, "
                  "priority, city, agent_id, resolution_hours, text) "
                  "VALUES ('T9999', ?, '2026-08-02T08:00:00', 'billing', 'app', 'Low', 'Delhi', ?, "
                  "NULL, 'test ticket')")

    failing = [
        ("fk_unknown_plan", sub_sql, ("S9001", "Test One", "9000000001", "P99")),
        ("pk_duplicate", sub_sql, (existing_id, "Test Two", "9000000002", plan_id)),
        ("unique_phone", sub_sql, ("S9003", "Test Three", existing_phone, plan_id)),
        ("not_null_name", sub_sql, ("S9004", None, "9000000004", plan_id)),
        ("fk_unknown_subscriber", ticket_sql, ("S9999", agent_id)),
    ]

    results = []
    for test, sql, params in failing:
        raised, message = False, "no error raised"
        try:
            con.execute(sql, params)
        except sqlite3.IntegrityError as e:
            raised, message = True, str(e)
        finally:
            con.rollback()
        results.append((test, str(raised).lower(), message))

    # defaults: leave out country and support_calls_30d, read them back
    try:
        con.execute(
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
            "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES ('S9005', 'Test Five', '9000000005', 'Delhi', ?, 'month-to-month', 12, 499.0, "
            "1, 0, 0)", (plan_id,))
        country, calls = one_row(
            con, "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9005'")
        message = "country=%s;support_calls_30d=%s" % (country, calls)
    finally:
        con.rollback()
    results.append(("defaults", "false", message))
    return results


def main():
    os.makedirs("data", exist_ok=True)
    con = connect()
    try:
        if one_row(con, "PRAGMA foreign_keys")[0] != 1:
            raise RuntimeError("foreign key enforcement is off")
        create_schema(con)
        source_counts = load_tables(con)

        counts = count_rows(con)
        for table, n in counts:
            if n != source_counts[table]:
                raise RuntimeError("%s: %d rows in the database, %d in its source file"
                                   % (table, n, source_counts[table]))
        write_csv(COUNTS_PATH, ["table", "rows"], counts)

        tests = run_constraint_tests(con)
        if count_rows(con) != counts:
            raise RuntimeError("a constraint test left rows behind")
        write_csv(TESTS_PATH, ["test", "raised", "message"], tests)
    finally:
        con.close()

    for table, n in counts:
        print(table, n)
    for test, raised, message in tests:
        print(test, raised, message)


if __name__ == "__main__":
    main()
