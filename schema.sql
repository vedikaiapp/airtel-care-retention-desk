-- Part B, Task 1: relational schema for data/care.db (SQLite).
-- Run through build_db.py, which opens every connection with
-- PRAGMA foreign_keys = ON (SQLite does not enforce foreign keys otherwise).
-- Tables are dropped child-first so the script can be re-run on an existing file.

DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id           TEXT    NOT NULL PRIMARY KEY,
    plan_name         TEXT    NOT NULL UNIQUE,
    line              TEXT    NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb       INTEGER NOT NULL
);

CREATE TABLE agents (
    agent_id     TEXT NOT NULL PRIMARY KEY,
    agent_name   TEXT NOT NULL,
    city         TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after  REAL NOT NULL
);

-- signup_date and cancellation_reason are the only nullable columns.
-- autopay is stored as 1 (Yes) or 0 (No).
-- country is new in the database (not in the clean CSV) and takes its default.
CREATE TABLE subscribers (
    subscriber_id            TEXT    NOT NULL PRIMARY KEY,
    name                     TEXT    NOT NULL,
    phone                    TEXT    NOT NULL UNIQUE,
    city                     TEXT    NOT NULL,
    plan_id                  TEXT    NOT NULL REFERENCES plans (plan_id),
    contract                 TEXT    NOT NULL,
    tenure_months            INTEGER NOT NULL,
    monthly_charges_inr      REAL    NOT NULL,
    support_calls_30d        INTEGER NOT NULL DEFAULT 0,
    autopay                  INTEGER NOT NULL,
    signup_date              TEXT,
    cancellation_reason      TEXT,
    retention_offer_declined INTEGER NOT NULL,
    churned                  INTEGER NOT NULL,
    country                  TEXT    NOT NULL DEFAULT 'India'
);

-- resolution_hours is NULL for tickets that are still open.
CREATE TABLE tickets (
    ticket_id        TEXT NOT NULL PRIMARY KEY,
    subscriber_id    TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    created_at       TEXT NOT NULL,
    category         TEXT NOT NULL,
    channel          TEXT NOT NULL,
    priority         TEXT NOT NULL,
    city             TEXT NOT NULL,
    agent_id         TEXT NOT NULL REFERENCES agents (agent_id),
    resolution_hours REAL,
    text             TEXT NOT NULL
);

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    month         TEXT NOT NULL,
    data_gb       REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month)
);
