"""E5: priority queue of 25 tickets, urgency only against risk aware.

Run from the repository root (after part_e_extract.py and part_d_model.py):  python part_e_queue.py
Takes the accepted extractions (max_attempts = 2), attaches created_at, risk band and churn
probability, and writes outputs/priority_queue.csv (risk-aware queue) and queue_evaluation.json.
A queue's churn rate is the share of its distinct subscribers with churned = 1.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load_accepted():
    """The accepted extractions joined to their ticket, risk band and churn probability."""
    extraction = pd.read_csv(OUT / "extraction_results.csv")
    accepted = extraction[extraction["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv(OUT / "churn_scores.csv")
    merged = (accepted.merge(tickets, on="ticket_id", how="left", validate="one_to_one")
              .merge(scores, on="subscriber_id", how="left", validate="many_to_one"))
    assert len(accepted) == 293 and len(merged) == 293
    assert not merged[["subscriber_id", "created_at", "risk_band", "churn_probability"]].isna().any().any()
    return merged


def build_queue(df, with_risk):
    """Top 25 by the whole key tuple (ticket_id is unique, so no tie remains)."""
    def key(row):
        k = (URGENCY_ORDER[row.urgency],)
        if with_risk:
            k += (BAND_ORDER[row.risk_band],)
        return k + (row.created_at, row.ticket_id)
    ordered = sorted(df.itertuples(index=False), key=key)[:QUEUE_SIZE]
    return pd.DataFrame(ordered, columns=df.columns)


def churn_rate(queue, churned):
    """Share of the queue's distinct subscribers with churned = 1."""
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churned.loc[subscribers].mean())


def main():
    features = pd.read_csv(OUT / "subscriber_features.csv").set_index("subscriber_id")
    churned = features["churned"]
    df = load_accepted()
    assert df["subscriber_id"].isin(churned.index).all()

    urgency_only = build_queue(df, with_risk=False)
    risk_aware = build_queue(df, with_risk=True)
    assert len(urgency_only) == len(risk_aware) == QUEUE_SIZE

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]] \
        .to_csv(OUT / "priority_queue.csv", index=False, lineterminator="\n")

    base = float(churned.mean())
    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    result = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": n_u,
        "urgency_only_churn_rate": round(rate_u, 4),
        "risk_aware_distinct_subscribers": n_r,
        "risk_aware_churn_rate": round(rate_r, 4),
        "risk_aware_lift": round(rate_r / base, 4),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open(OUT / "queue_evaluation.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
