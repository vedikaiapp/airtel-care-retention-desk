"""E1: validated ticket extraction with retry and feedback, measured at max_attempts 1, 2 and 3.

Run from the repository root:  python part_e_extract.py
Writes outputs/extraction_tradeoff.csv, extraction_results.csv (max_attempts = 2),
prompt_cleaning.json and extraction_quality.json. The model is the offline mock_extract.
"""
import csv
import json
from pathlib import Path

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
TICKETS = ROOT / "data" / "clean" / "tickets.csv"
SAMPLE = 300
SHIPPED_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Call the model up to max_attempts times; return the outcome and the prompts' total length.

    A failed attempt adds a feedback line (before MESSAGE:) that starts with
    'Your previous response was invalid:'. Replies are never repaired."""
    feedback, reason, prompt_chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            reason, detail = "parse", str(exc)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "result": result, "prompt_chars": prompt_chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason,
            "result": None, "prompt_chars": prompt_chars}


def load_sample():
    with open(TICKETS, encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["ticket_id"])[:SAMPLE]
    assert len(rows) == SAMPLE
    return rows


def run(rows, max_attempts):
    return [extract(r["ticket_id"], clean_for_prompt(r["text"]), max_attempts) for r in rows]


def write_csv(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_json(name, data):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main():
    OUT.mkdir(exist_ok=True)
    rows = load_sample()
    tradeoff, shipped = [], None
    for max_attempts in (1, 2, 3):
        outcomes = run(rows, max_attempts)
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        calls = sum(o["attempts"] for o in outcomes)
        tradeoff.append((max_attempts, accepted, SAMPLE - accepted, "%.4f" % (calls / SAMPLE),
                         sum(o["prompt_chars"] for o in outcomes)))
        if max_attempts == SHIPPED_ATTEMPTS:
            shipped = outcomes
    write_csv("extraction_tradeoff.csv",
              ["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"], tradeoff)

    write_csv("extraction_results.csv",
              ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
              [(r["ticket_id"], o["status"], o["attempts"], o["failure_reason"],
                o["result"]["issue_type"] if o["result"] else "",
                o["result"]["urgency"] if o["result"] else "") for r, o in zip(rows, shipped)])

    before = sum(len(r["text"]) for r in rows)
    after = sum(len(clean_for_prompt(r["text"])) for r in rows)
    write_json("prompt_cleaning.json", {"chars_before": before, "chars_after": after,
                                        "reduction_pct": round((before - after) / before * 100, 2)})

    done = [(r, o) for r, o in zip(rows, shipped) if o["status"] == "accepted"]
    agree = sum(o["result"]["issue_type"] == CATEGORY_TO_ISSUE[r["category"]] for r, o in done)
    write_json("extraction_quality.json", {"accepted": len(done),
                                           "issue_type_agreement": round(agree / len(done), 4)})
    print("accepted per max_attempts:", [t[1] for t in tradeoff])


if __name__ == "__main__":
    main()
