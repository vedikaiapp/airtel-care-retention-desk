"""E3: input guard and rate limiter for the care assistant.

Run from the repository root:  python guards.py
Writes outputs/guard_results.csv (the 14 guard tests) and outputs/rate_limit_results.csv.
"""
import csv
import re
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_CHARS = 300
BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}", re.DOTALL)   # one character 8 or more times in a row
RATE_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def guard(text):
    """First matching decision: empty, too_long, blocked_keyword, repeated_chars, otherwise allow."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:          # length as typed, before any trimming
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allows a call at time t when fewer than max_calls allowed calls fall in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed = deque()        # timestamps of allowed calls only; a denied call is not counted

    def allow(self, timestamp):
        while self._allowed and self._allowed[0] <= timestamp - self.window_seconds:
            self._allowed.popleft()
        if len(self._allowed) < self.max_calls:
            self._allowed.append(timestamp)
            return True
        return False


def write_csv(name, header, rows):
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    with open(out / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    with open(ROOT / "data" / "guard_tests.csv", encoding="utf-8", newline="") as f:
        tests = list(csv.DictReader(f))
    assert len(tests) == 14
    rows = []
    for t in tests:
        got = guard(t["text"])
        rows.append((t["test_id"], t["expected"], got, str(got == t["expected"]).lower()))
    write_csv("guard_results.csv", ["test_id", "expected", "got", "pass"], rows)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    write_csv("rate_limit_results.csv", ["index", "timestamp", "allowed"],
              [(i, ts, str(limiter.allow(ts)).lower()) for i, ts in enumerate(RATE_TIMESTAMPS)])
    print("guard tests passed:", sum(r[3] == "true" for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
