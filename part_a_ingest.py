"""Part A, Task 1: ingest all support tickets from the paginated (mock) ticket API.

Run from the repository root:  python part_a_ingest.py
Writes outputs/ingest_report.json.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5     # give up on a page after this many failures in a row
REPORT_PATH = os.path.join("outputs", "ingest_report.json")


class ApiRequestError(RuntimeError):
    """Non-retryable API error (HTTP 400 / 401). Keeps the status code for reporting."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def build_headers():
    """Build the Authorization header. The token is read here and never printed."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": f"Bearer {token}"}


def backoff_seconds(failure_count):
    """Exponential backoff for the n-th consecutive failure: 1, 2, 4 (then stays at 4)."""
    return min(2 ** (failure_count - 1), 4)


def raise_for_client_error(response):
    """Raise immediately (no retry) for 400 / 401. The message never includes headers."""
    if response.status_code in (400, 401):
        raise ApiRequestError(
            response.status_code,
            f"Non-retryable API error {response.status_code}: {response.json()}",
        )


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch every ticket page by page, retrying 429s and timeouts.

    Returns (rows, stats): rows are unique tickets (first occurrence of each
    ticket_id kept, original order and content preserved); stats holds the
    ingestion counters. The auth-failure fields are filled in by main().
    """
    headers = build_headers()
    rows, seen_ids = [], set()
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": None,
    }

    page = 1
    failures = 0                          # consecutive failures on the current page
    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            wait = backoff_seconds(failures)
        else:
            raise_for_client_error(response)          # 400 / 401: stop, no retry
            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                retry_after = response.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else backoff_seconds(failures)
            elif response.ok:
                failures = 0                          # success resets the counter
                batch = response.json()
                if not batch:                         # first empty page: we are done
                    break
                stats["pages_with_data"] += 1
                stats["raw_rows_fetched"] += len(batch)
                for ticket in batch:
                    if ticket["ticket_id"] not in seen_ids:
                        seen_ids.add(ticket["ticket_id"])
                        rows.append(ticket)
                page += 1
                continue
            else:
                raise RuntimeError(f"Unexpected API status {response.status_code}")

        # Only reached after a 429 or a timeout: give up or wait, then retry same page.
        if failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(f"Page {page} failed {failures} times in a row; giving up")
        stats["simulated_wait_seconds"] += wait
        sleep(wait)

    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = stats["raw_rows_fetched"] - len(rows)
    return rows, stats


def check_auth_failure():
    """Call a fresh API once without credentials; return (status_code, retried)."""
    fresh_api = MockTicketAPI()
    try:
        response = fresh_api.get(page=1, per_page=50)      # no headers on purpose
        raise_for_client_error(response)
    except ApiRequestError as err:
        # Exactly one call was made, so nothing was retried.
        return err.status_code, fresh_api.calls > 1
    return None, False


def main():
    api = MockTicketAPI()
    rows, stats = fetch_all(api, sleep=lambda s: None)     # no real waiting
    stats["auth_failure_status"], stats["auth_failure_retried"] = check_auth_failure()

    os.makedirs("outputs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Fetched {stats['raw_rows_fetched']} rows -> {stats['unique_tickets']} unique "
          f"({stats['duplicates_removed']} duplicates removed)")
    print(f"API calls: {stats['api_calls']}, pages with data: {stats['pages_with_data']}, "
          f"429s: {stats['rate_limited_429']}, timeouts: {stats['timeouts']}, "
          f"simulated wait: {stats['simulated_wait_seconds']}s")
    print(f"Auth failure test: status {stats['auth_failure_status']}, "
          f"retried: {stats['auth_failure_retried']}")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
