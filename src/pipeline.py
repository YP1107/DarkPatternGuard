"""Connects fetcher -> watcher -> classifier -> MySQL for monitored local mock shops."""
import argparse
import hashlib
from pathlib import PurePosixPath
from urllib.parse import urlparse

import pymysql

from src.classifier import classify_snippet
from src.db import get_connection, use_connection
from src.fetcher import FetchError, fetch_html
from src.watcher import record_snapshot

STAGES = ("listing", "basket", "checkout")
MAX_URL_LENGTH = 500  # matches monitored_pages.page_url


def default_shop_name(url: str) -> str:
    """'http://127.0.0.1:8000/brumtickets_clean.html' -> 'brumtickets'."""
    stem = PurePosixPath(urlparse(url).path).stem
    return (stem.split("_")[0] or "unknown")[:120]


def get_or_create_page(url: str, shop_name: str | None = None, stage: str = "checkout") -> int:
    """Return the monitored_pages id for this URL, registering it on first use."""
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"URL is longer than {MAX_URL_LENGTH} characters.")
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}.")
    shop_name = shop_name or default_shop_name(url)

    with get_connection() as conn, conn.cursor() as cur:
        # LAST_INSERT_ID(id) makes lastrowid return the existing id on a duplicate.
        cur.execute(
            """
            INSERT INTO monitored_pages (shop_name, page_url, stage)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE id = LAST_INSERT_ID(id)
            """,
            (shop_name, url, stage),
        )
        return cur.lastrowid


def flag_hash(flag: dict) -> str:
    """Identity of a flag: its label AND its evidence, so one line can carry two different labels."""
    return hashlib.sha256(f"{flag['label']}\n{flag['evidence']}".encode("utf-8")).hexdigest()


def save_flags(
    page_id: int,
    snapshot_id: int,
    flags: list[dict],
    previous_snapshot_id: int | None = None,
    conn=None,
) -> int:
    """
    Save risk flags. Saving the same flag twice does nothing; a bad value raises an error.
    Pass conn to save inside a transaction the caller controls. Returns how many rows were new.
    """
    if not flags:
        return 0

    inserted = 0
    with use_connection(conn) as db, db.cursor() as cur:
        for flag in flags:
            # Only a duplicate is ignored. INSERT IGNORE would also hide other errors.
            cur.execute(
                """
                INSERT INTO risk_flags
                    (page_id, snapshot_id, previous_snapshot_id,
                     changed_snippet, snippet_hash, label, confidence, model_used, explanation)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE id = id
                """,
                (
                    page_id,
                    snapshot_id,
                    previous_snapshot_id,
                    flag["evidence"],
                    flag_hash(flag),
                    flag["label"],
                    flag["confidence"],
                    flag["model_used"],
                    flag["reason"],
                ),
            )
            inserted += cur.rowcount
    return inserted


def run_check(page_id: int, url: str) -> dict:
    """
    Fetch a page, then in ONE transaction: save the snapshot, classify the new text, save the flags.
    If any step fails nothing is saved, so the next run sees the same change again.
    A first capture is classified too, so a page that is risky from the start is reported.
    """
    try:
        html = fetch_html(url)
        with get_connection() as conn:
            result = record_snapshot(page_id, html, conn=conn)
            flags = classify_snippet(result.get("changed_snippet", "")) if result.get("changed") else []
            save_flags(page_id, result["snapshot_id"], flags, result.get("previous_snapshot_id"), conn=conn)
    except FetchError as exc:
        return {"ok": False, "page_id": page_id, "url": url, "error": str(exc)}
    except (pymysql.MySQLError, RuntimeError) as exc:
        return {"ok": False, "page_id": page_id, "url": url, "error": f"Database problem: {exc}"}

    return {"ok": True, "page_id": page_id, "url": url, **result, "flags": flags}


def check_url(url: str, shop_name: str | None = None, stage: str = "checkout") -> dict:
    """Register the page if needed, then check it."""
    try:
        page_id = get_or_create_page(url, shop_name, stage)
    except (pymysql.MySQLError, RuntimeError, ValueError) as exc:
        return {"ok": False, "page_id": None, "url": url, "error": str(exc)}
    return run_check(page_id, url)


def format_outcome(outcome: dict) -> str:
    """One readable block of text per check."""
    label = f"page_id={outcome['page_id']} url={outcome['url']}"
    if not outcome["ok"]:
        return f"[ERROR] {label} -> {outcome['error']}"
    if not outcome["changed"]:
        return f"[NO CHANGE] {label} snapshot_id={outcome['snapshot_id']}"

    flags = outcome.get("flags", [])
    if outcome.get("is_baseline"):
        head = "[BASELINE SAVED - RISKS FOUND]" if flags else "[BASELINE SAVED]"
        lines = [f"{head} {label} snapshot_id={outcome['snapshot_id']}"]
    else:
        snippet = outcome["changed_snippet"] or "(only removals, no new lines)"
        lines = [
            f"[CHANGED] {label} snapshot_id={outcome['snapshot_id']}",
            "--- Added/changed snippet ---",
            snippet,
        ]
    if flags or not outcome.get("is_baseline"):
        lines.append("--- Risk flags saved ---")
        if flags:
            for flag in flags:
                lines.append(f"  * {flag['label']} ({flag['model_used']}): {flag['evidence']}")
        else:
            lines.append("  (none)")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check local mock-shop pages for changes")
    parser.add_argument("urls", nargs="+", help="e.g. http://127.0.0.1:8000/brumtickets_clean.html")
    parser.add_argument("--shop", help="shop name (default: taken from the file name)")
    parser.add_argument("--stage", choices=STAGES, default="checkout")
    args = parser.parse_args(argv)

    failures = 0
    for url in args.urls:
        outcome = check_url(url, args.shop, args.stage)
        print(format_outcome(outcome))
        failures += not outcome["ok"]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())