from contextlib import contextmanager

import pymysql
import pytest

from src import pipeline
from src.fetcher import FetchError


@pytest.fixture()
def fake_db(monkeypatch):
    """Stands in for the database connection and records how the transaction ended."""
    log = {"entered": 0, "error": None}

    @contextmanager
    def fake_connection():
        log["entered"] += 1
        try:
            yield object()
        except Exception as exc:
            log["error"] = exc
            raise

    monkeypatch.setattr(pipeline, "get_connection", fake_connection)
    return log


def test_default_shop_name():
    assert pipeline.default_shop_name("http://127.0.0.1:8000/brumtickets_clean.html") == "brumtickets"
    assert pipeline.default_shop_name("http://127.0.0.1:8000/") == "unknown"


def test_fetch_error_is_reported_not_raised(monkeypatch):
    def boom(url):
        raise FetchError("down")
    monkeypatch.setattr(pipeline, "fetch_html", boom)
    out = pipeline.run_check(1, "http://127.0.0.1:1/")
    assert out["ok"] is False and out["error"] == "down"


def test_successful_check_merges_watcher_result(monkeypatch, fake_db):
    monkeypatch.setattr(pipeline, "fetch_html", lambda url: "<p>x</p>")
    monkeypatch.setattr(pipeline, "record_snapshot",
                        lambda pid, html, conn=None: {"changed": False, "snapshot_id": 7})
    out = pipeline.run_check(1, "http://127.0.0.1:8000/a.html")
    assert out["ok"] and out["snapshot_id"] == 7 and out["page_id"] == 1
    assert out["flags"] == []


def test_bad_stage_and_long_url_are_rejected_before_the_database():
    with pytest.raises(ValueError):
        pipeline.get_or_create_page("http://127.0.0.1/a.html", stage="homepage")
    with pytest.raises(ValueError):
        pipeline.get_or_create_page("http://127.0.0.1/" + "a" * 600)


def test_format_outcome_variants():
    base = {"page_id": 1, "url": "u"}
    assert pipeline.format_outcome({**base, "ok": False, "error": "bad"}).startswith("[ERROR]")
    assert pipeline.format_outcome({**base, "ok": True, "changed": False, "snapshot_id": 2}).startswith("[NO CHANGE]")
    assert pipeline.format_outcome({**base, "ok": True, "changed": True, "is_baseline": True,
                                    "snapshot_id": 2, "flags": []}).startswith("[BASELINE SAVED]")
    text = pipeline.format_outcome({**base, "ok": True, "changed": True, "is_baseline": False,
                                    "snapshot_id": 3, "changed_snippet": ""})
    assert "only removals" in text


def test_format_outcome_lists_saved_flags_and_baseline_risks():
    flag = {"label": "false_urgency", "model_used": "rules_v2", "evidence": "Offer ends in 09:59"}
    changed = {"ok": True, "page_id": 1, "url": "u", "changed": True, "is_baseline": False,
               "snapshot_id": 4, "changed_snippet": "Offer ends in 09:59", "flags": [flag]}
    text = pipeline.format_outcome(changed)
    assert "Risk flags saved" in text and "false_urgency (rules_v2): Offer ends in 09:59" in text

    first = pipeline.format_outcome({**changed, "is_baseline": True})
    assert first.startswith("[BASELINE SAVED - RISKS FOUND]") and "Offer ends in 09:59" in first


def test_save_flags_returns_zero_for_empty_list():
    assert pipeline.save_flags(1, 2, []) == 0


class FakeCursor:
    rowcount = 1

    def __init__(self, seen):
        self.seen = seen

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params):
        self.seen.append((sql, params))


class FakeConn:
    def __init__(self):
        self.seen = []

    def cursor(self):
        return FakeCursor(self.seen)


def test_save_flags_uses_exact_schema_columns_and_does_not_hide_errors():
    conn = FakeConn()
    flags = [{"label": "drip_pricing", "confidence": None, "evidence": "Booking fee: £3.50",
              "reason": "Matched 1 line(s)", "model_used": "rules_v2"}]
    assert pipeline.save_flags(1, 10, flags, previous_snapshot_id=9, conn=conn) == 1
    sql, params = conn.seen[0]
    assert "INSERT IGNORE" not in sql and "ON DUPLICATE KEY UPDATE" in sql
    assert "changed_snippet" in sql and "explanation" in sql
    assert params[:4] == (1, 10, 9, "Booking fee: £3.50")
    assert params[5] == "drip_pricing" and params[7] == "rules_v2" and params[8] == "Matched 1 line(s)"


def test_same_evidence_with_different_labels_gets_different_hashes():
    a = {"label": "drip_pricing", "evidence": "same text"}
    b = {"label": "default_optin", "evidence": "same text"}
    assert pipeline.flag_hash(a) != pipeline.flag_hash(b)
    assert pipeline.flag_hash(a) == pipeline.flag_hash(dict(a))


def test_run_check_classifies_and_saves_flags_on_change(monkeypatch, fake_db):
    saved = {}
    monkeypatch.setattr(pipeline, "fetch_html", lambda url: "<p>Offer ends in 09:59</p>")
    monkeypatch.setattr(pipeline, "record_snapshot", lambda pid, html, conn=None: {
        "changed": True, "is_baseline": False, "snapshot_id": 4, "previous_snapshot_id": 3,
        "changed_snippet": "Offer ends in 09:59"})
    monkeypatch.setattr(pipeline, "save_flags", lambda pid, sid, flags, prev=None, conn=None: saved.update(
        {"pid": pid, "sid": sid, "flags": flags, "prev": prev, "conn": conn}) or len(flags))

    out = pipeline.run_check(1, "http://127.0.0.1:8000/a.html")
    assert out["ok"] is True and [f["label"] for f in out["flags"]] == ["false_urgency"]
    assert (saved["pid"], saved["sid"], saved["prev"]) == (1, 4, 3)
    assert saved["conn"] is not None  # saved inside the same transaction as the snapshot


def test_first_capture_is_classified_too(monkeypatch, fake_db):
    monkeypatch.setattr(pipeline, "fetch_html", lambda url: "<p>x</p>")
    monkeypatch.setattr(pipeline, "record_snapshot", lambda pid, html, conn=None: {
        "changed": True, "is_baseline": True, "snapshot_id": 1, "previous_snapshot_id": None,
        "changed_snippet": "Booking fee: £3.50"})
    monkeypatch.setattr(pipeline, "save_flags", lambda *a, **k: 1)
    out = pipeline.run_check(1, "http://127.0.0.1:8000/a.html")
    assert out["is_baseline"] and [f["label"] for f in out["flags"]] == ["drip_pricing"]


def test_failure_while_saving_flags_aborts_the_whole_transaction(monkeypatch, fake_db):
    monkeypatch.setattr(pipeline, "fetch_html", lambda url: "<p>x</p>")
    monkeypatch.setattr(pipeline, "record_snapshot", lambda pid, html, conn=None: {
        "changed": True, "is_baseline": False, "snapshot_id": 4, "previous_snapshot_id": 3,
        "changed_snippet": "Offer ends in 09:59"})

    def boom(*a, **k):
        raise pymysql.OperationalError(2013, "connection lost")
    monkeypatch.setattr(pipeline, "save_flags", boom)

    out = pipeline.run_check(1, "http://127.0.0.1:8000/a.html")
    assert out["ok"] is False and "Database problem" in out["error"]
    assert isinstance(fake_db["error"], pymysql.OperationalError)  # the shared transaction saw the error


def test_main_returns_1_on_failure_and_0_on_success(monkeypatch, capsys, fake_db):
    monkeypatch.setattr(pipeline, "get_or_create_page", lambda *a, **k: 5)
    monkeypatch.setattr(pipeline, "fetch_html", lambda url: "<p>x</p>")
    monkeypatch.setattr(pipeline, "record_snapshot",
                        lambda pid, html, conn=None: {"changed": False, "snapshot_id": 1})
    assert pipeline.main(["http://127.0.0.1:8000/a.html"]) == 0

    def boom(url):
        raise FetchError("down")
    monkeypatch.setattr(pipeline, "fetch_html", boom)
    assert pipeline.main(["http://127.0.0.1:8000/a.html"]) == 1
    assert "[ERROR]" in capsys.readouterr().out


def test_app_snippet_tab_keeps_user_text_and_loads_capture_only_on_request(monkeypatch, caplog):
    import logging
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    # Fake DB response so AppTest runs without touching MySQL
    calls = {"count": 0}
    fake_rows = []

    class HistoryCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            pass

        def fetchall(self):
            return list(fake_rows)

    class HistoryConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return HistoryCursor()

    def fake_check_url(url):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "ok": True,
                "changed": True,
                "is_baseline": True,
                "snapshot_id": 1,
                "changed_snippet": "Clean checkout\nPay £40.00",
                "flags": [],
            }
        flag = {
            "label": "drip_pricing",
            "model_used": "rules_v2",
            "evidence": "Booking fee: £3.50",
        }
        fake_rows.append(
            {
                "id": 1,
                "created_at": "2026-12-27 00:00:00",
                "page_id": 1,
                "snapshot_id": 2,
                "label": flag["label"],
                "model_used": flag["model_used"],
                "evidence": flag["evidence"],
            }
        )
        return {
            "ok": True,
            "changed": True,
            "is_baseline": False,
            "snapshot_id": 2,
            "changed_snippet": "Booking fee: £3.50\nPay £43.50",
            "flags": [flag],
        }

    import src.db as db_mod

    monkeypatch.setattr(pipeline, "check_url", fake_check_url)
    monkeypatch.setattr(db_mod, "get_connection", lambda: HistoryConn())

    caplog.set_level(logging.WARNING)
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=20).run()

    # Button starts disabled until a page is checked
    assert [b for b in at.button if b.label == "Use the text from the last page check"][0].disabled

    # First check: default snippet text stays untouched
    next(b for b in at.button if b.label == "Check page").click().run()
    assert at.text_area[0].value.startswith("Booking fee: £3.50")

    # User types custom text; second check must NOT overwrite it
    at.text_area[0].set_value("MY OWN TEXT: Booking fee: £9.99").run()
    next(b for b in at.button if b.label == "Check page").click().run()
    assert at.text_area[0].value == "MY OWN TEXT: Booking fee: £9.99"

    # Clicking the button copies the latest captured text on request
    next(b for b in at.button if b.label == "Use the text from the last page check").click().run()
    assert "Pay £43.50" in at.text_area[0].value

    # Analyzing it flags drip pricing
    next(b for b in at.button if b.label == "Analyze text").click().run()
    assert any("Drip pricing" in w.value for w in at.warning)

    # Saved flags tab shows the new row without clicking Refresh
    assert at.dataframe and len(at.dataframe[0].value) >= 1
    assert not at.exception
    assert not [r for r in caplog.records if "default value but also" in r.getMessage()]