import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import config, llm_classifier
from src.llm_classifier import LLMError

CALLS = []
BEHAVE = {"mode": "rules"}


def _rule_label(text):
    t = text.lower()
    if "fee" in t:
        return "drip_pricing"
    if "hurry" in t:
        return "false_urgency"
    return "none"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append(body)
        if BEHAVE["mode"] == "missing_model":
            self.send_response(404); self.end_headers(); self.wfile.write(b'{"error":"model not found"}'); return
        text = body["prompt"].split("<snippet>", 1)[1].rsplit("</snippet>", 1)[0]
        if BEHAVE["mode"] == "chatty":
            reply = "Sure! I think it is drip_pricing."
        elif BEHAVE["mode"] == "list":
            reply = '["drip_pricing"]'
        elif BEHAVE["mode"] == "bad_label":
            reply = '{"label": "misleading_review"}'
        else:
            reply = json.dumps({"label": _rule_label(text)})
        out = json.dumps({"response": reply}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "test-model")
    CALLS.clear()
    BEHAVE["mode"] = "rules"
    yield
    server.shutdown()


ROWS = (
    "id,stage,text,label,split,notes\n"
    "1,checkout,Booking fee: £3.50,drip_pricing,dev,\n"
    "2,listing,Tickets from £20,none,dev,\n"
    "3,checkout,Hurry! Only 2 left,false_urgency,dev,\n"
    "4,listing,Doors open at 19:00,none,dev,\n"
    "5,checkout,Admin fee: £2.00,drip_pricing,test,\n"
)


@pytest.fixture()
def csv_file(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(ROWS, encoding="utf-8")
    return path


def test_parse_label_response_valid_and_unknown():
    assert llm_classifier.parse_label_response('{"label": "drip_pricing"}') == "drip_pricing"
    assert llm_classifier.parse_label_response('{"label": " DEFAULT_OPTIN "}') == "default_optin"
    assert llm_classifier.parse_label_response('{"label": "misleading_review"}') == "none"
    assert llm_classifier.parse_label_response("{}") == "none"


@pytest.mark.parametrize("raw", ["Sure! drip_pricing", '["drip_pricing"]', '"drip_pricing"', "", None, "{", '{"label": 5}'])
def test_unusable_replies_are_flagged_not_crashing(raw):
    assert llm_classifier.parse_label_checked(raw) == ("none", False)


def test_prompt_is_sent_with_stage_fenced_snippet_and_zero_temperature(fake_ollama):
    assert llm_classifier.classify_with_ollama("Booking fee: £3.50", stage="basket") == "drip_pricing"
    sent = CALLS[0]
    assert sent["model"] == "test-model" and sent["format"] == "json" and sent["stream"] is False
    assert sent["options"]["temperature"] == 0
    assert "Stage: basket" in sent["prompt"] and "<snippet>Booking fee: £3.50</snippet>" in sent["prompt"]


def test_settings_come_from_config_not_from_the_environment(fake_ollama):
    llm_classifier.classify_with_ollama("x")
    assert CALLS[0]["model"] == "test-model"


def test_server_down_and_missing_model_give_helpful_errors(monkeypatch, fake_ollama):
    BEHAVE["mode"] = "missing_model"
    with pytest.raises(LLMError, match="ollama pull"):
        llm_classifier.classify_with_ollama("x")
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:1")
    with pytest.raises(LLMError, match="Is it running"):
        llm_classifier.classify_with_ollama("x")


def test_one_model_call_per_row_not_three(fake_ollama, csv_file, capsys):
    assert llm_classifier.main([str(csv_file)]) == 0
    assert len(CALLS) == 4                       # four dev rows, four calls
    out = capsys.readouterr().out
    assert "Macro F1" in out and "unusable replies (counted as 'none'): 0/4" in out
    assert f"prompt {llm_classifier.PROMPT_ID}" in out


def test_each_row_is_sent_with_its_own_stage(fake_ollama, csv_file):
    llm_classifier.main([str(csv_file)])
    stages = {c["prompt"].split("<snippet>")[1].split("</snippet>")[0]: c["prompt"].splitlines()[0] for c in CALLS}
    assert stages["Tickets from £20"] == "Stage: listing"
    assert stages["Booking fee: £3.50"] == "Stage: checkout"


def test_unusable_replies_are_counted_and_reported(fake_ollama, csv_file, capsys):
    BEHAVE["mode"] = "chatty"
    assert llm_classifier.main([str(csv_file)]) == 0
    assert "unusable replies (counted as 'none'): 4/4" in capsys.readouterr().out


def test_wrong_label_names_count_as_unusable(fake_ollama, csv_file, capsys):
    BEHAVE["mode"] = "bad_label"
    llm_classifier.main([str(csv_file)])
    assert "4/4" in capsys.readouterr().out


def test_test_split_is_locked_without_final(fake_ollama, csv_file, capsys):
    assert llm_classifier.main([str(csv_file), "--split", "test"]) == 1
    assert "locked" in capsys.readouterr().out and CALLS == []
    assert llm_classifier.main([str(csv_file), "--split", "test", "--final"]) == 0
    assert len(CALLS) == 1


def test_cache_makes_reruns_free_and_is_tied_to_the_model(fake_ollama, csv_file, tmp_path, capsys):
    cache = tmp_path / "cache.jsonl"
    llm_classifier.main([str(csv_file), "--cache", str(cache)])
    assert len(CALLS) == 4
    llm_classifier.main([str(csv_file), "--cache", str(cache)])
    assert len(CALLS) == 4                        # nothing new was asked
    llm_classifier.main([str(csv_file), "--cache", str(cache), "--model", "other-model"])
    assert len(CALLS) == 8                        # a different model is a different experiment


def test_same_text_with_two_stages_is_rejected(fake_ollama, tmp_path, capsys):
    path = tmp_path / "dup.csv"
    path.write_text("id,stage,text,label,split,notes\n1,basket,Reserved for 15 minutes,none,dev,\n"
                    "2,checkout,Reserved for 15 minutes,none,dev,\n", encoding="utf-8")
    assert llm_classifier.main([str(path)]) == 1
    assert "two stages" in capsys.readouterr().out


def test_connection_failure_stops_cleanly(monkeypatch, csv_file, capsys):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:1")
    assert llm_classifier.main([str(csv_file)]) == 1
    assert "Is it running" in capsys.readouterr().out