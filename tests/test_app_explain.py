"""Dashboard tests for the Explain button. The explanation service is faked, so no Ollama, database or guidance files are needed."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PASSAGE = {"cite": "CMA209, p.2", "title": "Price transparency", "url": "https://example.org/cma209",
            "score": 0.44, "text": "Drip pricing happens when a business shows a headline price."}


def reply(status, explanation, cited=None, passages=None, warnings=None):
    return {"status": status, "explanation": explanation, "cited_sources": cited or [],
            "passages": passages or [], "warnings": warnings or []}


OK = reply("ok", "Mandatory fees belong in the first price [1].", ["CMA209, p.2"], [PASSAGE])


@pytest.fixture()
def fake_service(monkeypatch):
    calls, answer = [], {"value": OK}

    def fake(snippet, label, **kwargs):
        calls.append((snippet, label))
        return answer["value"]

    monkeypatch.setattr("src.explain_service.explain_with_guidance", fake)
    return calls, answer


def analyse(text="Booking fee: £3.50"):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].set_value(text).run()
    next(b for b in at.button if b.label == "Analyze text").click().run()
    return at


def explain(at):
    next(b for b in at.button if b.label == "Explain this flag").click().run()


def test_nothing_is_explained_until_the_user_asks(fake_service):
    calls, _ = fake_service
    at = analyse()
    assert not at.exception and calls == []
    assert any(b.label == "Explain this flag" for b in at.button)


def test_cited_explanation_appears_and_survives_other_clicks(fake_service):
    calls, _ = fake_service
    at = analyse()
    explain(at)
    assert calls == [("Booking fee: £3.50", "drip_pricing")]
    assert any("Mandatory fees belong" in i.value for i in at.info)
    assert any("CMA209, p.2" in c.value and "Not legal advice" in c.value for c in at.caption)
    assert any(e.label == "Retrieved CMA guidance passages" for e in at.expander)

    at.selectbox[0].select("rules_v1").run()          # an unrelated interaction triggers a rerun
    assert any("Mandatory fees belong" in i.value for i in at.info)   # the explanation is still there
    assert len(calls) == 1                                           # and the model was not asked again


@pytest.mark.parametrize("status, text, where", [
    ("unclear", "Unclear: nothing close enough.", "info"),
    ("no_guidance", "No guidance documents are loaded.", "warning"),
    ("ollama_error", "Could not reach Ollama at http://127.0.0.1:11434.", "warning"),
    ("guidance_error", "Reading PDFs needs pypdf", "error"),
])
def test_each_state_uses_its_own_widget(fake_service, status, text, where):
    _, answer = fake_service
    answer["value"] = reply(status, text, passages=[PASSAGE] if status == "ollama_error" else None)
    at = analyse()
    explain(at)
    shown = [w.value for w in getattr(at, where)]
    assert any(text in value for value in shown)
    assert not at.exception


def test_ollama_state_tells_the_user_how_to_fix_it(fake_service):
    _, answer = fake_service
    answer["value"] = reply("ollama_error", "Could not reach Ollama.")
    at = analyse()
    explain(at)
    assert any("ollama serve" in w.value for w in at.warning)


def test_guidance_warnings_are_shown(fake_service):
    _, answer = fake_service
    answer["value"] = reply("ok", "Fine [1].", ["CMA209, p.2"], [PASSAGE], warnings=["scan.pdf produced no text"])
    at = analyse()
    explain(at)
    assert any("scan.pdf produced no text" in c.value for c in at.caption)


def test_flags_from_a_page_check_can_be_explained_too(fake_service, monkeypatch):
    calls, _ = fake_service
    flag = {"label": "drip_pricing", "confidence": None, "evidence": "Booking fee: £3.50",
            "reason": "r", "model_used": "rules_v2"}
    outcome = {"ok": True, "page_id": 1, "url": "u", "changed": True, "is_baseline": False, "snapshot_id": 3,
            "changed_snippet": "Booking fee: £3.50", "flags": [flag]}
    monkeypatch.setattr("src.pipeline.check_url", lambda url: outcome)
    at = AppTest.from_file(APP, default_timeout=30).run()
    next(b for b in at.button if b.label == "Check page").click().run()
    explain(at)
    assert calls == [("Booking fee: £3.50", "drip_pricing")]
    assert any("Mandatory fees belong" in i.value for i in at.info)


def test_no_risks_found_means_no_explain_button(fake_service):
    at = analyse("Tickets from £20")
    assert not any(
        b.label == "Explain this flag" and not b.key.startswith("explain_history_")
        for b in at.button
    )
    assert any("No risks matched" in s.value for s in at.success)