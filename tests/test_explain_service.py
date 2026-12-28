import pytest

from src import explainer, guidance
from src.explain_service import NO_GUIDANCE, UNCLEAR_NO_MATCH, UNCLEAR_UNSUPPORTED, explain_with_guidance

DRIP = (
    "Drip pricing happens when a business shows a headline price and then adds mandatory charges later in the "
    "buying process. The price first shown to the customer should include every charge that cannot be avoided, "
    "such as booking fees, service charges and card surcharges."
)
KEYS = {"status", "explanation", "cited_sources", "passages", "warnings"}


@pytest.fixture()
def corpus(tmp_path):
    (tmp_path / "SOURCES.md").write_text(
        "| ID | Title | Link |\n|---|---|---|\n| CMA209 | Price transparency | https://example.org/cma209 |\n",
        encoding="utf-8",
    )
    (tmp_path / "CMA209.txt").write_text(DRIP, encoding="utf-8")
    return tmp_path


def ask(corpus, **kwargs):
    return explain_with_guidance("Mandatory booking fee: £3.50", "drip_pricing", guidance_dir=corpus, **kwargs)


def test_cited_explanation_returns_ok_sources_and_passages(corpus, monkeypatch):
    monkeypatch.setattr(explainer, "call_ollama", lambda prompt, model=None: "Mandatory fees belong in the first price [1].")
    res = ask(corpus)
    assert set(res) == KEYS and res["status"] == "ok"
    assert res["cited_sources"] == ["CMA209#1"]
    assert res["passages"][0]["title"] == "Price transparency" and res["passages"][0]["url"].startswith("https://")


def test_label_none_needs_no_search_and_no_model(corpus, monkeypatch):
    monkeypatch.setattr(explainer, "call_ollama", lambda *a, **k: pytest.fail("the model must not be called"))
    res = explain_with_guidance("Tickets from £20", "none", guidance_dir=corpus)
    assert res["status"] == "none" and set(res) == KEYS


def test_empty_guidance_folder_is_its_own_state_not_a_vague_unclear(tmp_path):
    res = explain_with_guidance("Mandatory booking fee: £3.50", "drip_pricing", guidance_dir=tmp_path)
    assert res["status"] == "no_guidance" and res["explanation"] == NO_GUIDANCE
    assert any("No guidance passages" in w for w in res["warnings"])


def test_no_close_passage_is_unclear_without_calling_the_model(corpus, monkeypatch):
    monkeypatch.setattr(explainer, "call_ollama", lambda *a, **k: pytest.fail("the model must not be called"))
    res = explain_with_guidance("tulip bulbs", "none_of_the_labels", guidance_dir=corpus, min_score=0.2)
    assert res["status"] == "unclear" and res["explanation"] == UNCLEAR_NO_MATCH and res["passages"] == []


@pytest.mark.parametrize("reply", ["UNCLEAR", "The fee must be shown upfront.", "This breaks section 12 [7]."])
def test_model_that_cannot_support_its_answer_gives_unclear_but_keeps_passages(corpus, monkeypatch, reply):
    monkeypatch.setattr(explainer, "call_ollama", lambda prompt, model=None: reply)
    res = ask(corpus)
    assert res["status"] == "unclear" and res["explanation"] == UNCLEAR_UNSUPPORTED
    assert res["passages"] and res["cited_sources"] == []


def test_ollama_down_is_its_own_state_and_still_shows_the_passages(corpus, monkeypatch):
    def down(prompt, model=None):
        raise explainer.OllamaError("Could not reach Ollama at http://127.0.0.1:11434. Is it running?")
    monkeypatch.setattr(explainer, "call_ollama", down)
    res = ask(corpus)
    assert res["status"] == "ollama_error" and "Is it running" in res["explanation"] and res["passages"]


def test_a_real_bug_is_not_disguised_as_an_ollama_problem(corpus, monkeypatch):
    monkeypatch.setattr(explainer, "explain_flag", lambda *a, **k: {}["missing"])
    with pytest.raises(KeyError):
        ask(corpus)


def test_setup_problem_in_guidance_is_reported(monkeypatch, corpus):
    def broken(_):
        raise guidance.GuidanceError("Reading PDFs needs pypdf")
    monkeypatch.setattr("src.explain_service.get_index", broken)
    res = ask(corpus)
    assert res["status"] == "guidance_error" and "pypdf" in res["explanation"]


def test_model_argument_is_passed_through(corpus, monkeypatch):
    seen = {}
    monkeypatch.setattr(explainer, "call_ollama", lambda prompt, model=None: seen.setdefault("model", model) and "x [1]")
    ask(corpus, model="my-model")
    assert seen["model"] == "my-model"