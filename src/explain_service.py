"""Wire src.guidance retrieval into src.explainer and report one clear state for the dashboard."""

from pathlib import Path

from src import explainer, guidance
from src.guidance import DEFAULT_GUIDANCE_DIR, MIN_SCORE, for_explainer, get_index

# status values: "ok", "unclear", "no_guidance", "ollama_error", "guidance_error", "none"
UNCLEAR_NO_MATCH = "Unclear: no guidance passage was similar enough to this text to cite."
UNCLEAR_UNSUPPORTED = "Unclear: the model could not support an explanation with a valid citation."
NO_GUIDANCE = ("No guidance documents are loaded, so no cited explanation can be given. "
               "Add the CMA PDFs to data/cma_guidance/ (see SOURCES.md).")


def _result(status, explanation="", cited_sources=None, passages=None, warnings=None) -> dict:
    return {"status": status, "explanation": explanation, "cited_sources": cited_sources or [],
            "passages": passages or [], "warnings": warnings or []}


def explain_with_guidance(
    snippet: str,
    label: str,
    guidance_dir: Path = DEFAULT_GUIDANCE_DIR,
    top_k: int = 3,
    min_score: float = MIN_SCORE,
    model: str | None = None,
) -> dict:
    """
    Retrieve guidance passages for a flag and ask the local model to explain it with citations.
    Always returns the same keys: status, explanation, cited_sources, passages, warnings.
    Only connection and model problems become "ollama_error"; a genuine bug is raised, not hidden.
    """
    if label == "none":
        return _result("none", "No risk flag, so there is nothing to explain.")

    try:
        index = get_index(guidance_dir)
    except guidance.GuidanceError as exc:
        return _result("guidance_error", str(exc))

    warnings = list(index.warnings)
    if not index.passages:
        return _result("no_guidance", NO_GUIDANCE, warnings=warnings)

    found = index.search(label, snippet, top_k=top_k, min_score=min_score)
    if not found:
        return _result("unclear", UNCLEAR_NO_MATCH, warnings=warnings)

    try:
        answer = explainer.explain_flag(snippet, label, for_explainer(found), model=model)
    except explainer.OllamaError as exc:
        return _result("ollama_error", str(exc), passages=found, warnings=warnings)

    if answer.get("status") == "ok":
        return _result("ok", answer["explanation"], answer.get("cited_sources"), found, warnings)
    return _result("unclear", UNCLEAR_UNSUPPORTED, passages=found, warnings=warnings)