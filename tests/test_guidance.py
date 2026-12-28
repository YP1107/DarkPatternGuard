import pytest

from src import explainer, guidance
from src.guidance import GuidanceIndex, for_explainer, get_index, load_sources, split_passages

DRIP = ("Drip pricing happens when a business shows a headline price and then adds mandatory charges later in the "
        "buying process. The price first shown to the customer should include every charge that cannot be avoided, "
        "such as booking fees, service charges and card surcharges.")
OPTIN = ("Optional extras must not be added to a basket automatically. A box that is already ticked for insurance, "
         "a subscription or a donation means the customer has not given a clear choice.")
URGENT = ("Countdown timers and low stock messages create a sense of urgency. When the claim is not true, for example "
          "a timer that restarts when the page is reloaded, the pressure is false and can push people into rushed decisions.")
BOILER = ("This guidance explains how the authority applies the consumer law and what traders can expect. "
          "It is not a substitute for legal advice and traders should read the law itself. ")
TOC = "Contents\nDrip pricing ........................ 2\nPartitioned pricing ................. 3"

SOURCES = ("| ID | Title | Link |\n|---|---|---|\n"
           "| CMA209 | Price transparency | https://example.org/cma209 |\n"
           "| CMA155 | Online choice architecture | https://example.org/cma155 |\n")


def make_pdf(path, pages, header="www.gov.uk/cma"):
    fpdf = pytest.importorskip("fpdf")
    doc = fpdf.FPDF()
    doc.set_auto_page_break(False)
    for number, body in enumerate(pages, start=1):
        doc.add_page()
        doc.set_font("Helvetica", size=10)
        doc.set_xy(10, 8); doc.cell(0, 5, header)
        doc.set_xy(10, 20); doc.multi_cell(180, 5, body)
        doc.set_xy(10, 280); doc.cell(0, 5, str(number))
    doc.output(str(path))


@pytest.fixture()
def text_dir(tmp_path):
    (tmp_path / "SOURCES.md").write_text(SOURCES, encoding="utf-8")
    (tmp_path / "Price_transparency_-_CMA209_.txt").write_text(
        f"{TOC}\n\n{DRIP}\n\n{OPTIN}\n\n{BOILER * 3}\n", encoding="utf-8")
    (tmp_path / "CMA155.txt").write_text(f"{URGENT}\n", encoding="utf-8")
    return tmp_path


def test_sources_table_is_parsed(tmp_path):
    (tmp_path / "SOURCES.md").write_text(SOURCES, encoding="utf-8")
    found = load_sources(tmp_path)
    assert found["CMA209"] == {"title": "Price transparency", "url": "https://example.org/cma209"}
    assert "ID" not in found


def test_file_names_map_to_source_ids_titles_and_links(text_dir):
    index = GuidanceIndex.from_dir(text_dir)
    assert {p["source"] for p in index.passages} == {"CMA209", "CMA155"}
    p = next(p for p in index.passages if p["source"] == "CMA209")
    assert p["title"] == "Price transparency" and p["url"] == "https://example.org/cma209"


def test_contents_lines_and_dot_leaders_are_not_passages(text_dir):
    index = GuidanceIndex.from_dir(text_dir)
    assert not [p for p in index.passages if "...." in p["text"] or p["text"].startswith("Contents")]


def test_repeated_boilerplate_is_kept_once(text_dir):
    index = GuidanceIndex.from_dir(text_dir)
    assert sum("not a substitute for legal advice" in p["text"] for p in index.passages) == 1


def test_passages_respect_length_limits_and_sentence_boundaries():
    long_paragraph = " ".join(f"Sentence number {i} is about price transparency and fees." for i in range(40))
    passages = split_passages([(None, long_paragraph)], "X", min_chars=80, max_chars=300)
    assert len(passages) > 3
    assert all(80 <= len(p["text"]) <= 300 for p in passages)
    assert all(p["text"].endswith(".") for p in passages)


def test_hyphenated_line_breaks_are_rejoined():
    text = "A trader must include every manda-\ntory charge in the first price shown to the customer, always and everywhere."
    assert "mandatory charge" in split_passages([(None, text)], "X")[0]["text"]


def test_each_label_finds_its_own_passage_first(text_dir):
    index = GuidanceIndex.from_dir(text_dir)
    assert "Drip pricing" in index.search("drip_pricing", "Mandatory booking fee: £3.50")[0]["text"]
    assert "Optional extras" in index.search("default_optin", "[x] Add travel insurance for £4.99")[0]["text"]
    assert "Countdown timers" in index.search("false_urgency", "Offer ends in 09:59")[0]["text"]


def test_nothing_similar_enough_returns_no_citation(tmp_path):
    (tmp_path / "CMA155.txt").write_text(URGENT, encoding="utf-8")        # only an urgency document
    index = GuidanceIndex.from_dir(tmp_path)
    assert index.search("drip_pricing", "Mandatory booking fee: £3.50") == []
    assert index.search("none", "tulip bulbs") == []


def test_top_k_and_scores(text_dir):
    results = GuidanceIndex.from_dir(text_dir).search("drip_pricing", "Booking fee", top_k=1, min_score=0.0)
    assert len(results) == 1 and 0 < results[0]["score"] <= 1


def test_pdf_pages_headers_and_page_numbers(tmp_path):
    make_pdf(tmp_path / "Price_transparency_-_CMA209_.pdf", [TOC, DRIP, OPTIN])
    (tmp_path / "SOURCES.md").write_text(SOURCES, encoding="utf-8")
    index = GuidanceIndex.from_dir(tmp_path)
    drip = index.search("drip_pricing", "Mandatory booking fee: £3.50")[0]
    assert drip["source"] == "CMA209" and drip["page"] == 2 and drip["cite"] == "CMA209, p.2"
    assert not [p for p in index.passages if "gov.uk" in p["text"] or "...." in p["text"]]


def test_scanned_and_corrupt_files_are_reported_not_fatal(tmp_path):
    make_pdf(tmp_path / "scan.pdf", [""])
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "CMA155.txt").write_text(URGENT, encoding="utf-8")
    index = GuidanceIndex.from_dir(tmp_path)
    assert len(index.passages) == 1
    assert any("scan.pdf" in w and "no text" in w for w in index.warnings)
    assert any("broken.pdf" in w for w in index.warnings)


def test_missing_or_empty_folder_gives_an_empty_index_with_a_warning(tmp_path):
    assert GuidanceIndex.from_dir(tmp_path / "nope").search("drip_pricing", "fee") == []
    empty = GuidanceIndex.from_dir(tmp_path)
    assert empty.passages == [] and any("No guidance passages" in w for w in empty.warnings)


def test_index_is_cached_and_rebuilt_when_a_file_changes(text_dir):
    first = get_index(text_dir)
    assert get_index(text_dir) is first
    (text_dir / "CMA155.txt").write_text(URGENT + " Extra sentence about countdown timers and urgency claims.", encoding="utf-8")
    assert get_index(text_dir) is not first


def test_retrieval_feeds_the_explainer_and_citations_name_the_page(tmp_path, monkeypatch):
    make_pdf(tmp_path / "CMA209.pdf", [TOC, DRIP])
    index = GuidanceIndex.from_dir(tmp_path)
    passages = for_explainer(index.search("drip_pricing", "Mandatory booking fee: £3.50"))
    monkeypatch.setattr(explainer, "call_ollama", lambda prompt, model=None: "The fee should be in the first price shown [1].")
    result = explainer.explain_flag("Mandatory booking fee: £3.50", "drip_pricing", passages)
    assert result["status"] == "ok" and result["cited_sources"] == ["CMA209, p.2"]


def test_no_guidance_means_the_explainer_says_unclear(monkeypatch):
    called = []
    monkeypatch.setattr(explainer, "call_ollama", lambda *a, **k: called.append(1) or "x [1]")
    assert explainer.explain_flag("x", "drip_pricing", for_explainer([]))["status"] == "unclear"
    assert called == []


def test_command_line_prints_scores_and_warnings(text_dir, capsys):
    assert guidance.main(["Booking fee: £3.50", "--label", "drip_pricing", "--dir", str(text_dir)]) == 0
    out = capsys.readouterr().out
    assert "passages from 2 document(s)" in out and "score" in out and "CMA209" in out