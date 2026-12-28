"""Load local CMA guidance documents and retrieve relevant, citable passages for a flag."""

import argparse
import re
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DEFAULT_GUIDANCE_DIR = Path(__file__).resolve().parent.parent / "data" / "cma_guidance"

# Passages scoring below this (cosine similarity, 0 to 1) are not returned, so a flag with no
# good support gets no citation and the explainer says "unclear". The value is a starting point:
# calibrate it on the real documents (see `python -m src.guidance --help`).
MIN_SCORE = 0.10

# Words that bridge a short snippet ("Offer ends in 09:59") to the guidance's own vocabulary.
LABEL_HINTS: dict[str, str] = {
    "drip_pricing": "drip pricing mandatory unavoidable charges fees total price upfront headline price "
                    "booking fee surcharge partitioned pricing",
    "default_optin": "pre-ticked pre-selected default opt-in optional extras additional charge consent "
                    "insurance subscription donation",
    "false_urgency": "urgency scarcity countdown timer low stock limited time pressure false claim "
                    "rushed decisions",
}

_DOT_LEADER = re.compile(r"(\.\s?){4,}|…{2,}")
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,3}(\s+of\s+\d{1,3})?$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9£\"“(\[])")
_SOURCE_NUMBER = re.compile(r"CMA\s?-?\d+", re.IGNORECASE)


class GuidanceError(RuntimeError):
    """Raised for setup problems such as a missing PDF library."""


# ---------- reading ----------

def load_sources(guidance_dir: Path) -> dict[str, dict]:
    """Read the table in SOURCES.md: {ID: {"title": ..., "url": ...}}."""
    path = guidance_dir / "SOURCES.md"
    if not path.exists():
        return {}
    sources = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", cells[0]) or cells[0].lower() == "id":
            continue
        url = next((c for c in cells if c.startswith("http")), "")
        sources[cells[0].upper()] = {"title": cells[1], "url": url}
    return sources


def _source_id(path: Path, known: dict[str, dict]) -> str:
    stem = path.stem.upper()
    for known_id in known:
        if known_id in stem:
            return known_id
    match = _SOURCE_NUMBER.search(stem)
    if match:
        return re.sub(r"[\s-]", "", match.group(0))
    return re.sub(r"[^A-Z0-9]+", "_", stem).strip("_") or "DOC"


def _read_pages(path: Path) -> list[tuple[int | None, str]]:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="replace"))]
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise GuidanceError("Reading PDFs needs pypdf: pip install pypdf (or save a .txt copy of the document).") from exc
    reader = PdfReader(str(path))
    return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)]


# ---------- cleaning and splitting ----------

def _repeated_lines(pages: list[tuple[int | None, str]]) -> set[str]:
    """Lines that appear on at least half of the pages (running headers and footers)."""
    if len(pages) < 2:
        return set()
    counts: dict[str, int] = {}
    for _, text in pages:
        for line in {ln.strip() for ln in text.splitlines() if ln.strip()}:
            counts[line] = counts.get(line, 0) + 1
    return {line for line, n in counts.items() if n >= max(2, len(pages) / 2)}


def _clean_page(text: str, repeated: set[str]) -> str:
    kept = []
    for raw in text.splitlines():
        line = raw.strip()
        if line in repeated or _PAGE_NUMBER.match(line) or _DOT_LEADER.search(line):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    return re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)  # re-join words hyphenated across lines


def _chunk(paragraph: str, min_chars: int, max_chars: int) -> list[str]:
    """Pack whole sentences into chunks of at most max_chars."""
    chunks, current = [], ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > max_chars:  # a very long sentence: cut on a space
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece)
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) >= min_chars]


def _is_table_like(text: str) -> bool:
    return sum(ch.isdigit() or ch == "." for ch in text) / max(len(text), 1) > 0.3


def split_passages(pages, source_id, min_chars=80, max_chars=900) -> list[dict]:
    """Turn cleaned pages into short passages that each remember their page number."""
    repeated = _repeated_lines(pages)
    passages = []
    for page, text in pages:
        for paragraph in re.split(r"\n\s*\n", _clean_page(text, repeated)):
            flat = re.sub(r"\s+", " ", paragraph).strip()
            if len(flat) < min_chars:
                continue
            for chunk in _chunk(flat, min_chars, max_chars):
                if not _is_table_like(chunk):
                    passages.append({"source": source_id, "page": page, "text": chunk})
    return passages


# ---------- index ----------

class GuidanceIndex:
    """All passages plus a TF-IDF index over them. Build once, search many times."""

    def __init__(self, passages: list[dict], warnings: list[str] | None = None):
        self.warnings = list(warnings or [])
        seen, unique = set(), []
        for p in passages:                         # repeated boilerplate is kept only once
            key = re.sub(r"\W+", " ", p["text"].lower()).strip()
            if key not in seen:
                seen.add(key)
                unique.append(p)
        self.passages = unique
        counters: dict[str, int] = {}
        for p in self.passages:
            counters[p["source"]] = counters.get(p["source"], 0) + 1
            p["passage_id"] = f"{p['source']}#{counters[p['source']]}"
            p["cite"] = f"{p['source']}, p.{p['page']}" if p.get("page") else p["passage_id"]
        self._vectoriser = None
        self._matrix = None
        if self.passages:
            self._vectoriser = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                            token_pattern=r"(?u)\b[\w£]{2,}\b")
            self._matrix = self._vectoriser.fit_transform([p["text"] for p in self.passages])

    @classmethod
    def from_dir(cls, guidance_dir: Path = DEFAULT_GUIDANCE_DIR) -> "GuidanceIndex":
        guidance_dir = Path(guidance_dir)
        if not guidance_dir.exists():
            return cls([], [f"Guidance folder not found: {guidance_dir}"])
        sources = load_sources(guidance_dir)
        passages, warnings = [], []
        for path in sorted(guidance_dir.iterdir()):
            if (not path.is_file() or path.name.startswith(".") or path.name.lower() == "sources.md"
                    or path.suffix.lower() not in (".txt", ".md", ".pdf")):
                continue
            source_id = _source_id(path, sources)
            try:
                found = split_passages(_read_pages(path), source_id)
            except GuidanceError:
                raise
            except Exception as exc:  # corrupt or encrypted file: report it and carry on
                warnings.append(f"Could not read {path.name}: {exc}")
                continue
            if not found:
                warnings.append(f"{path.name} produced no text (is it a scanned image PDF?).")
            for p in found:
                p["title"] = sources.get(source_id, {}).get("title", "")
                p["url"] = sources.get(source_id, {}).get("url", "")
            passages.extend(found)
        if not passages:
            warnings.append("No guidance passages were loaded.")
        return cls(passages, warnings)

    def search(self, label: str, snippet: str, top_k: int = 3, min_score: float = MIN_SCORE) -> list[dict]:
        """Best passages for a flag, or [] when nothing is similar enough."""
        if self._matrix is None or top_k <= 0:
            return []
        query = f"{snippet} {LABEL_HINTS.get(label, '')}".strip()
        scores = linear_kernel(self._vectoriser.transform([query]), self._matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [{**self.passages[i], "score": round(float(scores[i]), 3)}
                for i in ranked[:top_k] if scores[i] >= min_score]


def _signature(guidance_dir: Path) -> tuple:
    if not guidance_dir.exists():
        return ()
    return tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(guidance_dir.iterdir()) if p.is_file())


@lru_cache(maxsize=4)
def _cached_index(directory: str, signature: tuple) -> GuidanceIndex:
    return GuidanceIndex.from_dir(Path(directory))


def get_index(guidance_dir: Path = DEFAULT_GUIDANCE_DIR) -> GuidanceIndex:
    """One shared index per folder; it is rebuilt automatically when a file changes."""
    guidance_dir = Path(guidance_dir)
    return _cached_index(str(guidance_dir.resolve()), _signature(guidance_dir))


def retrieve_passages(label: str, snippet: str, index: GuidanceIndex, top_k: int = 3,
                    min_score: float = MIN_SCORE) -> list[dict]:
    return index.search(label, snippet, top_k, min_score)


def for_explainer(passages: list[dict]) -> list[dict]:
    """The shape src.explainer.explain_flag expects: a readable source tag and the text."""
    return [{"source": p["cite"], "text": p["text"]} for p in passages]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Show which guidance passages a flag would cite. Use it to calibrate --min-score on real documents.")
    parser.add_argument("snippet")
    parser.add_argument("--label", choices=sorted(LABEL_HINTS), required=True)
    parser.add_argument("--dir", type=Path, default=DEFAULT_GUIDANCE_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.0, help="0 shows everything, so you can see the scores")
    args = parser.parse_args(argv)

    try:
        index = get_index(args.dir)
    except GuidanceError as exc:
        print(f"Error: {exc}")
        return 1
    print(f"{len(index.passages)} passages from {len({p['source'] for p in index.passages})} document(s)")
    for warning in index.warnings:
        print(f"Warning: {warning}")
    for p in index.search(args.label, args.snippet, args.top_k, args.min_score):
        print(f"\n[{p['cite']}] score {p['score']}\n  {p['text'][:300]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())