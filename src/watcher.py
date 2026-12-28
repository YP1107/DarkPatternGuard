import difflib
import hashlib
import unicodedata
from bs4 import BeautifulSoup
from src.db import use_connection

INLINE_TAGS = [
    "a", "b", "strong", "em", "i", "u",
    "small", "span", "mark", "abbr", "sup", "sub",
]


def extract_clean_text(html: str) -> str:
    """Visible text, one block per line, with tick-box state kept as [x] / [ ]."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.select("[hidden]"):
        if not tag.decomposed:
            tag.decompose()

    for box in soup.find_all("input", attrs={"type": ["checkbox", "radio"]}):
        box.replace_with("[x] " if box.has_attr("checked") else "[ ] ")

    for tag in soup(INLINE_TAGS):
        tag.unwrap()
    soup.smooth()

    text = unicodedata.normalize("NFKC", soup.get_text(separator="\n"))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_added_snippet(old_text: str, new_text: str) -> str:
    """Lines that are new or changed in new_text."""
    old_lines, new_lines = old_text.splitlines(), new_text.splitlines()
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    added = []
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.extend(new_lines[j1:j2])
    return "\n".join(added)


def record_snapshot(page_id: int, html: str, conn=None) -> dict:
    """
    Save a new snapshot only if the page text hash changed.
    Returns status info including is_baseline and any changed_snippet.
    Pass conn to join a transaction controlled by the caller.
    """
    clean_text = extract_clean_text(html)
    content_hash = compute_sha256(clean_text)

    with use_connection(conn) as db:
        with db.cursor() as cur:
            cur.execute(
                """
                SELECT id, content_text, content_hash
                FROM page_snapshots
                WHERE page_id = %s
                ORDER BY captured_at DESC, id DESC
                LIMIT 1
                """,
                (page_id,),
            )
            previous = cur.fetchone()

            if previous and previous["content_hash"] == content_hash:
                return {
                    "changed": False,
                    "is_baseline": False,
                    "snapshot_id": previous["id"],
                    "previous_snapshot_id": None,
                    "content_hash": content_hash,
                    "changed_snippet": "",
                }

            cur.execute(
                """
                INSERT INTO page_snapshots (page_id, content_text, content_hash)
                VALUES (%s, %s, %s)
                """,
                (page_id, clean_text, content_hash),
            )
            new_snapshot_id = cur.lastrowid

    previous_id = previous["id"] if previous else None
    changed_snippet = (
        extract_added_snippet(previous["content_text"], clean_text)
        if previous
        else clean_text
    )

    return {
        "changed": True,
        "is_baseline": previous is None,
        "snapshot_id": new_snapshot_id,
        "previous_snapshot_id": previous_id,
        "content_hash": content_hash,
        "changed_snippet": changed_snippet,
    }