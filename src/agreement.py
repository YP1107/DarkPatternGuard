"""Measure inter-labeller agreement (Cohen's kappa) on the Sprint 0 CSV."""
import argparse
import csv
from collections import Counter
from pathlib import Path

ALLOWED = ("drip_pricing", "false_urgency", "default_optin", "misleading_review", "none")
ALIASES = {"clean": "none"}
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "labels" / "labelling_test.csv"
MIN_ROWS = 40
GO_KAPPA = 0.60
BORDERLINE_KAPPA = 0.40


def _norm(value) -> str:
    label = (value or "").strip().lower()
    return ALIASES.get(label, label)


def load_pairs(csv_path: Path) -> tuple[list[dict], list[dict]]:
    """Return (paired_rows, skipped_rows) from a CSV with text, label_you, label_friend."""
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            required = {"text", "label_you", "label_friend"}
            if not required.issubset(fields):
                raise ValueError(f"CSV must contain columns: {sorted(required)}")
            data = list(reader)
    except UnicodeDecodeError:
        raise ValueError(
            "File is not UTF-8. In Excel use Save As > 'CSV UTF-8' so £ signs survive."
        ) from None

    pairs, skipped = [], []
    for number, row in enumerate(data, start=2):
        row_id = (row.get("id") or str(number - 1)).strip()
        text = (row.get("text") or "").strip()
        if not text:
            continue
        you = _norm(row.get("label_you"))
        friend = _norm(row.get("label_friend"))
        if not you or not friend:
            skipped.append({"id": row_id, "reason": "missing a label"})
            continue
        if you not in ALLOWED:
            raise ValueError(f"Row id {row_id}: unknown label_you {you!r}. Allowed: {ALLOWED}")
        if friend not in ALLOWED:
            raise ValueError(f"Row id {row_id}: unknown label_friend {friend!r}. Allowed: {ALLOWED}")
        pairs.append({"id": row_id, "text": text, "label_you": you, "label_friend": friend})
    return pairs, skipped


def cohens_kappa(pairs: list[dict]) -> dict:
    """Compute observed agreement, expected chance agreement, and Cohen's kappa."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreed": 0, "percent_agreement": None, "kappa": None}

    agreed = sum(1 for r in pairs if r["label_you"] == r["label_friend"])
    po = agreed / n

    you_counts = Counter(r["label_you"] for r in pairs)
    friend_counts = Counter(r["label_friend"] for r in pairs)
    labels = set(you_counts) | set(friend_counts)
    pe = sum((you_counts[lbl] / n) * (friend_counts[lbl] / n) for lbl in labels)

    kappa = None if pe == 1.0 else (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "agreed": agreed,
        "percent_agreement": round(po, 4),
        "kappa": None if kappa is None else round(kappa, 4),
    }


def interpret_kappa(kappa: float | None) -> str:
    """Landis and Koch bands, for describing the score in words."""
    if kappa is None:
        return "undefined (all rows have the exact same label)"
    if kappa < 0.0:
        return "poor (less than chance)"
    if kappa < 0.21:
        return "slight"
    if kappa < 0.41:
        return "fair"
    if kappa < 0.61:
        return "moderate"
    if kappa < 0.81:
        return "substantial"
    return "almost perfect"


def verdict(kappa: float | None) -> str:
    """The project's go/no-go rule for Sprint 0."""
    if kappa is None:
        return "CANNOT DECIDE: kappa is undefined (add more varied examples)"
    if kappa >= GO_KAPPA:
        return "GO: labels are clear enough"
    if kappa >= BORDERLINE_KAPPA:
        return "BORDERLINE: read the disagreements and tighten the definitions"
    return "NO-GO: simplify the labels before building more"


def label_counts(pairs: list[dict]) -> dict[str, tuple[int, int]]:
    """Per label: (times you used it, times your friend used it)."""
    you = Counter(r["label_you"] for r in pairs)
    friend = Counter(r["label_friend"] for r in pairs)
    return {lbl: (you[lbl], friend[lbl]) for lbl in ALLOWED if you[lbl] or friend[lbl]}


def top_confusions(pairs: list[dict]) -> list[tuple[tuple[str, str], int]]:
    """Most common (you, friend) label pairs among disagreements."""
    c = Counter(
        (r["label_you"], r["label_friend"]) for r in pairs if r["label_you"] != r["label_friend"]
    )
    return c.most_common()


def format_report(pairs: list[dict], skipped: list[dict], stats: dict) -> str:
    lines = [f"Compared {stats['n']} paired row(s) ({len(skipped)} skipped)"]
    if stats["n"] == 0:
        return "\n".join(lines)
    if stats["n"] < MIN_ROWS:
        lines.append(
            f"Warning: only {stats['n']} paired rows (target is {MIN_ROWS}); treat the score as rough."
        )

    pct = stats["percent_agreement"] * 100
    k_str = "n/a" if stats["kappa"] is None else f"{stats['kappa']:.2f}"
    lines.append(f"Agreed: {stats['agreed']}/{stats['n']} ({pct:.1f}%)")
    lines.append(f"Cohen's kappa: {k_str} ({interpret_kappa(stats['kappa'])})")
    lines.append(f"Verdict: {verdict(stats['kappa'])}")

    lines.append("\nLabel use (you / friend):")
    for lbl, (a, b) in label_counts(pairs).items():
        lines.append(f"  {lbl:<18} {a:>3} / {b:<3}")

    disagreements = [r for r in pairs if r["label_you"] != r["label_friend"]]
    if disagreements:
        lines.append("\nMost common confusions (you -> friend):")
        for (you, friend), count in top_confusions(pairs):
            lines.append(f"  {count}x  {you} -> {friend}")
        lines.append("\nDisagreements to review:")
        for r in disagreements:
            lines.append(
                f"  id={r['id']}: you={r['label_you']} vs friend={r['label_friend']} | {r['text']}"
            )
    else:
        lines.append("\nNo disagreements.")

    if skipped:
        lines.append("\nSkipped rows:")
        for item in skipped:
            lines.append(f"  id={item['id']}: {item['reason']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compute Cohen's kappa for Sprint 0 labels")
    parser.add_argument("csv_path", type=Path, nargs="?", default=DEFAULT_CSV)
    args = parser.parse_args(argv)

    try:
        pairs, skipped = load_pairs(args.csv_path)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 1
    if not pairs:
        print("No usable paired rows found.")
        return 1

    stats = cohens_kappa(pairs)
    print(format_report(pairs, skipped, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())