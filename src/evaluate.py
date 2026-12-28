"""Evaluate src/classifier.py against a CSV of labelled snippets."""
import argparse
import csv
from pathlib import Path
from src.classifier import RULES_BY_VERSION, RULES_VERSION, classify_snippet

ALLOWED = ("drip_pricing", "false_urgency", "default_optin", "misleading_review", "none")
COVERED = ("drip_pricing", "default_optin", "false_urgency")  # labels the rules can predict
ALIASES = {"clean": "none"}
SPLITS = ("train", "dev", "test")
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "labels" / "labelling_test.csv"


def _norm(value) -> str:
    label = (value or "").strip().lower()
    return ALIASES.get(label, label)


def load_dataset(csv_path: Path) -> tuple[list[dict], list[dict]]:
    """
    Return (rows, skipped).
    Accepts either a `label` column, or the Sprint 0 columns `label_you` + `label_friend`
    (rows count only when both labellers agree). An optional `split` column (dev/test) is kept.
    """
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            has_label = "label" in fields
            has_split = "split" in fields
            has_pair = {"label_you", "label_friend"} <= fields
            if "text" not in fields or not (has_label or has_pair):
                raise ValueError(
                    "CSV needs a `text` column and either `label` or `label_you` + `label_friend`."
                )
            data = list(reader)
    except UnicodeDecodeError:
        raise ValueError(
            "File is not UTF-8. In Excel use Save As > 'CSV UTF-8' so £ signs survive."
        ) from None

    rows, skipped = [], []
    for number, row in enumerate(data, start=2):  # line 1 is the header
        row_id = (row.get("id") or str(number - 1)).strip()
        text = (row.get("text") or "").strip()
        if not text:
            continue
        if has_label:
            label = _norm(row.get("label"))
        else:
            you, friend = _norm(row.get("label_you")), _norm(row.get("label_friend"))
            if not you or not friend:
                skipped.append({"id": row_id, "reason": "missing a label"})
                continue
            if you != friend:
                skipped.append({"id": row_id, "reason": f"labellers disagree ({you} vs {friend})"})
                continue
            label = you
        if label not in ALLOWED:
            raise ValueError(f"Row id {row_id}: unknown label {label!r}. Allowed: {ALLOWED}")
        split = (row.get("split") or "").strip().lower() if has_split else ""
        if split and split not in SPLITS:
            raise ValueError(f"Row id {row_id}: unknown split {split!r}. Allowed: {SPLITS}")
        rows.append(
            {
                "id": row_id,
                "text": text,
                "label": label,
                "split": split,
                "stage": (row.get("stage") or "").strip().lower(),
                "labeller": "single" if has_label else "agreed",
            }
        )
    return rows, skipped


def predict(text: str, version: str = RULES_VERSION) -> set[str]:
    return {flag["label"] for flag in classify_snippet(text, version)}


def filter_split(rows: list[dict], split: str) -> list[dict]:
    """Keep only rows in 'dev' or 'test'; 'all' keeps everything."""
    if split == "all":
        return rows
    chosen = [r for r in rows if r["split"] == split]
    if not chosen:
        raise ValueError(
            f"No rows in split {split!r}. Does the CSV have a `split` column with dev/test?"
        )
    return chosen


def evaluate(rows: list[dict], labels: tuple[str, ...] = COVERED, predict_fn=predict) -> dict[str, dict]:
    """TP, FP, FN, support, precision, recall and F1 per label. Undefined values are None."""
    counts = {lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in labels}
    for row in rows:
        predicted = predict_fn(row["text"])
        for lbl in labels:
            is_true, is_pred = row["label"] == lbl, lbl in predicted
            if is_true and is_pred:
                counts[lbl]["tp"] += 1
            elif is_pred:
                counts[lbl]["fp"] += 1
            elif is_true:
                counts[lbl]["fn"] += 1

    metrics = {}
    for lbl, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        if tp:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0 if fp + fn else None
        metrics[lbl] = {
            **c,
            "support": tp + fn,
            "precision": None if precision is None else round(precision, 4),
            "recall": None if recall is None else round(recall, 4),
            "f1": None if f1 is None else round(f1, 4),
        }
    return metrics


def macro_f1(metrics: dict[str, dict]) -> float | None:
    scores = [m["f1"] for m in metrics.values() if m["support"] > 0 and m["f1"] is not None]
    return round(sum(scores) / len(scores), 4) if scores else None


def find_errors(rows: list[dict], labels: tuple[str, ...] = COVERED, predict_fn=predict) -> list[dict]:
    """Every false positive and false negative, for error analysis."""
    errors = []
    for row in rows:
        predicted = predict_fn(row["text"])
        for lbl in labels:
            if lbl in predicted and row["label"] != lbl:
                errors.append(
                    {"id": row["id"], "kind": "FP", "label": lbl, "truth": row["label"], "text": row["text"]}
                )
            elif row["label"] == lbl and lbl not in predicted:
                errors.append(
                    {"id": row["id"], "kind": "FN", "label": lbl, "truth": row["label"], "text": row["text"]}
                )
    return errors


def false_alarm_rate(rows: list[dict], predict_fn=predict) -> tuple[int, int]:
    """(flagged, total) among rows whose true label is 'none'."""
    clean = [r for r in rows if r["label"] == "none"]
    return sum(1 for r in clean if predict_fn(r["text"])), len(clean)


def _fmt(value) -> str:
    return "  n/a" if value is None else f"{value:>5.2f}"


def format_report(
    metrics: dict[str, dict],
    rows: list[dict],
    skipped: list[dict],
    title: str = RULES_VERSION,
    predict_fn=predict,
) -> str:
    flagged, clean_total = false_alarm_rate(rows, predict_fn)
    lines = [
        f"Evaluated {len(rows)} snippet(s) with {title} ({len(skipped)} skipped)",
        f"{'label':<16} {'n':>3} {'TP':>3} {'FP':>3} {'FN':>3}  {'Prec':>5}  {'Rec':>5}  {'F1':>5}",
        "-" * 55,
    ]
    for lbl, m in metrics.items():
        lines.append(
            f"{lbl:<16} {m['support']:>3} {m['tp']:>3} {m['fp']:>3} {m['fn']:>3}  "
            f"{_fmt(m['precision'])}  {_fmt(m['recall'])}  {_fmt(m['f1'])}"
        )
    lines.append("-" * 55)
    lines.append(f"Macro F1 (labels with examples): {_fmt(macro_f1(metrics)).strip()}")
    if clean_total:
        lines.append(f"False alarms on 'none' rows: {flagged}/{clean_total}")
    if any(r.get("labeller") == "single" for r in rows):
        lines.append(
            "Note: single-labeller data (no second annotator), so labels are not yet independently checked."
        )
    uncovered = sum(1 for r in rows if r["label"] not in COVERED and r["label"] != "none")
    if uncovered:
        lines.append(
            f"Note: {uncovered} row(s) have a label the rules cannot predict (e.g. misleading_review)."
        )
    return "\n".join(lines)


def format_errors(errors: list[dict]) -> str:
    if not errors:
        return "No errors."
    return "\n".join(
        f"[{e['kind']}] id={e['id']} predicted/expected {e['label']} (truth: {e['truth']}): {e['text']}"
        for e in errors
    )


def to_markdown(metrics: dict[str, dict], rows: list[dict], title: str = RULES_VERSION) -> str:
    out = [
        f"### {title} on {len(rows)} labelled snippets",
        "",
        "| Label | n | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for lbl, m in metrics.items():
        cells = ["n/a" if m[k] is None else f"{m[k]:.2f}" for k in ("precision", "recall", "f1")]
        out.append(f"| {lbl} | {m['support']} | " + " | ".join(cells) + " |")
    score = macro_f1(metrics)
    out.append(f"| **Macro F1** | | | | {'n/a' if score is None else f'{score:.2f}'} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the rule-based classifier on a labelled CSV")
    parser.add_argument("csv_path", type=Path, nargs="?", default=DEFAULT_CSV)
    parser.add_argument("--split", choices=("train", "dev", "test", "all"), default="all")
    parser.add_argument("--rules", choices=sorted(RULES_BY_VERSION), default=RULES_VERSION)
    parser.add_argument("--markdown", type=Path, help="also write the results table to this file")
    args = parser.parse_args(argv)

    try:
        rows, skipped = load_dataset(args.csv_path)
        rows = filter_split(rows, args.split)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 1
    if not rows:
        print("No usable labelled rows found.")
        return 1

    def predict_fn(text):
        return predict(text, args.rules)

    title = f"{args.rules} on the {args.split} split"
    metrics = evaluate(rows, predict_fn=predict_fn)
    print(format_report(metrics, rows, skipped, title, predict_fn))
    print("\nErrors to study:")
    print(format_errors(find_errors(rows, predict_fn=predict_fn)))
    if skipped:
        print("\nSkipped rows:")
        for item in skipped:
            print(f"  id={item['id']}: {item['reason']}")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(to_markdown(metrics, rows, title), encoding="utf-8")
        print(f"\nWrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())