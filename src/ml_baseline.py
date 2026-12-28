"""TF-IDF + Logistic Regression baseline, scored with the same code as the rules."""

import argparse
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline

from src.evaluate import (
    DEFAULT_CSV,
    evaluate,
    filter_split,
    find_errors,
    format_errors,
    format_report,
    load_dataset,
)


def make_model() -> Pipeline:
    # Character n-grams keep "[x]" and "£", which a default word tokenizer throws away.
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def predictor_from(model):
    """Wrap a fitted model so it looks like the rules: text -> set of labels (never 'none')."""
    def predict_fn(text: str) -> set[str]:
        return {model.predict([text])[0]} - {"none"}
    return predict_fn


def train(rows: list[dict]) -> Pipeline:
    labels = {r["label"] for r in rows}
    if len(labels) < 2:
        raise ValueError(f"Need at least 2 different labels to train, found {sorted(labels)}.")
    model = make_model()
    model.fit([r["text"] for r in rows], [r["label"] for r in rows])
    return model


def leave_one_out_predictor(rows: list[dict]):
    """Predictions for every row from a model that never saw that row (matched by text)."""
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    preds = cross_val_predict(make_model(), texts, labels, cv=LeaveOneOut())
    by_text = {t: {p} - {"none"} for t, p in zip(texts, preds)}
    return lambda text: by_text[text]


def training_rows(rows: list[dict]) -> tuple[list[dict], str]:
    """Train on the 'train' split when the data has one; older files without it train on 'dev'."""
    if any(r["split"] == "train" for r in rows):
        return filter_split(rows, "train"), "train"
    return filter_split(rows, "dev"), "dev"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="ML baseline: train on the training split, score on dev (and test with --final)"
    )
    parser.add_argument("csv_path", type=Path, nargs="?", default=DEFAULT_CSV)
    parser.add_argument(
        "--final",
        action="store_true",
        help="also score the locked test split. Do this once, at the very end.",
    )
    args = parser.parse_args(argv)

    try:
        rows, skipped = load_dataset(args.csv_path)
        train_rows, train_name = training_rows(rows)
        model = train(train_rows)
        # With a 'train' split, dev is the fair place to look; the old dev->test layout scores test.
        eval_name = "dev" if train_name == "train" else "test"
        eval_rows = filter_split(rows, eval_name)
        test_rows = filter_split(rows, "test") if args.final and eval_name != "test" else None
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 1

    fn = predictor_from(model)
    title = f"TF-IDF + LogReg, trained on {len(train_rows)} {train_name} rows, scored on {eval_name}"
    print(format_report(evaluate(eval_rows, predict_fn=fn), eval_rows, skipped, title, fn))
    print("\nErrors to study:")
    print(format_errors(find_errors(eval_rows, predict_fn=fn)))

    if test_rows is not None:
        title = f"FINAL: TF-IDF + LogReg, trained on {len(train_rows)} {train_name} rows, scored on test"
        print("\n" + format_report(evaluate(test_rows, predict_fn=fn), test_rows, skipped, title, fn))

    if train_name == "dev":  # small legacy file: also show leave-one-out over everything
        loo = leave_one_out_predictor(rows)
        print(
            "\n"
            + format_report(
                evaluate(rows, predict_fn=loo),
                rows,
                skipped,
                f"TF-IDF + LogReg, leave-one-out over all {len(rows)} rows",
                loo,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())