import pytest
from src.evaluate import (
    evaluate,
    false_alarm_rate,
    filter_split,
    find_errors,
    load_dataset,
    macro_f1,
    main,
    to_markdown,
)

HEADER = "id,split,stage,text,label,notes\n"
PAIR_HEADER = "id,split,stage,text,label_you,label_friend,notes\n"


def write_csv(tmp_path, body, header=HEADER, encoding="utf-8"):
    path = tmp_path / "labels.csv"
    path.write_bytes((header + body).encode(encoding))
    return path


def test_load_dataset_single_label_and_normalises(tmp_path):
    path = write_csv(
        tmp_path,
        "1,dev,checkout,Booking fee: £3.50,Drip_Pricing,\n"
        "2,test,listing,Tickets from £20,clean,\n",
    )
    rows, skipped = load_dataset(path)
    assert skipped == []
    assert [r["label"] for r in rows] == ["drip_pricing", "none"]
    assert [r["split"] for r in rows] == ["dev", "test"]
    assert all(r["labeller"] == "single" for r in rows)


def test_load_dataset_pair_skips_missing_and_disagreements(tmp_path):
    path = write_csv(
        tmp_path,
        "1,dev,checkout,Booking fee: £3.50,drip_pricing,drip_pricing,\n"
        "2,test,checkout,Hurry!,false_urgency,none,\n"
        "3,test,listing,Tickets £20,none,,\n",
        header=PAIR_HEADER,
    )
    rows, skipped = load_dataset(path)
    assert [r["id"] for r in rows] == ["1"]
    assert rows[0]["labeller"] == "agreed"
    assert len(skipped) == 2


def test_load_dataset_rejects_unknown_label_and_split(tmp_path):
    with pytest.raises(ValueError, match="unknown label"):
        load_dataset(write_csv(tmp_path, "1,dev,checkout,fee,made_up,\n"))
    with pytest.raises(ValueError, match="unknown split"):
        load_dataset(write_csv(tmp_path, "1,checkout,checkout,fee,none,\n"))


def test_load_dataset_cp1252_gives_clear_message(tmp_path):
    path = write_csv(tmp_path, "1,dev,checkout,Booking fee: £3.50,drip_pricing,\n", encoding="cp1252")
    with pytest.raises(ValueError, match="CSV UTF-8"):
        load_dataset(path)


def test_filter_split():
    rows = [
        {"id": "1", "split": "dev", "text": "a", "label": "none"},
        {"id": "2", "split": "test", "text": "b", "label": "none"},
    ]
    assert [r["id"] for r in filter_split(rows, "dev")] == ["1"]
    assert [r["id"] for r in filter_split(rows, "test")] == ["2"]
    assert len(filter_split(rows, "all")) == 2
    with pytest.raises(ValueError, match="No rows in split"):
        filter_split([rows[0]], "test")


def test_evaluate_macro_f1_errors_and_false_alarms():
    rows = [
        {"id": "1", "text": "Booking fee: £3.50", "label": "drip_pricing"},
        {"id": "2", "text": "Offer ends in 09:59", "label": "false_urgency"},
        {"id": "3", "text": "Tickets from £20", "label": "none"},
    ]
    metrics = evaluate(rows, predict_fn=lambda t: {"drip_pricing"} if "fee" in t else set())
    assert metrics["drip_pricing"]["tp"] == 1
    assert metrics["drip_pricing"]["f1"] == 1.0
    assert metrics["false_urgency"]["fn"] == 1
    assert metrics["false_urgency"]["f1"] == 0.0
    assert macro_f1(metrics) == 0.5
    assert false_alarm_rate(rows, predict_fn=lambda t: {"drip_pricing"} if "fee" in t else set()) == (0, 1)
    errors = find_errors(rows, predict_fn=lambda t: {"drip_pricing"} if "fee" in t else set())
    assert len(errors) == 1 and errors[0]["kind"] == "FN" and errors[0]["id"] == "2"


def test_to_markdown_contains_table():
    rows = [{"id": "1", "text": "Booking fee: £3.50", "label": "drip_pricing"}]
    metrics = evaluate(rows)
    md = to_markdown(metrics, rows, title="rules_v2 on the test split")
    assert "| Label | n | Precision | Recall | F1 |" in md
    assert "| drip_pricing | 1 |" in md
    assert "**Macro F1**" in md


def test_main_supports_split_rules_and_markdown(tmp_path, capsys):
    csv_path = write_csv(
        tmp_path,
        "1,dev,checkout,Booking fee: £3.50,drip_pricing,\n"
        "2,test,checkout,Card processing surcharge: £1.20,drip_pricing,\n"
        "3,test,listing,Tickets from £20,none,\n",
    )
    out_md = tmp_path / "results.md"
    assert main([str(csv_path), "--rules", "rules_v2", "--split", "test", "--markdown", str(out_md)]) == 0
    out = capsys.readouterr().out
    assert "rules_v2 on the test split" in out
    assert "single-labeller" in out
    assert out_md.exists()


def test_main_returns_1_for_missing_file(tmp_path):
    assert main([str(tmp_path / "missing.csv")]) == 1


def test_train_split_name_is_valid_and_filterable(tmp_path):
    path = write_csv(
        tmp_path,
        "1,train,checkout,Booking fee: £3.50,drip_pricing,\n"
        "2,dev,listing,Tickets from £20,none,\n",
    )
    rows, _ = load_dataset(path)
    assert [r["id"] for r in filter_split(rows, "train")] == ["1"]


def test_loader_keeps_the_stage_column(tmp_path):
    path = write_csv(
        tmp_path,
        "1,dev, Listing ,Tickets from £20,none,\n"
        "2,dev,checkout,Booking fee: £3.50,drip_pricing,\n",
    )
    rows, _ = load_dataset(path)
    assert [r["stage"] for r in rows] == ["listing", "checkout"]