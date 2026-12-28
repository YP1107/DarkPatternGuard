import pytest
from src.agreement import (
    cohens_kappa,
    interpret_kappa,
    label_counts,
    load_pairs,
    main,
    top_confusions,
    verdict,
)

HEADER = "id,stage,text,label_you,label_friend,notes\n"


def write(tmp_path, body, encoding="utf-8"):
    path = tmp_path / "labels.csv"
    path.write_bytes((HEADER + body).encode(encoding))
    return path


def pairs_of(*rows):
    return [
        {"id": str(i), "text": "t", "label_you": a, "label_friend": b}
        for i, (a, b) in enumerate(rows, 1)
    ]


def test_perfect_agreement_gives_kappa_one():
    p = pairs_of(("drip_pricing",) * 2, ("false_urgency",) * 2, ("none",) * 2, ("default_optin",) * 2)
    stats = cohens_kappa(p)
    assert stats["kappa"] == 1.0 and stats["percent_agreement"] == 1.0


def test_known_kappa_value():
    # 10 rows, 8 agree; marginals give pe = 0.5, so kappa = (0.8 - 0.5) / 0.5 = 0.6
    p = pairs_of(
        *[("none", "none")] * 4,
        *[("drip_pricing", "drip_pricing")] * 4,
        ("none", "drip_pricing"),
        ("drip_pricing", "none"),
    )
    assert cohens_kappa(p)["kappa"] == 0.6


def test_all_same_label_is_undefined_not_a_crash():
    assert cohens_kappa(pairs_of(("none", "none"), ("none", "none")))["kappa"] is None
    assert cohens_kappa([])["kappa"] is None


def test_verdict_thresholds_match_the_project_rule():
    assert verdict(0.60).startswith("GO")
    assert verdict(0.59).startswith("BORDERLINE")
    assert verdict(0.40).startswith("BORDERLINE")
    assert verdict(0.39).startswith("NO-GO")
    assert verdict(None).startswith("CANNOT")


def test_interpretation_bands():
    assert interpret_kappa(0.7) == "substantial"
    assert interpret_kappa(-0.1).startswith("poor")


def test_loader_skips_missing_normalises_and_rejects_unknown(tmp_path):
    ok = write(
        tmp_path,
        "1,checkout,fee,Drip_Pricing,drip_pricing,\n2,basket,timer,none,,\n3,listing,x,clean,none,\n",
    )
    pairs, skipped = load_pairs(ok)
    assert [p["label_you"] for p in pairs] == ["drip_pricing", "none"]
    assert skipped[0]["id"] == "2"
    with pytest.raises(ValueError, match="unknown label_friend"):
        load_pairs(write(tmp_path, "1,checkout,fee,none,drip_prcing,\n"))


def test_cp1252_file_gives_clear_message(tmp_path):
    with pytest.raises(ValueError, match="CSV UTF-8"):
        load_pairs(write(tmp_path, "1,checkout,fee £3,none,none,\n", encoding="cp1252"))


def test_counts_and_confusions():
    p = pairs_of(("none", "drip_pricing"), ("none", "drip_pricing"), ("false_urgency", "none"))
    assert label_counts(p)["none"] == (2, 1)
    assert top_confusions(p)[0] == (("none", "drip_pricing"), 2)


def test_main_reports_verdict_and_warns_on_small_sets(tmp_path, capsys):
    path = write(
        tmp_path,
        "1,checkout,fee,drip_pricing,drip_pricing,\n2,basket,t,none,false_urgency,\n",
    )
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "Verdict:" in out and "only 2 paired rows" in out and "Disagreements to review" in out


def test_main_returns_1_for_missing_file(tmp_path):
    assert main([str(tmp_path / "nope.csv")]) == 1