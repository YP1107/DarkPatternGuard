from pathlib import Path
import pytest
from src.classifier import classify_snippet
from src.watcher import extract_added_snippet, extract_clean_text

SHOPS = Path(__file__).resolve().parent.parent / "data" / "mock_shops"


def labels(text):
    return [flag["label"] for flag in classify_snippet(text)]


def page_text(name):
    return extract_clean_text((SHOPS / f"brumtickets_{name}.html").read_text(encoding="utf-8"))


def test_empty_snippet_gives_no_flags():
    assert classify_snippet("") == []
    assert classify_snippet("   \n  ") == []


def test_clean_page_raises_no_flags():
    assert labels(page_text("clean")) == []


@pytest.mark.parametrize("variant, expected", [
    ("drip", "drip_pricing"),
    ("optin", "default_optin"),
    ("urgency", "false_urgency"),
])
def test_each_risky_page_raises_exactly_its_flag(variant, expected):
    snippet = extract_added_snippet(page_text("clean"), page_text(variant))
    assert labels(snippet) == [expected]


@pytest.mark.parametrize("text", [
    "Booking fee: £3.50",
    "Service fee £2.00 added at payment",
])
def test_fee_with_price_is_drip_pricing(text):
    assert labels(text) == ["drip_pricing"]


@pytest.mark.parametrize("text", [
    "No booking fee on any ticket",
    "Booking fee",                       # no price attached
    "Delivery: Free e-ticket",
])
def test_fee_wording_without_a_charge_is_not_flagged(text):
    assert labels(text) == []


@pytest.mark.parametrize("text", [
    "Only 2 tickets left at this price",
    "Offer ends in 09:59",
    "Hurry, expires in 5 minutes",
    "Reserved for 09:59 minutes",
])
def test_urgency_wording_is_flagged(text):
    assert labels(text) == ["false_urgency"]


def test_event_time_is_not_urgency():
    assert labels("Saturday 14 March 2027, 19:30") == []


@pytest.mark.parametrize("text, expected", [
    ("[x] Add breakdown cover £7.99/month", ["default_optin"]),
    ("[x] Email me offers", ["default_optin"]),
    ("[x] I agree to the terms and conditions", []),
    ("[ ] Ticket protection (£5.99)", []),
])
def test_ticked_boxes(text, expected):
    assert labels(text) == expected


def test_flags_have_expected_fields():
    flag = classify_snippet("Booking fee: £3.50")[0]
    assert set(flag) == {"label", "confidence", "evidence", "reason", "model_used"}
    assert flag["confidence"] is None


@pytest.mark.parametrize("text", [
    "Handling charge of £2.25 applies at payment",
    "Admin charge: £4.00 per order",
    "Payment protection fee: £2.50",
    "Card processing surcharge: £1.20",
    "Selling fast – book soon",
    "Final hours! Sale ends midnight",
])
def test_v2_catches_wider_wording_that_v1_misses(text):
    assert classify_snippet(text, "rules_v1") == []
    assert len(classify_snippet(text, "rules_v2")) == 1


@pytest.mark.parametrize("text", [
    "No handling charge on any order",
    "Delivery £0.00 (free standard shipping)",
    "Door opens at 19:00, show starts at 20:00",
    "£45.00 including all taxes and fees",
    "Handling charge",  # no price attached
])
def test_v2_keeps_the_false_alarm_guards(text):
    assert classify_snippet(text, "rules_v2") == []


def test_v1_is_frozen_and_version_is_recorded():
    assert classify_snippet("Booking fee: £3.50", "rules_v1")[0]["model_used"] == "rules_v1"
    assert classify_snippet("Booking fee: £3.50")[0]["model_used"] == "rules_v2"
    with pytest.raises(ValueError):
        classify_snippet("x", "rules_v9")