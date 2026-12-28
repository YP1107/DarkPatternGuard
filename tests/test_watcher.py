from src.watcher import compute_sha256, extract_added_snippet, extract_clean_text


def test_checkbox_state_is_kept():
    html = '<label><input type="checkbox" checked> Cover £7.99</label><label><input type="checkbox"> Gift £2</label>'
    assert extract_clean_text(html) == "[x] Cover £7.99\n[ ] Gift £2"


def test_inline_tags_stay_on_one_line():
    assert extract_clean_text("<p>Total: <b>£10.00</b></p>") == "Total: £10.00"


def test_scripts_and_hidden_text_removed():
    html = "<script>x=1</script><div hidden>secret</div><p>Hello</p>"
    assert extract_clean_text(html) == "Hello"


def test_spacing_only_change_gives_same_hash():
    a = extract_clean_text("<p>Fee   £3.50</p>")
    b = extract_clean_text("<p>Fee £3.50</p>")
    assert compute_sha256(a) == compute_sha256(b)


def test_added_line_is_detected():
    assert extract_added_snippet("A\nB", "A\nBooking fee £3.50\nB") == "Booking fee £3.50"


def test_removed_line_gives_empty_snippet():
    assert extract_added_snippet("A\nB", "A") == ""


def test_line_starting_with_plus_signs_is_kept():
    assert extract_added_snippet("A", "A\n+++ offer") == "+++ offer"