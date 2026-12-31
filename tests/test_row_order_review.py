"""Literal strings, physical reads and the full set of later-start misses."""

from provenance.row_order_review_20261231 import audit


def test_exact_preserves_line_endings():
    gold = "One.\nTwo.\nThree.\nFour."
    assert audit.exact(gold, gold)
    for changed in (gold + "\n", gold + "\r\n", gold.replace("\n", "\r\n"), gold + " "):
        assert not audit.exact(changed, gold)


def test_literal_matches_rescore_all_development_reports():
    assert audit.development() == 3679


def test_measured_versus_scheduled_judgments_and_error_directions():
    cost, errors = audit.evaluate()
    assert cost == dict(native_judgments=280800, nominal_judgments=589824,
                        reused=309024, generations=3456)
    assert errors == {("wide narrow", 10, "narrow"): 8, ("wide narrow", 5, "wide"): 1,
                      ("black white", 5, "black"): 3, ("red blue", 5, "red"): 2}
