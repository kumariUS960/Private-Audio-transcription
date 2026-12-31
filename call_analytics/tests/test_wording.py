from call_analytics import wording


def test_copied_lines_are_replaced():
    assert wording.summary("Refund status", "The customer called because So I sent it back.") == \
        "The customer called about: refund status."
    assert wording.problem("Refund status", "Customer said: So I sent it back.") == "Refund status"


def test_other_text_is_kept():
    assert wording.summary("Refund status", "The refund is late.") == "The refund is late."
    assert wording.summary("Refund status", None) == "none"
    assert wording.problem("Refund status", "Refund has not arrived") == "Refund has not arrived"
