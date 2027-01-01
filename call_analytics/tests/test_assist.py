from call_analytics import assist
from call_analytics import knowledge as kn

NAMES = {"Payment or double charge": "Money taken twice or a payment that failed",
         "Refund status": "Waiting for money back",
         "Technical fault": "The service or device does not work"}


def test_question_is_matched_to_a_scenario():
    assert assist.match_scenario("I was charged twice this month", NAMES) == "Payment or double charge"
    assert assist.match_scenario("where is my refund", NAMES) == "Refund status"
    assert assist.match_scenario("hello there", NAMES) is None


def test_match_uses_customer_words():
    names = {"Technical fault": "A service or device is not working properly.", "Refund status": "Where is a refund."}
    assert assist.match_scenario("My internet keeps dropping", names) == "Technical fault"
    assert assist.match_scenario("My network is not working", names) == "Technical fault"
    assert assist.label("Technical fault") == "Technical fault (internet and network)"
    assert assist.label("Refund status") == "Refund status"


def test_only_approved_items_answer(tmp_path):
    db = tmp_path / "knowledge.sqlite"
    conn = kn.open_db(db)
    item = kn.add_item(conn, "Refund status", "synthetic_text", "tips",
                       "Confirm the date the refund was raised before giving a timeline.", [("call_0123456789abcdef", None)])
    conn.commit()
    conn.close()
    assert assist.scenario_items(db, "synthetic_text", "Refund status", approved_only=True) == []
    draft = assist.scenario_items(db, "synthetic_text", "Refund status", approved_only=False)
    assert not assist.has_answer(draft)
    assert "(draft, not reviewed)" in assist.insight_markdown("Refund status", draft, None)
    kn.set_status(db, item, "approved", "reviewer")
    rows = assist.scenario_items(db, "synthetic_text", "Refund status", approved_only=True)
    assert assist.has_answer(rows)
    assert "not reviewed" not in assist.insight_markdown("Refund status", rows, None)


def test_no_knowledge_database_means_no_answer(tmp_path):
    assert assist.scenario_items(tmp_path / "none.sqlite", "real", "Refund status", approved_only=True) == []


def test_readable_drops_cut_off_drafts():
    rows = [{"text": "Customer said: Hi, I ordered a (seen in 1 call).", "status": "draft"},
            {"text": "Customer said: kept after review", "status": "approved"},
            {"text": "Connection is not working.", "status": "draft"}]
    assert assist.readable(rows) == rows[1:]
