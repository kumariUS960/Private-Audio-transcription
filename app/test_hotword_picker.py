from hotword_picker import load_terms, pick

TERMS = {"broadband": ["broadband"], "router": ["router"], "refund": ["refund", "refunded"],
         "two-factor authentication": ["two-factor authentication"], "chargeback": ["chargeback"],
         "direct debit": ["direct debit"]}


def test_picks_only_what_is_heard():
    assert pick("My broadband drops and the router, the router blinks.", TERMS) == ["router", "broadband"]
    assert pick("I want it refunded to my direct debit.", TERMS) == ["refund", "direct debit"]
    assert pick("Hello, how are you today?", TERMS) == []


def test_picks_a_misspelt_long_term_but_not_a_lookalike_short_one():
    assert pick("Is the two factor authentification on?", TERMS) == ["two-factor authentication"]
    assert pick("My broad band is down", TERMS) == ["broadband"]
    assert pick("Which route did you charge me on?", TERMS) == []


def test_load_terms_reads_other_spellings(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("# comment\n\nlog in: login, sign in\nrouter\n", encoding="utf-8")
    assert load_terms(path) == {"log in": ["log in", "login", "sign in"], "router": ["router"]}
    assert load_terms(tmp_path / "missing.txt") == {}
