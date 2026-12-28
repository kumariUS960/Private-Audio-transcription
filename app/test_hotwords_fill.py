from transcribe_page import saved_hotwords


def test_saved_hotwords_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "hotwords.txt"
    path.write_text("# comment\n\nrefund\n  direct debit \n", encoding="utf-8")
    assert saved_hotwords(path) == "refund\ndirect debit"
    assert saved_hotwords(tmp_path / "missing.txt") == ""
