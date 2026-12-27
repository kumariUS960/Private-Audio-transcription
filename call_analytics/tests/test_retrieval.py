"""Call search: ranking, refusal and the scores."""
import yaml

from call_analytics import retrieval as r
from call_analytics.config import REPO_ROOT


def doc(*lines):
    return {"segments": [{"speaker": 0, "text": t} for t in lines] + [{"speaker": None, "text": "[Music]"}]}


DOCS = {"syn_001": doc("My internet keeps dropping every day."),
        "syn_002": doc("You took my payment twice this month.")}


def test_search_ranks_and_refuses():
    index = r.Index(DOCS)
    assert index.search("internet drops")[0]["call"] == "syn_001"
    assert index.search("roaming charges in Japan") == []
    assert index.search("the and of") == []


def test_scores():
    questions = [{"q": "payment taken twice", "calls": ["syn_002"]}, {"q": "roaming in Japan", "calls": []}]
    assert r.evaluate(DOCS, questions) == {"questions": 1, "hit1": 1.0, "recall3": 1.0, "mrr": 1.0,
                                           "wrongly_refused": 0, "refused": 1, "unanswerable": 1}


def test_question_file_names_only_existing_calls():
    questions = yaml.safe_load((REPO_ROOT / "fixtures" / "retrieval_questions.yaml").read_text(encoding="utf-8"))
    names = {p.stem for p in (REPO_ROOT / "fixtures" / "transcripts").glob("syn_*.json")}
    assert questions and all(set(q["calls"]) <= names for q in questions)
