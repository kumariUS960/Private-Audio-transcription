"""Checks for the mock analysis LLM. Run: python gateway/test_mock_llm.py
(fuller tests: python -m pytest call_analytics/tests/test_mock_llm.py)"""
import json

from mock_llm import END, START, analyse, parse_transcript, respond

PROMPT = f"""Analyse this call.
{START}
[1.20] AGENT: Thank you for calling, how can I help?
[4.00] CUSTOMER: I was charged twice for my bill and I want a refund today please.
[9.50] NON-SPEECH: [Music]
[60.00] AGENT: I'm sorry. I've raised it with the billing team, they will refund it within two days.
[66.00] CUSTOMER: Okay, thank you.
{END}"""
SCHEMA = {"properties": {
    "problems": {"items": {"properties": {"severity": {"enum": ["Critical", "High", "Medium", "Low"]}}}},
    "resolution": {"properties": {"outcome": {"enum": ["resolved_on_call", "escalated", "callback_promised",
                                                       "unresolved"]}}}}}

lines = parse_transcript(PROMPT)
assert [l["role"] for l in lines] == ["AGENT", "CUSTOMER", "NON-SPEECH", "AGENT", "CUSTOMER"]
out = analyse(PROMPT, SCHEMA)
assert out["problems"][0]["severity"] == "Critical"
assert out["problems"][0]["evidence"] == {"quote": "I was charged twice for my bill and", "start": 4.0}
assert out["resolution"]["outcome"] == "escalated"
assert out["resolution"]["confirmed_with_customer"] is True
assert 15 <= len(out["call_reason"].split()) <= 20
body = {"messages": [{"role": "user", "content": PROMPT}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}}
# the reply holds only the fields the schema asks for (sentiment is left out for calls without customer speech)
assert json.loads(respond(body)) == {k: v for k, v in out.items() if k in SCHEMA["properties"]}
print("mock llm OK")

# scenario choice: only names offered in the enum, keyword match on customer lines, else the last (Other)
pick = {"type": "object", "properties": {"scenario": {"enum": ["Refund status", "Payment or double charge", "Other"]}}}
body = {"messages": [{"role": "user", "content": PROMPT}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": pick}}}
assert json.loads(respond(body)) == {"scenario": "Payment or double charge"}
pick["properties"]["scenario"]["enum"] = ["Account access or login", "Other"]
assert json.loads(respond(body)) == {"scenario": "Other"}
print("mock llm scenarios OK")
