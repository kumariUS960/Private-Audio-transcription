"""The landing (home) page: what the product does, how one call moves through it, and why it is more than a transcript.

Static text only, so it works without any database or model. The sample lines are made up.
"""
import streamlit as st

# One made-up call followed through the four steps: (number, name, what happens, example of the result)
STEPS = (
    ("1", "Transcribe", "The recording becomes text, showing who spoke and when.",
     "00:05 Customer: It's Sam Lee. There's a charge I never ordered."),
    ("2", "Redact", "Names, numbers and addresses are replaced with tags.",
     "00:05 Customer: It's &lt;PERSON&gt;. There's a charge I never ordered."),
    ("3", "Analyse", "The call is labelled, so similar calls are counted together.",
     "Scenario: billing dispute · Outcome: resolved · Sentiment: frustrated, then satisfied"),
    ("4", "Coach", "Calls like this become a lesson that a person approves.",
     "Check the order history, explain the charge, refund it, then show how to block repeats."),
)

# (what is compared, transcript-only tool, this app)
DIFFERENCE = (
    ("What you get", "A transcript", "Transcripts, call insights and training material"),
    ("Where audio is processed", "Often a cloud service", "On your own hardware"),
    ("Personal details", "Often left in the text", "Replaced with tags"),
    ("Where advice comes from", "No advice", "Your own calls, with the source calls listed"),
    ("Before agents see it", "Nothing to check", "A person approves it"),
    ("How good is it", "Take it on trust", "Accuracy and redaction are measured and shown"),
)

# (page, title, line, link text)
FEATURES = (
    ("transcribe", "Call transcripts", "Play a sample call and read it line by line.", "Try a sample call"),
    ("redaction", "Private by default", "Compare a transcript before and after redaction.", "See redaction"),
    ("dashboard", "Call insights", "See what customers call about and how calls end.", "Open the dashboard"),
    ("assist", "Agent assist", "Type a customer's question and get approved answers.", "Ask a question"),
    ("knowledge", "Training material", "Review draft lessons and approve the good ones.", "Review lessons"),
    ("evaluation", "Measured quality", "Check accuracy, redaction and search scores.", "See the scores"),
)

CSS = """<style>
.lp { font-family: var(--gp-font); color: var(--gp-charcoal); }
.lp-hero { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 40px; align-items: center;
  background: linear-gradient(135deg, #EAF2FF 0%, #F7FAFF 100%); border-radius: 20px; padding: 56px 48px; }
.stApp .lp-hero h1 { color: var(--gp-navy); font: 700 46px/1.1 var(--gp-font); margin: 0 0 18px; padding: 0; }
.stApp .lp p { color: var(--gp-muted-text); font: 400 18px/1.6 var(--gp-font); margin: 0 0 28px; }
.lp-btns { display: flex; flex-wrap: wrap; gap: 12px; }
.stApp .lp-btns a { border-radius: 999px; padding: 13px 28px; font: 600 16px var(--gp-font); text-decoration: none;
  border: 1px solid var(--gp-blue); color: var(--gp-blue); background: #FFFFFF; }
.stApp .lp-btns a.main { background: var(--gp-blue); color: #FFFFFF; }
.lp-demo { background: #FFFFFF; border-radius: 16px; padding: 22px; box-shadow: 0 18px 40px rgba(31,91,240,0.12);
  display: flex; flex-direction: column; gap: 14px; font-size: 15px; line-height: 1.5; }
.lp-demo b { display: block; color: var(--gp-blue); font-size: 12px; }
.lp-demo i { font-style: normal; background: #E0ECFF; color: var(--gp-blue); border-radius: 5px; padding: 1px 6px; }
.lp-demo small { color: var(--gp-muted-text); }
.stApp .lp h2 { color: var(--gp-navy); font: 700 28px var(--gp-font); text-align: center; margin: 56px 0 24px; padding: 0; }
.lp-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 18px; }
.lp-cards { grid-template-columns: repeat(3, 1fr); }
@media (max-width: 900px) { .lp-cards { grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); } }
.lp-step { text-align: center; padding: 8px; }
.lp-step q { display: block; quotes: none; background: #F1F6FF; border-radius: 10px; padding: 12px; margin-top: 12px;
  text-align: left; font-size: 14px; line-height: 1.5; color: var(--gp-navy); }
.stApp .lp-table { width: 100%; border-collapse: collapse; font-size: 15px; background: #FFFFFF; }
.stApp .lp-table th, .stApp .lp-table td { border: 0; border-bottom: 1px solid var(--gp-slate-200); padding: 14px 16px;
  text-align: left; color: var(--gp-muted-text); }
.stApp .lp-table th { color: var(--gp-charcoal); }
.stApp .lp-table .ours { background: #EAF2FF; color: var(--gp-navy); font-weight: 600; }
.lp-step em { display: inline-grid; place-items: center; width: 44px; height: 44px; border-radius: 50%;
  background: var(--gp-blue); color: #FFFFFF; font: 700 18px var(--gp-font); font-style: normal; }
.lp-step b, .lp-grid a b { display: block; font-size: 18px; margin: 12px 0 6px; color: var(--gp-charcoal); }
.lp-step span, .lp-grid a span { display: block; color: var(--gp-muted-text); font-size: 15px; line-height: 1.5; }
.stApp .lp-grid a { display: block; background: #FFFFFF; border: 1px solid var(--gp-slate-200); border-radius: 14px;
  padding: 10px 22px 22px; text-decoration: none; }
.stApp .lp-grid a:hover { border-color: var(--gp-blue); box-shadow: 0 8px 24px rgba(31,91,240,0.10); }
.lp-grid a u { display: block; margin-top: 14px; text-decoration: none; color: var(--gp-blue); font: 600 15px var(--gp-font); }
.lp-end { background: #EAF2FF; border-radius: 20px; text-align: center; padding: 40px 24px; margin-top: 56px; }
.stApp .lp-end h2 { margin: 0 0 10px; }
.lp-end .lp-btns { justify-content: center; }
.stApp .lp .lp-note { font-size: 13px; text-align: center; margin: 18px 0 0; }
</style>"""


def _page() -> str:
    steps = "".join(f"<div class='lp-step'><em>{n}</em><b>{name}</b><span>{line}</span><q>{example}</q></div>"
                    for n, name, line, example in STEPS)
    rows = "".join(f"<tr><th>{what}</th><td>{other}</td><td class='ours'>{ours}</td></tr>"
                   for what, other, ours in DIFFERENCE)
    features = "".join(f"<a href='?page={page}' target='_self'><b>{title}</b><span>{line}</span><u>{link} →</u></a>"
                       for page, title, line, link in FEATURES)
    # One line per block: a blank or indented line would make Markdown show the HTML as text.
    return "".join((
        "<div class='lp'><div class='lp-hero'><div>",
        "<h1>Turn customer calls into team learning</h1>",
        "<p>Transcripts, insights and training material from your recordings, on your own hardware. "
        "No audio goes to a public service.</p>",
        "<div class='lp-btns'><a class='main' href='?page=transcribe' target='_self'>Try a sample call</a>",
        "<a href='?page=dashboard' target='_self'>Open the dashboard</a></div></div>",
        "<div class='lp-demo'><div><b>AGENT · 00:00</b>Thank you for calling. Can I take your name?</div>",
        "<div><b>CUSTOMER · 00:05</b>It's <i>&lt;PERSON&gt;</i>. There's a charge on my bill I never ordered.</div>",
        "<div><b>AGENT · 00:14</b>I'm sorry about that. What is your account number?</div>",
        "<div><b>CUSTOMER · 00:19</b>It's <i>&lt;ACCOUNT_ID&gt;</i>.</div>",
        "<small>Example with made-up details</small></div></div>",
        f"<h2>Follow one call through</h2><div class='lp-grid'>{steps}</div>",
        "<h2>More than a transcript</h2><table class='lp-table'>",
        "<tr><th></th><th>Transcript-only tool</th><th class='ours'>This app</th></tr>",
        f"{rows}</table>",
        f"<h2>What you can do</h2><div class='lp-grid lp-cards'>{features}</div>",
        "<div class='lp-end'><h2>Hear it for yourself</h2><p>Start with one call and follow it through.</p>",
        "<div class='lp-btns'><a class='main' href='?page=transcribe' target='_self'>Try a sample call</a></div></div>",
        "<p class='lp-note'>Proof of concept, tested on synthetic calls only. The example call above is made up. "
        "Call analysis and training drafts currently come from a practice model.</p></div>",
    ))


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(_page(), unsafe_allow_html=True)
