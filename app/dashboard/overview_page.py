"""The Overview (home) page: the problem, the four steps, who uses them and what is real so far.

Static text only, so it works without any database or model. Update the figures when they are measured again.
"""
import streamlit as st

# (name, one line, state, detail)
STEPS = (
    ("1. Transcribe", "A recording becomes text with speakers and times.", "Real model tested",
     "VibeVoice-ASR on the company DGX Spark transcribed 11 of 12 synthetic test calls. "
     "The Transcribe page uses a practice (mock) model unless it is connected to the Spark."),
    ("2. Redact", "Personal details are removed from the text.", "Tested on synthetic calls",
     "On the synthetic test scripts all 114 planted details were removed, 113 with the right label. "
     "Misses found on 11 transcripts from the speech model were fixed. New recordings still need checking."),
    ("3. Analyse", "Each call gets a scenario, problem, severity, outcome and sentiment.", "Text model not chosen",
     "The dashboard figures come from synthetic text calls. No real text model is connected yet, "
     "and analysis accuracy is not measured."),
    ("4. Coach", "Recurring problems become training material and agent help.", "Drafts only",
     "Knowledge items were drafted with a mock text model. Agent assist shows only items a reviewer approved."),
)

USERS = (
    ("Team lead", "Sees what customers call about and approves training items.", "Dashboard, Knowledge"),
    ("Support agent", "Types a customer's question and gets an approved answer.", "Agent assist"),
    ("Trainer", "Builds exercises from recurring problems.", "Knowledge, Agent assist"),
)

FLOW = """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#E0ECFF", color="#1F5BF0", fontname="Segoe UI", fontsize=11];
  edge [color="#94A3B8"];
  "Call recordings" -> "Transcribe" -> "Redact" -> "Analyse" -> "Database";
  "Database" -> "Dashboard and Chat";
  "Database" -> "Knowledge (reviewed)" -> "Agent assist";
}
"""


CSS = """<style>
.ov-hero { background: #EAF2FF; border: 1px solid var(--gp-secondary); border-radius: 12px;
  padding: 48px 44px; margin: 0 0 20px; color: var(--gp-charcoal); font-family: var(--gp-font); }
.stApp .ov-hero h1 { color: var(--gp-navy); font: 700 40px/1.15 var(--gp-font); margin: 0 0 14px; padding: 0; max-width: 760px; }
.stApp .ov-hero p { color: var(--gp-muted-text); font: 400 18px/1.6 var(--gp-font); max-width: 640px; margin: 0 0 26px; }
.ov-btns { display: flex; flex-wrap: wrap; gap: 12px; }
.stApp .ov-btns a { border-radius: 8px; padding: 11px 22px; font: 600 15px var(--gp-font); text-decoration: none;
  border: 1px solid var(--gp-blue); color: var(--gp-blue); background: #FFFFFF; }
.stApp .ov-btns a.main { background: var(--gp-blue); color: #FFFFFF; }
.ov-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 12px 0 36px;
  font-family: var(--gp-font); }
.ov-card { border: 1px solid var(--gp-slate-200); border-radius: 12px; padding: 20px; background: #FFFFFF;
  box-shadow: 0 4px 12px rgba(15,23,42,0.05); display: flex; flex-direction: column; gap: 10px; }
.ov-card b { color: var(--gp-charcoal); font-size: 17px; }
.ov-card span { color: var(--gp-muted-text); font-size: 15px; line-height: 1.5; }
.ov-card .tag { align-self: flex-start; background: var(--gp-muted); color: var(--gp-blue); border-radius: 999px;
  padding: 3px 12px; font: 600 12px var(--gp-font); }
.ov-card summary { color: var(--gp-blue); font-size: 14px; cursor: pointer; }
.ov-card details span { display: block; margin-top: 8px; font-size: 14px; }
.ov-stat strong { color: var(--gp-blue); font-size: 34px; line-height: 1.1; }
</style>"""

HERO = """<div class="ov-hero">
<h1>Turn customer calls into team learning</h1>
<p>Teams record many calls but can listen to only a few. This proof of concept turns recordings into transcripts,
insights and training material, without sending audio to a public service.</p>
<div class="ov-btns"><a class="main" href="?page=dashboard" target="_self">Open the dashboard</a>
<a href="?page=redaction" target="_self">See a real transcript</a>
<a href="?page=assist" target="_self">Try agent assist</a></div>
</div>"""


def _heading(text: str) -> None:
    st.markdown(f"<div class='gp-h3'>{text}</div>", unsafe_allow_html=True)


def _grid(cards: list[str]) -> None:
    st.markdown(f"<div class='ov-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(HERO, unsafe_allow_html=True)

    _heading("How it works")
    _grid([f"<div class='ov-card'><b>{name}</b><span>{line}</span><span class='tag'>{state}</span>"
           f"<details><summary>Details</summary><span>{detail}</span></details></div>"
           for name, line, state, detail in STEPS])

    _heading("Measured so far")
    _grid([f"<div class='ov-card ov-stat'><strong>{value}</strong><span>{label}</span></div>"
           for value, label in (("11 of 12", "synthetic test calls transcribed on the DGX Spark"),
                                ("4.1%", "average word error rate on 11 scored calls, silence markers left out"),
                                ("114 of 114", "planted personal details removed from the test scripts"))])

    _heading("Who uses it")
    _grid([f"<div class='ov-card'><b>{who}</b><span>{what}</span><span class='tag'>{where}</span></div>"
           for who, what, where in USERS])

    _heading("Not done yet")
    st.markdown("""
- Check redaction on transcripts it was not tuned on.
- Choose a real text model for analysis, training drafts and chat.
- Test on real customer recordings, only after written compliance approval.
- Fetch recordings automatically from SharePoint.
- Get a reliable slot on the shared Spark: the speech model needs about 36 GB of its memory.
""")

    with st.expander("Architecture"):
        st.graphviz_chart(FLOW)
    st.caption("Figures as of 27 December 2026, on synthetic calls.")
