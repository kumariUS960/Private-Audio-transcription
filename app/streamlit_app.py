"""Demo UI: upload audio, add hotwords, watch the transcript stream in by speaker.

Styled to the GenAI Protos brand guidelines (theme in .streamlit/config.toml,
extra styles in app/brand.css, logo in app/assets/).

Run from the repo root:  streamlit run app/streamlit_app.py
"""
import base64
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"
sys.path.insert(0, str(APP_DIR))
import transcribe_page  # noqa: E402


def logo_data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


st.set_page_config(page_title="Private Audio Transcription | GenAI Protos",
                   page_icon=str(ASSETS / "favicon.png"), layout="wide")
st.markdown(f"<style>{(APP_DIR / 'brand.css').read_text()}</style>", unsafe_allow_html=True)

# ---- top bar ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="gp-nav">
      <img src="{logo_data_uri('genai_protos_logo.png')}" alt="genai protos">
      <span class="gp-pill"><span class="dot"></span>Private by design</span>
    </div>
    """,
    unsafe_allow_html=True,
)

transcribe_page.render()

st.markdown("<div class='gp-foot'>GenAI Protos · R&amp;D prototype. "
            "Get started with AI. Experiment fast. Invest with clarity.</div>",
            unsafe_allow_html=True)
