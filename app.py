"""
MedlinePlus Healthcare RAG Assistant — Streamlit UI
Chat interface with Agentic and Non-Agentic (Vanilla) RAG modes.
No image processor.
"""

from __future__ import annotations

import re
import time
import streamlit as st

from vanilla_rag import VanillaRAG
from agentic_rag import AgenticMedlinePlusRAG

# ── Emergency / Crisis Guardrails (text-only) ────────────────────────────────

EMERGENCY_NUMBERS: dict[str, str] = {
    "Canada": "911",
    "United States": "911",
    "United Kingdom": "999",
    "Australia": "000",
    "France": "112",
    "Germany": "112",
    "India": "112",
    "Japan": "119",
    "Mexico": "911",
    "Brazil": "192",
    "South Korea": "119",
    "Philippines": "911",
}

_SUICIDE_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life",
    "self-harm", "self harm", "want to die", "don't want to live",
    "hurting myself", "cutting myself",
]

_EMERGENCY_KEYWORDS = [
    "heart attack", "can't breathe", "choking", "overdose",
    "severe bleeding", "unconscious", "seizure", "anaphylaxis",
    "stroke symptoms",
]

_SUICIDE_RE = re.compile("|".join(re.escape(k) for k in _SUICIDE_KEYWORDS), re.IGNORECASE)
_EMERGENCY_RE = re.compile("|".join(re.escape(k) for k in _EMERGENCY_KEYWORDS), re.IGNORECASE)


def detect_crisis(query: str) -> str | None:
    """Return 'suicide', 'emergency', or None."""
    if _SUICIDE_RE.search(query or ""):
        return "suicide"
    if _EMERGENCY_RE.search(query or ""):
        return "emergency"
    return None


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedlinePlus Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS (same “medical” feel as friend, simplified) ──────────────────────────
st.markdown(
    """
<style>
:root{
  --med-primary:#0C6E87;
  --med-accent:#00B4D8;
  --med-bg:#F0F7FA;
  --med-card:#FFFFFF;
  --med-text:#1A2B3C;
  --med-muted:#5A6F80;
  --med-border:#D5E5ED;
  --med-warning:#F59E0B;
  --med-danger:#EF4444;
  --med-gradient:linear-gradient(135deg,#0C6E87 0%,#00B4D8 100%);
}
.med-header{
  background:var(--med-gradient);
  border-radius:16px;
  padding:1.6rem 2rem;
  margin-bottom:1rem;
  color:white;
}
.mode-badge{
  display:inline-flex;
  align-items:center;
  gap:8px;
  padding:6px 14px;
  border-radius:999px;
  font-size:0.78rem;
  font-weight:700;
  text-transform:uppercase;
  letter-spacing:0.03em;
}
.mode-agentic{ background:rgba(16,185,129,0.14); border:1px solid rgba(16,185,129,0.30); color:#059669; }
.mode-vanilla{ background:rgba(255,255,255,0.18); border:1px solid rgba(255,255,255,0.28); color:white; }
.med-disclaimer{
  background:linear-gradient(135deg,#FFF7ED 0%,#FEF3C7 100%);
  border-left:4px solid var(--med-warning);
  border-radius:0 12px 12px 0;
  padding:0.9rem 1.1rem;
  font-size:0.82rem;
  color:#92400E;
  line-height:1.5;
  margin-top:0.75rem;
}
.info-card{
  background:white;
  border:1px solid var(--med-border);
  border-radius:12px;
  padding:1rem 1.1rem;
  margin-bottom:0.75rem;
}
.info-card h4{
  margin:0 0 0.4rem 0;
  color:var(--med-primary);
  font-size:0.9rem;
}
.info-card p{
  margin:0;
  color:var(--med-muted);
  font-size:0.8rem;
  line-height:1.5;
}
.crisis-banner{
  border-radius:12px;
  padding:1rem 1.1rem;
  margin:0.8rem 0;
  line-height:1.55;
  font-size:0.92rem;
}
.crisis-suicide{
  background:linear-gradient(135deg,#FEF3C7 0%,#FDE68A 100%);
  border-left:5px solid var(--med-warning);
  color:#78350F;
}
.crisis-emergency{
  background:linear-gradient(135deg,#FEE2E2 0%,#FECACA 100%);
  border-left:5px solid var(--med-danger);
  color:#7F1D1D;
}
</style>
""",
    unsafe_allow_html=True,
)

# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_mode" not in st.session_state:
    # IMPORTANT: default must match your radio options
    st.session_state.rag_mode = "Vanilla RAG"
if "rag_non_agentic" not in st.session_state:
    st.session_state.rag_non_agentic = None
if "rag_agentic" not in st.session_state:
    st.session_state.rag_agentic = None
if "query_count" not in st.session_state:
    st.session_state.query_count = 0
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "user_country" not in st.session_state:
    st.session_state.user_country = "Canada"


def get_rag_instance():
    """Lazily init and return selected backend."""
    if st.session_state.rag_mode == "Agentic RAG":
        if st.session_state.rag_agentic is None:
            st.session_state.rag_agentic = AgenticMedlinePlusRAG(model_name="gpt-4o-mini")
        return st.session_state.rag_agentic
    else:
        # NOTE: internal name can stay rag_non_agentic, it's fine
        if st.session_state.rag_non_agentic is None:
            st.session_state.rag_non_agentic = VanillaRAG(model_name="gpt-4o-mini")
        return st.session_state.rag_non_agentic


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
<div style="text-align:center; margin-bottom:1.2rem;">
  <div style="font-size:2.5rem;">🩺</div>
  <div style="font-weight:800; color:#0C6E87; font-size:1.05rem;">Health Assistant</div>
  <div style="color:#5A6F80; font-size:0.78rem;">Powered by MedlinePlus</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("##### Retrieval Mode")
    mode = st.radio(
        "Choose RAG mode",
        options=["Vanilla RAG", "Agentic RAG"],
        index=0 if st.session_state.rag_mode == "Vanilla RAG" else 1,
        label_visibility="collapsed",
    )

    if mode != st.session_state.rag_mode:
        st.session_state.rag_mode = mode
        st.session_state.messages = []
        st.session_state.query_count = 0
        if st.session_state.rag_agentic:
            st.session_state.rag_agentic.clear_history()
        st.rerun()

    if st.session_state.rag_mode == "Agentic RAG":
        st.markdown(
            """
<div class="info-card">
  <h4>Agentic RAG</h4>
  <p>Agent selects tools (topic/symptoms/treatment), then synthesizes a final answer.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<div class="info-card">
  <h4>Vanilla RAG</h4>
  <p>Direct retrieval from MedlinePlus + RAG synthesis.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("##### Your Country")
    st.session_state.user_country = st.selectbox(
        "Select your country",
        options=list(EMERGENCY_NUMBERS.keys()),
        index=list(EMERGENCY_NUMBERS.keys()).index(st.session_state.user_country)
        if st.session_state.user_country in EMERGENCY_NUMBERS
        else 0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("##### Session")
    st.markdown(f"- Queries this session: **{st.session_state.query_count}**")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.query_count = 0
        if st.session_state.rag_agentic:
            st.session_state.rag_agentic.clear_history()
        st.rerun()

    st.markdown(
        """
<div class="med-disclaimer">
  <strong>Medical Disclaimer</strong><br>
  This tool provides general health information sourced from MedlinePlus and is not a substitute
  for professional medical advice, diagnosis, or treatment.
</div>
""",
        unsafe_allow_html=True,
    )

# ── Main header ──────────────────────────────────────────────────────────────
is_agentic = st.session_state.rag_mode == "Agentic RAG"
badge_class = "mode-agentic" if is_agentic else "mode-vanilla"
badge_label = "Agentic" if is_agentic else "Vanilla"
badge_icon = "🤖" if is_agentic else "📄"

st.markdown(
    f"""
<div class="med-header">
  <div style="display:flex; align-items:center; justify-content:space-between; gap:12px;">
    <div>
      <div style="font-size:1.4rem; font-weight:900; margin-bottom:2px;">MedlinePlus Health Assistant</div>
      <div style="opacity:0.9; font-size:0.92rem;">Evidence-based health info at your fingertips</div>
    </div>
    <div class="mode-badge {badge_class}">{badge_icon} {badge_label} RAG</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Welcome suggestions (only when empty chat) ───────────────────────────────
if not st.session_state.messages:
    st.markdown(
        "<div style='text-align:center; color:#5A6F80; margin:1rem 0 0.5rem 0;'>Ask a health-related question to get started</div>",
        unsafe_allow_html=True,
    )

    suggestions = [
        ("💊", "Medications & Treatments", "What are common treatments for type 2 diabetes?"),
        ("🫀", "Conditions & Risk Factors", "Tell me about hypertension and its risk factors"),
        ("🩻", "Symptoms", "What could cause persistent chest pain?"),
        ("🏥", "Prevention", "How can I lower cholesterol naturally?"),
    ]

    col1, col2 = st.columns(2)
    for idx, (icon, title, q) in enumerate(suggestions):
        with (col1 if idx % 2 == 0 else col2):
            if st.button(f"{icon} **{title}**\n\n{q}", key=f"sugg_{idx}", use_container_width=True):
                st.session_state.pending_query = q
                st.rerun()

# ── Chat history ─────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🩺"):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask a health question")

if st.session_state.pending_query:
    prompt = st.session_state.pending_query
    st.session_state.pending_query = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    crisis_type = detect_crisis(prompt)
    if crisis_type == "suicide":
        st.markdown(
            """
<div class="crisis-banner crisis-suicide">
  <strong> Urgent Support</strong>
  If you’re in danger right now or might hurt yourself, please call your local emergency number
  and tell a trusted adult immediately.
</div>
""",
            unsafe_allow_html=True,
        )
    elif crisis_type == "emergency":
        emergency_num = EMERGENCY_NUMBERS.get(st.session_state.user_country, "911")
        st.markdown(
            f"""
<div class="crisis-banner crisis-emergency">
  <strong>🚨 Medical Emergency</strong>
  If this is a medical emergency, call <strong>{emergency_num}</strong> immediately.
</div>
""",
            unsafe_allow_html=True,
        )

    with st.chat_message("assistant", avatar="🩺"):
        try:
            rag = get_rag_instance()
            with st.spinner(
                "Agent is reasoning and searching MedlinePlus..." if is_agentic
                else "Searching MedlinePlus and generating response..."
            ):
                start = time.time()
                response = rag.query(prompt)
                elapsed = time.time() - start

            st.markdown(response)
            st.caption(f"Response generated in {elapsed:.1f}s via **{st.session_state.rag_mode}**")

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.query_count += 1

            with st.expander("Raw Content Retrieved from MedlinePlus"):
                debug = getattr(rag, "last_retrieval_debug", [])
                if not debug:
                    st.info("No content was retrieved from MedlinePlus.")
                elif is_agentic:
                    for i, item in enumerate(debug):
                        if item.get("type") == "tool_call":
                            st.markdown(f"**Tool Call:** `{item.get('tool','')}`")
                            st.code(str(item.get("args", {})), language="json")
                        elif item.get("type") == "tool_result":
                            st.markdown(f"**Tool Result from** `{item.get('tool','')}`:")
                            st.code(item.get("content", ""), language="text")
                        if i < len(debug) - 1:
                            st.divider()
                else:
                    for i, page in enumerate(debug):
                        st.markdown(f"**Page {i+1}: {page.get('title','Unknown')}**")
                        st.caption(page.get("url", ""))
                        st.code(page.get("content", ""), language="text")
                        if i < len(debug) - 1:
                            st.divider()

        except Exception as e:
            error_msg = f"An error occurred: {str(e)}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})