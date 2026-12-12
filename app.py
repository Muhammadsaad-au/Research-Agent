"""
Streamlit UI for the Autonomous Research Analyst Agent.
"""

import streamlit as st
import time
from graph.pipeline import run_pipeline_streaming, ResearchState

# Page configuration
st.set_page_config(
    page_title="Research Analyst Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS
st.markdown("""
<style>
.agent-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: bold;
    margin-right: 6px;
}
.badge-planner { background-color: #7c3aed; color: white; }
.badge-searcher { background-color: #0d9488; color: white; }
.badge-reader { background-color: #2563eb; color: white; }
.badge-critic { background-color: #dc2626; color: white; }
.badge-synthesizer { background-color: #16a34a; color: white; }
.badge-system { background-color: #6b7280; color: white; }

.trace-entry {
    padding: 6px 10px;
    margin: 4px 0;
    background-color: #f8fafc;
    border-left: 3px solid #e2e8f0;
    border-radius: 0 4px 4px 0;
    font-size: 0.85rem;
    font-family: monospace;
}
.metadata-box {
    background: #f1f5f9;
    border-radius: 8px;
    padding: 12px;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────────────────────────
if "final_state" not in st.session_state:
    st.session_state.final_state = None
if "running" not in st.session_state:
    st.session_state.running = False
if "current_agent" not in st.session_state:
    st.session_state.current_agent = ""


def get_agent_from_trace(trace_entry: str) -> str:
    """Extract agent name from trace entry prefix."""
    entry_lower = trace_entry.lower()
    for agent in ["planner", "searcher", "reader", "critic", "synthesizer"]:
        if entry_lower.startswith(agent + ":"):
            return agent
    return "system"


def render_trace_entry(entry: str) -> str:
    """Render a trace entry with a colored badge."""
    agent = get_agent_from_trace(entry)
    badge_class = f"badge-{agent}"
    # Remove agent prefix from display text
    if ":" in entry:
        agent_label, rest = entry.split(":", 1)
        text = rest.strip()
    else:
        agent_label = agent
        text = entry

    return (
        f'<div class="trace-entry">'
        f'<span class="agent-badge {badge_class}">{agent_label.upper()}</span>'
        f'{text}'
        f'</div>'
    )


# ── Header ────────────────────────────────────────────────────────────────────
st.title("🔬 Autonomous Research Analyst Agent")
st.markdown("*Multi-agent AI pipeline powered by Claude + LangGraph + ChromaDB*")
st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────
query = st.text_area(
    "Research Query",
    placeholder="e.g. What are the latest advances in protein structure prediction using deep learning?",
    height=100,
    key="query_input",
)

run_button = st.button(
    "🚀 Run Research Agent",
    type="primary",
    disabled=st.session_state.running,
    use_container_width=False,
)

st.divider()

# ── Main content columns ──────────────────────────────────────────────────────
col_report, col_trace = st.columns([3, 2])

with col_report:
    st.subheader("📄 Research Report")
    report_placeholder = st.empty()

with col_trace:
    st.subheader("🧠 Live Reasoning Trace")
    trace_placeholder = st.empty()
    status_placeholder = st.empty()

# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_button and query.strip():
    st.session_state.running = True
    st.session_state.final_state = None

    current_trace = []
    current_state = {}

    agent_order = ["planner", "searcher", "reader", "critic", "synthesizer"]

    with st.spinner("Initializing research pipeline..."):
        time.sleep(0.5)

    try:
        for event in run_pipeline_streaming(query.strip()):
            # event is a dict: {node_name: state_update}
            for node_name, state_update in event.items():
                st.session_state.current_agent = node_name
                current_state.update(state_update)

                # Update trace
                new_trace = current_state.get("reasoning_trace", [])
                if new_trace:
                    current_trace = new_trace

                # Render live trace
                with col_trace:
                    trace_html = "".join(render_trace_entry(e) for e in current_trace)
                    trace_placeholder.markdown(
                        f'<div>{trace_html}</div>',
                        unsafe_allow_html=True,
                    )
                    status_placeholder.info(f"⚙️ Running: **{node_name.upper()}**")

                # Show partial report if available
                if current_state.get("report"):
                    with col_report:
                        report_placeholder.markdown(current_state["report"])

        # Final state
        st.session_state.final_state = current_state
        st.session_state.running = False

        with col_trace:
            status_placeholder.success("✅ Pipeline complete!")

    except Exception as e:
        st.session_state.running = False
        st.error(f"Pipeline error: {e}")
        st.exception(e)

elif run_button and not query.strip():
    st.warning("Please enter a research query first.")

# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.final_state:
    state = st.session_state.final_state

    report = state.get("report", "")
    papers = state.get("papers", [])
    critique = state.get("critique", {})
    iterations = state.get("search_iterations", 0)
    trace = state.get("reasoning_trace", [])
    total_chunks = state.get("_total_chunks", 0)

    # Render report
    with col_report:
        if report:
            report_placeholder.markdown(report)
        else:
            report_placeholder.info("No report generated yet.")

        # Download button
        if report:
            st.download_button(
                label="⬇️ Download Report (.md)",
                data=report,
                file_name="research_report.md",
                mime="text/markdown",
            )

        # Metadata
        st.divider()
        st.subheader("📊 Run Metadata")
        meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
        with meta_col1:
            st.metric("Papers Found", len(papers))
        with meta_col2:
            st.metric("Chunks Stored", total_chunks)
        with meta_col3:
            st.metric("Search Iterations", iterations)
        with meta_col4:
            conf = critique.get("confidence_score", 0)
            st.metric("Confidence Score", f"{conf:.2f}")

    # Render full trace
    with col_trace:
        if trace:
            trace_html = "".join(render_trace_entry(e) for e in trace)
            trace_placeholder.markdown(
                f'<div>{trace_html}</div>',
                unsafe_allow_html=True,
            )

        # Show critique details
        if critique:
            st.divider()
            st.subheader("🔍 Critique Details")
            gaps = critique.get("gaps", [])
            contradictions = critique.get("contradictions", [])

            if gaps:
                st.markdown("**Identified Gaps:**")
                for g in gaps:
                    st.markdown(f"- {g}")

            if contradictions:
                st.markdown("**Contradictions:**")
                for c in contradictions:
                    st.markdown(f"- {c}")

# ── Empty state ───────────────────────────────────────────────────────────────
elif not st.session_state.running:
    with col_report:
        report_placeholder.markdown("""
> 💡 **Enter a research query above and click "Run Research Agent" to get started.**
> 
> The agent will:
> 1. 🎯 **Plan** — decompose your query into focused sub-questions
> 2. 🔍 **Search** — find papers on ArXiv and Semantic Scholar  
> 3. 📖 **Read** — extract and index paper content
> 4. 🧐 **Critique** — evaluate coverage and identify gaps
> 5. ✍️ **Synthesize** — generate a comprehensive research report
""")

    with col_trace:
        trace_placeholder.markdown("*Reasoning trace will appear here...*")
