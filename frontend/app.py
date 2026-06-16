import streamlit as st
import httpx
import json
import time
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Enterprise Agentic RAG Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

import os

# API endpoint configuration (resolves from Streamlit Secrets or Environment, fallback to localhost)
default_api_url = os.getenv("BACKEND_API_URL")
if not default_api_url:
    try:
        default_api_url = st.secrets.get("BACKEND_API_URL")
    except Exception:
        pass
if not default_api_url:
    default_api_url = "http://127.0.0.1:8000"

API_URL = st.sidebar.text_input("Backend API URL", value=default_api_url)

# Custom CSS for Premium Design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Global Styling */
    html, body, [data-testid="stAppViewContainer"], .main {
        font-family: 'Outfit', sans-serif;
        background-color: #0f1017 !important;
        color: #e2e8f0;
    }
    
    /* Titles and Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    .gradient-text {
        background: linear-gradient(135deg, #a78bfa 0%, #6366f1 50%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.2);
    }
    
    /* Metrics and Gauges */
    .metric-container {
        display: flex;
        align-items: center;
        gap: 15px;
    }
    .confidence-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 9999px;
        display: inline-block;
    }
    
    /* System Logs Terminal */
    .terminal-container {
        background-color: #0d0e15;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        max-height: 400px;
        overflow-y: auto;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.8);
    }
    .log-line {
        margin-bottom: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.02);
        padding-bottom: 6px;
    }
    .log-timestamp { color: #6b7280; margin-right: 8px; }
    .log-agent { color: #f472b6; font-weight: bold; margin-right: 8px; }
    .log-tool { color: #60a5fa; font-weight: 500; margin-right: 8px; }
    .log-details { color: #9ca3af; margin-top: 4px; padding-left: 16px; white-space: pre-wrap; }
    
    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #11131e !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Badges */
    .source-badge {
        background-color: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.3);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        display: inline-block;
        margin-right: 8px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# System Health Check helper
def get_system_status():
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{API_URL}/health")
            if r.status_code == 200:
                return r.json()
    except Exception:
        pass
    return None

# Sidebar status
status = get_system_status()

st.sidebar.markdown("### 🛠️ System Status")
if status:
    st.sidebar.markdown(f"🟢 **Backend API**: Online")
    
    openai_status = "🟢 Connected" if status["openai_configured"] else "🔴 Configured to HF/Fallback"
    st.sidebar.markdown(f"🔑 **LLM Engine**: {openai_status}")
    
    pinecone_status = "🟢 Connected" if status["pinecone_configured"] else "🔴 Disconnected"
    st.sidebar.markdown(f"💾 **Vector DB (Pinecone)**: {pinecone_status}")
    
    sqlite_status = "🟢 Active" if status["database_connected"] else "🔴 Inactive"
    st.sidebar.markdown(f"🗃️ **Ticketing System**: {sqlite_status}")
else:
    st.sidebar.markdown("🔴 **Backend API**: Offline")
    st.sidebar.warning("Uvicorn backend not detected. Please run the FastAPI server at: `uvicorn app.api.main:app --reload`")

# File Upload Widget in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 📤 Ingest Documents")
st.sidebar.markdown("Add PDFs or text files to the semantic knowledge base.")
uploaded_file = st.sidebar.file_uploader("Choose a document", type=["pdf", "txt", "md"])

if uploaded_file is not None:
    if st.sidebar.button("Process Document", use_container_width=True):
        with st.spinner("Uploading and indexing..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                with httpx.Client(timeout=60.0) as client:
                    r = client.post(f"{API_URL}/ingest", files=files)
                    if r.status_code == 200:
                        res = r.json()
                        st.sidebar.success(f"Successfully ingested {res['document_name']} into {res['chunks_count']} chunks!")
                        st.balloons()
                    else:
                        st.sidebar.error(f"Ingestion failed: {r.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.sidebar.error(f"Error connecting to API: {e}")

# Sidebar logging commands
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Local Tracing")
if st.sidebar.button("Clear Agent Tracing Logs", use_container_width=True):
    try:
        with httpx.Client() as client:
            client.post(f"{API_URL}/logs/clear")
            st.sidebar.success("Logs cleared!")
            time.sleep(1)
            st.rerun()
    except Exception as e:
        st.sidebar.error(f"Connection failure: {e}")

# Main Layout
st.markdown('<div class="gradient-text">Enterprise Agentic RAG Assistant</div>', unsafe_allow_html=True)
st.markdown("##### Multi-Agent Knowledge Engine bridging document policies and support databases.")
st.markdown("---")

# Quick Prompts / Examples
st.markdown("### 💡 Recommended Inquiries")
col1, col2, col3 = st.columns(3)

example_1 = "Find details about SSO login failures in Germany or Europe. Do they violate our active directory support terms?"
example_2 = "Audit open high-priority tickets. Do we have standard guidelines in place for VPN disconnect issues on Mac?"
example_3 = "Identify all critical priority issues. Which documents describe procedures for Kubernetes deployments and pod crashes?"

with col1:
    if st.button("Azure AD & AD Support Terms", help="Click to paste query"):
        st.session_state["query_input"] = example_1
with col2:
    if st.button("Mac VPN & Support Policies", help="Click to paste query"):
        st.session_state["query_input"] = example_2
with col3:
    if st.button("K8s CrashLoopBackOff Procedures", help="Click to paste query"):
        st.session_state["query_input"] = example_3

st.markdown("<br>", unsafe_allow_html=True)

# Query Input
query_val = st.session_state.get("query_input", "")
user_query = st.text_area("Ask the Agentic RAG system a question:", value=query_val, height=100, placeholder="E.g., Which engineer handles SSL cert renewals and what are the steps outlined in our certificate rotation policy?")

# Clear query state after rendering
if "query_input" in st.session_state:
    del st.session_state["query_input"]

if st.button("Submit Inquiry to AI Crew", type="primary", use_container_width=True):
    if not user_query.strip():
        st.warning("Please enter a valid question.")
    elif not status:
        st.error("Cannot query: backend server is offline.")
    else:
        # Create progress placeholders
        progress_text = st.empty()
        progress_bar = st.progress(0)
        
        stages = [
            ("Planning execution strategy...", 15),
            ("Retrieving document policies from Pinecone...", 35),
            ("Running SQL queries on support ticket database...", 60),
            ("Analyzing context and reconciling discrepancies...", 85),
            ("Formulating response and verifying structure...", 98)
        ]
        
        # Async request trigger or simple animation before making request
        # We start the backend request
        try:
            # Spinner status animation
            progress_text.markdown("⏳ **System Planner initiating the crew...**")
            progress_bar.progress(5)
            
            with httpx.Client(timeout=180.0) as client:
                # Mock step progress increments in background thread style
                # In real apps, we just poll, here we run a quick animation then await the response
                start_time = time.time()
                
                # Fetch payload
                response_future = client.post(f"{API_URL}/query", json={"query": user_query})
                
                # Update visual progress
                for txt, val in stages:
                    progress_text.markdown(f"🔄 **{txt}**")
                    progress_bar.progress(val)
                    time.sleep(0.4)
                
                if response_future.status_code == 200:
                    result = response_future.json()
                    progress_bar.empty()
                    progress_text.empty()
                    
                    st.success("Query resolved! Review findings below.")
                    
                    # 1. Main Answer Card
                    st.markdown(f"""
                    <div class="glass-card">
                        <h3>🤖 Synthesized Agent Answer</h3>
                        <p style="font-size: 1.15rem; line-height: 1.6; color: #f1f5f9;">
                            {result['answer']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # 2. Side-by-Side Metadata Cards
                    col_left, col_right = st.columns([1, 1])
                    
                    with col_left:
                        # Confidence Score Card
                        conf = result['confidence']
                        if conf >= 0.8:
                            badge_color = "rgba(16, 185, 129, 0.2)"
                            text_color = "#34d399"
                        elif conf >= 0.5:
                            badge_color = "rgba(245, 158, 11, 0.2)"
                            text_color = "#fbbf24"
                        else:
                            badge_color = "rgba(239, 68, 68, 0.2)"
                            text_color = "#f87171"
                            
                        st.markdown(f"""
                        <div class="glass-card">
                            <h3>🎯 Alignment Metrics</h3>
                            <div class="metric-container">
                                <span>Grounded Confidence:</span>
                                <div class="confidence-badge" style="background-color: {badge_color}; color: {text_color};">
                                    {conf * 100:.1f}%
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Sources Citations
                        sources_html = "".join([f'<span class="source-badge">📄 {src}</span>' for src in result['sources']])
                        st.markdown(f"""
                        <div class="glass-card">
                            <h3>📚 Source Citations</h3>
                            <div>{sources_html if result['sources'] else "No explicit sources cited."}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with col_right:
                        # Action Recommendations Card
                        action_rec = result.get('suggested_action')
                        st.markdown(f"""
                        <div class="glass-card">
                            <h3>⚡ Suggested Remediation Action</h3>
                            <p style="color: #fbbf24; font-weight: 500; font-size: 1.05rem;">
                                {action_rec if action_rec else "No specific action plan suggested by agents."}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    progress_bar.empty()
                    progress_text.empty()
                    st.error(f"Inquiry resolution failed: {response_future.json().get('detail', 'Unknown server error')}")
        except Exception as e:
            progress_bar.empty()
            progress_text.empty()
            st.error(f"Network error querying API: {e}")

# Live Observability Tracing Section
st.markdown("---")
st.markdown("### 🕵️ Live Multi-Agent Execution Logs")
st.markdown("Inspect trace logs showing Planner, Retriever, SQL Auditor and Analyst step details, inputs, outputs, and latencies.")

# Refresh logs button
if st.button("Refresh Tracing Dashboard"):
    st.rerun()

try:
    with httpx.Client() as client:
        r = client.get(f"{API_URL}/logs")
        if r.status_code == 200:
            logs = r.json()
            if not logs:
                st.info("No agent tasks have been logged yet. Submit a query to see the crew execute.")
            else:
                for idx, log in enumerate(reversed(logs)):
                    if idx > 0:
                        st.markdown('<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.05); margin: 25px 0;">', unsafe_allow_html=True)
                        
                    # Clean layout columns
                    col_time, col_agent, col_tool, col_lat = st.columns([1.5, 2.0, 2.5, 1.0])
                    with col_time:
                        st.caption(f"🕒 {log['timestamp']}")
                    with col_agent:
                        st.markdown(f"👤 <span style='color: #f472b6; font-weight: bold;'>@{log['agent']}</span>", unsafe_allow_html=True)
                    with col_tool:
                        st.markdown(f"🛠️ <span style='color: #60a5fa; font-weight: 500;'>{log['tool']}</span>", unsafe_allow_html=True)
                    with col_lat:
                        st.markdown(f"⚡ <span style='color: #10b981;'>{log['latency_sec']}s</span>", unsafe_allow_html=True)
                    
                    # Display Input Parameters
                    st.caption("**Input Parameters:**")
                    st.code(json.dumps(log['inputs'], indent=2), language="json")
                    
                    # Display Execution Result Preview
                    st.caption("**Execution Result Preview:**")
                    st.code(log['output_preview'], language="markdown")
        else:
            st.error("Failed to read tracing logs from API.")
except Exception as e:
    st.error(f"Could not connect to API for logs: {e}")
