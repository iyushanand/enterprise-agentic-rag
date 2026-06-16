# Enterprise Agentic RAG Knowledge Assistant

An advanced, full-stack **Enterprise Agentic RAG Knowledge Assistant** that leverages a multi-agent AI crew to retrieve, reason over, and act on corporate policies (unstructured document store) and support ticket registries (structured relational store) in tandem.

This system replaces standard single-shot RAG pipelines with dynamic, tool-calling agents that decompose user queries, run targeted database searches, extract document clauses, check alignments, and construct grounded responses with confidence scores.

## 🏗️ System Architecture

```
                                  +------------------+
                                  |   Streamlit UI   |
                                  +--------+---------+
                                           |
                                   (JSON via HTTP)
                                           |
                                  +--------v---------+
                                  |   FastAPI App    |
                                  +--------+---------+
                                           |
                                           v
                                   +---------------+
                                   | CrewAI Engine |
                                   +-------+-------+
                                           |
                +--------------------------+--------------------------+
                |                          |                          |
                v                          v                          v
      +-------------------+      +-------------------+      +-------------------+
      |   Retriever Agent |      |     SQL Agent     |      |    Report Agent   |
      +---------+---------+      +---------+---------+      +---------+---------+
                |                          |                          |
        (Vector Search)               (SQL Query)              (Create Report)
                |                          |                          |
                v                          v                          v
      +-------------------+      +-------------------+      +-------------------+
      |   Pinecone Index  |      |   SQLite Database |      |  Markdown Logger  |
      |        OR         |      | (Support Tickets) |      |   (logs/run.jl)   |
      | SQLite BM25 Fallback     +-------------------+      +-------------------+
      +-------------------+
```

---

## 🤖 Multi-Agent Orchestration & Roles

The system uses **CrewAI** to orchestrate four specialized agents working in sequence:

1. **Lead Systems Planner**: Analyzes user questions and designs a lookup blueprint. It breaks down which policies need vector searching and which support records need SQLite SQL execution.
2. **Document Retrieval Specialist**: Calls the custom `Vector Search Tool` (Pinecone semantic query + local SQLite BM25, merged via Reciprocal Rank Fusion) to extract grounded policy guides.
3. **Ticketing System Auditor**: Writes and executes read-only SQL queries on the SQLite tickets table using the `SQL Query Tool` to locate relevant ticket statuses, priorities, owners, and summaries.
4. **Senior Technical Analyst**: Synthesizes facts, reconciles ticket details with document policies (flags deviations), generates a structured audit report using the `Create Report Tool`, and validates output against a custom Pydantic schema (`QueryResponse`).

---

## 🛠️ Tech Stack
- **Orchestration**: CrewAI
- **Language Model**: OpenAI (GPT-4o-mini)
- **Vector DB**: Pinecone Serverless
- **Embeddings**: OpenAI `text-embedding-3-small` (default) or Hugging Face `all-MiniLM-L6-v2` (local fallback)
- **Relational DB**: SQLite
- **Backend API**: FastAPI
- **Frontend Dashboard**: Streamlit
- **Validation**: Pydantic v2
- **Hybrid Retrieval**: BM25 (via `rank-bm25`) & Cosine Similarity

---

## 📂 Project Directory Structure

```
enterprise-agentic-rag/
├── app/
│   ├── agents/           # CrewAI Agent & Task definitions
│   │   └── crew.py
│   ├── api/              # FastAPI application & endpoints
│   │   └── main.py
│   ├── ingestion/        # Document loaders, chunking, and index updates
│   │   └── pipeline.py
│   ├── retrieval/        # Hybrid search RRF algorithm (Pinecone + BM25)
│   │   └── hybrid_search.py
│   ├── schemas/          # Pydantic models for validated API output
│   │   └── models.py
│   ├── tools/            # Custom CrewAI BaseTool interfaces
│   │   ├── vector_search_tool.py
│   │   ├── sql_tool.py
│   │   └── report_tool.py
│   ├── observability/    # JSONL logging & LangSmith hooks
│   │   └── tracer.py
│   ├── config.py         # App configurations loading settings from .env
│   └── db.py             # SQLite schemas, support tickets seed (20 tickets)
├── data/                 # Seed policies, database storage, and uploads
├── frontend/             # Streamlit application code
│   └── app.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Getting Started

### 1. Installation & Environment Setup

Ensure you are using **Python 3.11+** (Python 3.13.3 tested).

```bash
# Clone or navigate to the directory
cd enterprise-agentic-rag

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration (`.env`)

Create a `.env` file in the root directory and add your keys (use `.env.example` as a reference):

```env
# OpenAI Configurations
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL_NAME=gpt-4o-mini

# Pinecone Configurations
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=enterprise-rag-index
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# Embeddings Selection ("openai" or "huggingface")
EMBEDDING_PROVIDER=openai

# Observability (Optional)
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=enterprise-agentic-rag

# Relational DB
SQLITE_DB_PATH=data/ticketing.db
```

### 3. Run the Backend API

Start the FastAPI application. On startup, it automatically seeds the database with 20 mock tickets at `data/ticketing.db`.

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Run the Streamlit UI

In a separate terminal, run the frontend client:

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` to access the interactive dashboard.

---

## ⚡ Mock Data & Supported Scenarios

The SQLite database is pre-seeded with **20 tickets** detailing engineering issues (SSO login failures, VPN dropouts, database CPU spikes, API limits, certificate expiries, pod crashes).

### Seeded Documents (in `/data`):
1. [vpn_policy.txt](file:///C:/Users/KIIT/.gemini/antigravity/scratch/enterprise-agentic-rag/data/vpn_policy.txt): Specifies that Cisco AnyConnect disconnections on Mac OS every 15 minutes require modifying Azure KEEP-ALIVE values, owned by network lead **Sarah Connor**.
2. [sso_policy.txt](file:///C:/Users/KIIT/.gemini/antigravity/scratch/enterprise-agentic-rag/data/sso_policy.txt): Documents Azure Active Directory error code `50021` in region `EU-West` needing delta sync, owned by security lead **John Doe**.
3. [k8s_guide.txt](file:///C:/Users/KIIT/.gemini/antigravity/scratch/enterprise-agentic-rag/data/k8s_guide.txt): Instructs that a `billing-service` crash with Redis connection refused is solved by correcting Helm variables, owned by DevOps **David Webb**.

### Try These Queries:
- **SSO Issues**: *"Find details about SSO login failures in Germany or Europe. Do they violate our Active Directory support terms?"*
- **Mac VPN**: *"Audit open high-priority tickets. Do we have standard guidelines in place for VPN disconnect issues on Mac?"*
- **K8s crash**: *"Audit any tickets about Kubernetes. Is there a resolution runbook for the failing service, and who owns it?"*

---

## 🔍 Local Tracing Logs

All execution steps, input arguments, outputs, and execution latencies are written as JSON lines to [logs/run.jsonl](file:///C:/Users/KIIT/.gemini/antigravity/scratch/enterprise-agentic-rag/logs/run.jsonl). The Streamlit frontend parses and renders these logs dynamically at the bottom of the dashboard, allowing you to trace each agent's execution path.
