# Enterprise Grounded RAG Tech-Support AI Agent

![CI](https://github.com/asuser11/enterprise-grounded-rag-support-agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Gemini API](https://img.shields.io/badge/Google-GenAI%20SDK-4285F4?logo=google&logoColor=white)

A clean, production-minded Python **Technical Support AI Agent** combining a **cached Retrieval-Augmented Generation (RAG)** pipeline with **explicit, traceable tool calling**, **human-in-the-loop ticket drafting**, **prompt-injection guardrails**, and **automated offline + live evaluation**.

---

## Architecture

```mermaid
flowchart LR
    U["User Query"] --> V["Input Validation (empty / length guard)"]
    V --> A["SupportAgent Loop (max_steps, latency, citations)"]
    A --> T1["search_knowledge_base (RAG + min_score gate)"]
    A --> T2["calculate_battery_backup (range-validated math)"]
    A --> T3["draft_support_ticket (human-in-the-loop draft)"]
    T1 --> R["SHA-256 Cached Embeddings (.txt / .md / .pdf)"]
    R --> A
    A --> O["Structured JSON Output (answer, citations, tools_used, latency_ms)"]
```

## Key Features
- **Grounded RAG (`rag_engine.py`):** Loads `.txt`, `.md`, and `.pdf` manuals, splits text into overlapping chunks with stable `chunk_id` citations, L2-normalizes embeddings, applies **confidence thresholding (`RAG_MIN_SCORE`)** to prevent hallucinations, and caches embeddings locally via **SHA-256 fingerprints** (`.rag_cache/`).
- **Explicit Tool-Calling Loop (`agent.py`):** Disables hidden auto-execution so every tool call is logged step-by-step with arguments, status, citations, and latency (`latency_ms`).
- **Safety & Reliability:** Rejects empty/oversized inputs, validates numeric bounds (`efficiency ∈ (0, 1.0]`), instructs the model to treat retrieved snippets as untrusted data (prompt-injection defense), and drafts escalation tickets without auto-submitting.
- **Dual Testing:** Offline unit tests (`tests/test_offline.py` — run automatically in GitHub Actions with no API key) plus a live end-to-end evaluation harness (`eval_tests.py`).

## Exposed Tools
| Tool | Purpose | Safety / Validation |
| :--- | :--- | :--- |
| `search_knowledge_base(query)` | Retrieves top-k manual chunks with cosine confidence gating | Returns `no_match` below `RAG_MIN_SCORE`; non-empty check |
| `calculate_battery_backup(battery_kwh, load_watts, efficiency=0.90)` | Estimates Li-Ion backup duration in hours | Positive capacity/load and `0 < efficiency ≤ 1.0` |
| `draft_support_ticket(customer_issue, error_code, severity)` | Generates a structured escalation ticket draft | Always `status: "draft"` with `requires_human_approval: true` |

---

## Quick Start

```bash
git clone https://github.com/asuser11/enterprise-grounded-rag-support-agent.git
cd enterprise-grounded-rag-support-agent
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your own key locally:
```bash
cp .env.example .env
# Edit .env -> GEMINI_API_KEY=your_api_key_here
```

> **Security Note:** Never commit `.env` or real API keys to Git. `.gitignore` blocks `.env` and `.rag_cache/` by default.

### Run Offline Tests (No API Key Required)
```bash
python -m unittest discover -s tests -v
```

### Run the Interactive Agent
```bash
python agent.py
```

### Run the Live End-to-End Evaluation Harness
```bash
python eval_tests.py
```

---

## Project Layout
```text
enterprise-grounded-rag-support-agent/
├── agent.py                  # Explicit agent loop, guardrails & structured output
├── rag_engine.py             # Chunking, SHA-256 embedding cache, cosine retrieval
├── tools.py                  # Grounded tools & human-in-the-loop ticket drafting
├── eval_tests.py             # Live LLM + RAG evaluation harness
├── tests/
│   └── test_offline.py       # Offline unit tests (runs in CI without API keys)
├── data/
│   └── solar_manual.txt      # Sample CP-5K hybrid solar inverter manual
├── .github/workflows/ci.yml  # Automated GitHub Actions CI
├── .env.example              # Safe environment variable template
└── requirements.txt
```

---

*Built by [Aman Sharma](https://github.com/asuser11) — AI/ML & Data Operations | B.Tech CSE (AI & ML)*
