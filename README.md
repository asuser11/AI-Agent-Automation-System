# AI Agent Automation System

![CI](https://github.com/asuser11/AI-Agent-Automation-System/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/Version-2.0.0-0ea5e9)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A modular, **Zero-Trust Meta-Agent Automation Framework** in Python where a supervisor **`MetaOrchestrator`** dynamically **creates, validates, hashes, and runs least-privilege specialist AI agents** on demand—backed by a **pluggable RAG knowledge subsystem** (`.txt` / `.md` / `.pdf` with SHA-256 cached embeddings), **human-in-the-loop safety gates**, and an **API-free offline mode** verified in CI.

---

## Architecture — Self-Spawning Meta-Agent Factory

```mermaid
flowchart TD
    U["User Task / Goal"] --> V["Input Validation & Guardrails"]
    V --> O["MetaOrchestrator (Supervisor Agent)"]
    O --> F["AgentFactory (Meta-Tool: create_specialist_agent)"]
    F --> P["Zero-Trust Policy Validator\n(Allowlist · Spawn Depth ≤ 2 · Fleet Cap · Prompt Safety)"]
    P --> B["Versioned SHA-256 Blueprint (blueprints/*.json) + Audit Log"]
    B --> S1["Knowledge Retrieval Agent"]
    B --> S2["Energy Sizing Specialist Agent"]
    B --> S3["Incident Escalation Agent"]
    B --> S4["Data Ops Analyst Agent"]
    S1 & S2 & S3 & S4 --> K["Pluggable RAG Subsystem (knowledge.py)\nSHA-256 Cache · Cosine Gate · Lexical Fallback"]
    S1 & S2 & S3 & S4 --> OUT["Structured JSON Output\n(spawned_agent · blueprint_hash · citations · tools_used · latency_ms)"]
```

---

## Safety Invariants (Zero-Trust / Anti-Runaway Design)
- **Least-Privilege Allowlist:** Spawned agents can only bind tools in `APPROVED_TOOL_NAMES` and can never escalate beyond their parent's tool permissions.
- **Bounded Recursion & Fleet Size:** Strict `MAX_SPAWN_DEPTH = 2` and `MAX_AGENTS = 10` prevent infinite agent-spawning loops.
- **Prompt-Safety Filter:** Generated system prompts are checked against unsafe override patterns before registration.
- **Immutable Blueprints & Audit Trail:** Every generated agent spec is fingerprinted with a **SHA-256 hash**, persisted under `blueprints/`, and logged in `audit_log`.
- **Human-in-the-Loop Escalation:** Side-effect tools (e.g., `draft_support_ticket`) always return `status: "draft"` with `requires_human_approval: true`.

---

## Project Structure (`src/` Layout)

```text
AI-Agent-Automation-System/
├── src/
│   └── ai_agent_system/
│       ├── __init__.py         # Clean public package exports (v2.0.0)
│       ├── factory.py          # AgentFactory, AgentBlueprint & Zero-Trust policy checks
│       ├── orchestrator.py     # MetaOrchestrator (offline planner + live Gemini loop)
│       ├── knowledge.py        # Pluggable RAG engine (SHA-256 cache + lexical fallback)
│       └── tools.py            # Approved tools & create_specialist_agent meta-tool
├── blueprints/                 # Runtime SHA-256 specialist agent blueprints
├── data/
│   └── solar_manual.txt        # Sample technical manual for pluggable RAG testing
├── tests/
│   ├── test_offline.py         # Pluggable RAG & tool validation tests
│   └── test_meta_system.py     # Meta-Agent spawning, safety & end-to-end tests
├── .github/workflows/ci.yml    # Automated CI: compile, unit tests & offline CLI smoke test
├── agent.py                    # Top-level CLI entry point
├── eval_tests.py               # Live Gemini end-to-end evaluation harness
├── pyproject.toml              # Modern Python package metadata
├── requirements.txt
├── .env.example                # Safe placeholder template (never commit real keys!)
├── LICENSE                     # MIT License
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/asuser11/AI-Agent-Automation-System.git
cd AI-Agent-Automation-System
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 1. Run Offline Meta-Agent Demo *(No API Key Required!)*
```bash
python agent.py --offline --query "Error E04 overload fault; escalate support ticket"
```
Or launch interactive mode (`agents` lists spawned blueprints, `audit` prints the spawn log):
```bash
python agent.py --offline
```

### 2. Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Live Gemini Mode *(Optional)*
```bash
cp .env.example .env
# Add your GEMINI_API_KEY locally in .env (never commit it to Git)
python agent.py
```

---

## Built-In Specialist Tools
| Tool | Purpose | Guardrail |
| :--- | :--- | :--- |
| `search_knowledge_base(query)` | Pluggable RAG retrieval with `chunk_id` citations | `RAG_MIN_SCORE` gate (`no_match` below threshold) |
| `calculate_battery_backup(battery_kwh, load_watts, efficiency)` | Li-Ion backup duration calculation | Positive inputs & `0 < efficiency ≤ 1.0` |
| `analyze_structured_data(raw_data, fmt)` | Read-only CSV/JSON Data Ops schema & missing-cell profiler | Strict read-only parsing |
| `draft_support_ticket(customer_issue, error_code, severity)` | Structured escalation ticket draft | Always `requires_human_approval: true` |
| `create_specialist_agent(name, role, system_prompt, requested_tools)` | Meta-tool spawning validated specialist blueprints | Allowlist, depth ≤ 2, fleet cap ≤ 10, prompt safety |

---

*Built by [Aman Sharma](https://github.com/asuser11) — AI/ML & Data Operations | B.Tech CSE (AI & ML)*
