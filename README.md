<div align="center">

# 🩺 PulseAI — Autonomous Healthcare Operations & Clinical RAG Copilot
### **Demo of Patient Triage, Protocol Search & ID Masking**

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20StateGraph-FF6F00.svg?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-orange.svg)](https://www.trychroma.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

**PulseAI** is a demo hospital operations copilot. It uses generated sample patients and is not for real patient care. It combines **LangGraph multi-node state orchestration**, **dual-collection ChromaDB vector retrieval**, **continuous mathematical clinical risk scoring**, and **masking of some Indian ID formats**.

<br/>

[🌟 Features](#-key-features) • [🏛️ System Architecture](#️-system-architecture) • [📐 Risk Scoring Model](#-continuous-clinical-risk-scoring) • [🖥️ Dual-Perspective UI](#️-dual-perspective-dashboard) • [🚀 Quickstart](#-quickstart--installation) • [📡 API Reference](#-api-endpoints)

---

</div>

## 🌟 Key Features

### 1. 🧠 7-Node LangGraph State Machine
* **`input_guardrail`**: Intercepts queries, applies regex masking for Indian PII identifiers, and defends against adversarial prompt injections.
* **`intent_router`**: Evaluates sanitized input and dynamically dispatches execution across `EMERGENCY`, `PATIENT_TRIAGE`, `CLINICAL_RAG`, `GREETING`, or `GUARDRAIL_BLOCKED`.
* **`rag_agent`**: Queries ChromaDB vector collections with sentence-based embeddings and handles out-of-scope inquiries with polite, humble fallbacks.
* **`patient_triage`**: Looks up a sample patient's record and runs the continuous clinical risk formula.
* **`small_talk`**: Gives short replies to greetings, thanks, and goodbyes without retrieval. A greeting with a question attached follows the normal flow.
* **`emergency`**: Tells users who mention warning signs to call **112** or go to the nearest emergency department, using fixed text with no retrieval and no diagnosis. Detection is a word list, so it can miss some wordings and needs clinical review before real patient use.
* **`output_guardrail`**: Measures `word_overlap_ratio`, the share of the reply's unique words found in the retrieved text (not a fact check), and saves the masked chat history.

### 2. 🏥 Autonomous Patient Triage & ICU Escalation
* Shows each sample patient's **$\text{SpO}_2$**, **Heart Rate**, **Systolic BP**, and **Days Admitted**. The data is generated, not live.
* Computes a risk score ($[0.0, 1.0]$) from the ICU review flag and days admitted only, **not from vitals**, and shows **Immediate Chief Medical Officer (CMO) / Level 1 ICU Escalations** for scores $\ge 0.65$.

### 3. 🔒 ID Masking
* Masks some Indian ID formats. **Not audited for HIPAA or DPDP compliance.** Names and symptoms are not masked.
* Formats covered:
  - **Aadhaar Numbers**: `XXXX XXXX XXXX`
  - **ABHA Digital Health IDs**: `XX-XXXX-XXXX-XXXX`
  - **PAN Cards**: `[A-Z]{5}[0-9]{4}[A-Z]{1}`
  - **Indian Phone Numbers**: `+91 / 10-digit mobile`
* Masking happens **before the message enters the graph**, so the original text is not written to chat history or checkpoints.

### 4. ⚡ Dual-Chunking ChromaDB Vector RAG
* Compares **Fixed-Size with Overlap** (220 chars / 40 overlap) against **Sentence-Based Semantic Chunking**.
* Gives an out-of-scope reply when the best match is below a $0.31$ similarity cutoff.

### 5. 💾 Fault-Tolerant SQLite Checkpointing & MCP
* `resilience_checkpoint.py` demonstrates pausing before retrieval and resuming from SQLite. The web server does not use checkpointing.
* Model Context Protocol (FastMCP) standard tool exposure.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    User([👤 Patient / Attendant / Doctor]) --> Gateway[FastAPI Gateway / Web Dashboard]
    
    subgraph Security_Layer [🛡️ Security & Routing Layer]
        Gateway --> Node1[Node 1: Input Guardrail\n• PII Masking: Aadhaar, ABHA, PAN\n• Prompt Injection Interception]
        Node1 --> Node2{Node 2: Intent Router}
    end

    subgraph Agentic_Execution [🧠 Agentic Execution Layer]
        Node2 -- "Patient Status / Vitals" --> Node4[Node 4: Patient Triage Engine\n• Telemetry & Aging Analysis\n• Clinical Risk Scoring Formula]
        Node2 -- "Hospital Policy / Protocol" --> Node3[Node 3: Clinical RAG Agent\n• ChromaDB Semantic Retrieval\n• 0.31 Cosine Fallback Threshold]
        Node2 -- "Greeting / Thanks / Goodbye" --> Node6[Node 6: Small Talk\n• Short Reply, No Retrieval]
        Node2 -- "Warning Signs" --> Node7[Node 7: Emergency\n• Call 112, No Diagnosis]
        Node2 -- "Security Threat Detected" --> Node5[Node 5: Output Guardrail]
    end

    Node3 --> Node5
    Node4 --> Node5
    Node6 --> Node5
    Node7 --> Node5

    subgraph Output_and_Persistence [📄 Output & Persistence Layer]
        Node5 --> Overlap[Word-Overlap Ratio]
        Overlap --> ChatLog[(Masked Chat History)]
        ChatLog --> Response([Reply + Reasoning Trace])
    end
```

---

## 📐 Continuous Clinical Risk Scoring

Emergency triage prioritization uses a continuous dual-component mathematical model:

$$\text{Clinical Risk Score} = (\text{flagged\_for\_critical\_icu\_review} \times 0.50) + \left(\frac{\min(\text{days\_admitted}, 30)}{30} \times 0.50\right)$$

### Decision Boundary Matrix
| Score Range | Clinical Severity Tier | Protocol & Escalation SLA |
| :--- | :--- | :--- |
| **$0.0000 - 0.4999$** | 🟢 **Standard Inpatient** | Routine ward observation & scheduled doctor rounds |
| **$0.5000 - 0.6499$** | 🟡 **Elevated Clinical Watch** | Department head review required within 4 hours |
| **$\ge 0.6500$** | 🔴 **Critical ICU Escalation** | **Immediate ICU bed allocation & Chief Medical Officer alert** |

---

## 🖥️ Dual-Perspective Dashboard

The dashboard has two views:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  PulseAI Copilot                  [ Patient Portal ]  [ 🔒 Doctor / Staff Portal ]   ☀️/🌙 │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 1. 👤 Patient Portal (Public / Attendant View)
* **Privacy-First Design**: Does not expose raw internal hospital lists or other patients' telemetry.
* **One-Click Action Cards**: *Track Admitted Patient, Cashless Insurance Pre-Auth Guide, Doctor OPD Timings, Admission KYC & ABHA Health ID*.
* **Humble Out-of-Scope Fallback**: Respectfully informs users when queries are outside hospital guidelines and offers relevant clinical services.

### 2. 🏥 Clinical Command Center (Staff / Doctor View)
* **Demo PIN Screen**: The PIN (`1234`) is checked in the page only. It is not real access control.
* **4-Tab Control Station**:
  1. **Clinical Copilot**: Interactive AI with real-time LangGraph multi-node reasoning traces.
  2. **Triage Matrix & Simulator**: Live interactive risk score simulator with dynamic gauge & searchable 50-patient admissions table.
  3. **Protocol Database**: 12 official guidelines (ChromaDB indexed) with full-text reading modal and *"Ask Assistant About This"*.
  4. **Search Test Questions**: The 15 questions used to check the rulebook search.
* **Workstation Lock**: One-click lock button to return to the Patient Portal.

---

## 🧪 Search Check

`evaluate_rag_triad.py` sends 15 test questions to the rulebook search and prints the top document and similarity for each, so a person can review them. Groundedness and answer quality are **not measured yet**.

---

## 🚀 Quickstart & Installation

### Prerequisites
- Python 3.10+
- Git

### 1. Clone Repository
```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/pulse-ai-copilot.git
cd pulse-ai-copilot
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Tests
```bash
python3 -m pytest
```

### 4. Run the Search Check
```bash
python3 evaluate_rag_triad.py
```

### 5. Run SQLite Checkpointing Recovery Demo
```bash
python3 resilience_checkpoint.py
```

### 6. Launch Web Dashboard
```bash
python3 server.py
```
Open your browser at **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 📡 API Endpoints

| HTTP Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/ask` | Process clinical questions, patient lookups, and PII masking |
| `GET` | `/patient-triage/{record_id}` | Fetch vitals, duration, risk score, and ICU escalation status |
| `GET` | `/api/dataset` | Retrieve full 50-patient admissions dataset with statistics |
| `GET` | `/api/guidelines` | Fetch all 12 indexed hospital clinical protocol documents |
| `GET` | `/api/triad-metrics` | Retrieve the 15 search test questions (no scores) |
| `GET` | `/health` | Heartbeat and setup description (not a live check of each part) |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |

---

## 📂 Repository Structure

```
pulse-ai-copilot/
├── dataset.py                  # 50 deterministic patient admission records (seed=42)
├── knowledge_base.py           # 12 clinical hospital guideline documents
├── chunking.py                 # Fixed-size overlap vs. sentence-based chunking
├── rag_core.py                 # ChromaDB vector engine with cosine fallback
├── tools.py                    # Mathematical clinical risk score & triage tool
├── guardrails.py               # ID masking & jailbreak interception
├── graph.py                    # 7-node LangGraph StateGraph engine
├── mcp_server.py               # FastMCP tool server implementation
├── mcp_client.py               # FastMCP tool client implementation
├── resilience_checkpoint.py    # SQLite state checkpointing pause/resume engine
├── resilience_retries.py       # Exponential backoff with jitter retry engine
├── evaluate_rag_triad.py       # 15-question search check
├── server.py                   # FastAPI REST backend & static files server
├── static/
│   └── index.html              # 4-Tab dual-perspective command center dashboard
├── tests/                      # Automated tests (pytest)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Clean repository ignore patterns
├── LICENSE                     # MIT Open Source License
└── README.md                   # Project documentation
```

---

## 📄 License
Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.
