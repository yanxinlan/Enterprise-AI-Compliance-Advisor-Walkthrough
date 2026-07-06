# ⚖️ AI Regulatory Compliance Triage System

An agentic, multi-agent RAG (Retrieval-Augmented Generation) system built with the **Google Agent Development Kit (ADK)** designed to automatically triage AI systems and data processing applications against complex regulatory frameworks—specifically the **EU AI Act** and **GDPR**.

The system features an interactive onboarding questionnaire, a semantic triage router, specialized sub-agents with factual verification gates, and a glassmorphic real-time web dashboard.

---

## 📌 The Problem

As artificial intelligence and data processing applications rapidly advance, navigating the international regulatory landscape has become a major roadblock for engineering teams. 
* **High Financial Exposure:** Non-compliance under the **EU AI Act** carries penalties up to **€35 Million or 7% of global turnover** (whichever is higher). GDPR violations carry fines up to **€20 Million or 4% of global turnover**.
* **High-Dimensional Complexity:** Compliance guidelines spans hundreds of pages, containing cross-references and complex definitions of "AI Systems", "Personal Data", and "Biometric Identification".
* **Manual Bottlenecks:** Human compliance reviews are slow, expensive, and subject to error. Traditional LLM reviews suffer from hallucinations, fabricated citations, and semantic drift.

---

## 💡 The Solution

This project automates the regulatory triage workflow via a collaborative multi-agent architecture:
1. **Sanitization & Injection Guarding:** Standardizes inputs and protects against prompt injection attempts before they reach any LLM.
2. **Context-Aware Triage Routing:** Identifies the legal jurisdiction and system characteristics to conditionally activate specialist agents.
3. **Double-Agent Specialist RAG:** Queries distinct legal vector stores (EU AI Act & GDPR) to assess compliance provisions.
4. **Multi-Gate Faithfulness Verification:** Combines exact-string matching and embedding-based cosine similarity to verify citations and eliminate hallucinations.
5. **Human-in-the-Loop (HITL) Status Gate:** Automatically rejects high-risk systems (e.g. prohibited AI systems) while outputting clean, synthesized reports for human compliance officers.

---

## 🏗️ System Architecture

### Multi-Agent Interaction Flow
Below is the system architecture showing how user inputs are processed, validated, routed, analyzed, and synthesized:

![Regulatory Compliance Architecture](diagram.jpg)

### Core Workflow Diagram

```mermaid
graph TD
    User([User Input]) --> Guard[Injection Guard]
    Guard -- Injection Detected --> Reject[Auto-Reject]
    Guard -- Safe --> Router{Triage Router}
    
    Router -- No EU Nexus --> Exit1[Early Exit: Bypassed/Review Needed]
    
    Router -- AI System (EU AI Act) --> ActChecker[EU AI Act Checker]
    Router -- Personal Data (GDPR) --> GDPRChecker[GDPR Checker]
    
    subgraph ActChecker [EU AI Act Checker Agent]
        R1[Stage 1: Retrieval Node] --> P1{Python Gate: Chunks > 0?}
        P1 -- Yes --> F1[Stage 2: Findings Node]
        P1 -- No --> Zero1[No Relevant Provision Output]
        F1 --> C1[Stage 3 & 4: Multi-Gate Verification]
        C1 --> W1[Stage 5: Output JSONL]
    end
    
    subgraph GDPRChecker [GDPR Checker Agent]
        R2[Stage 1: Retrieval Node] --> P2{Python Gate: Chunks > 0?}
        P2 -- Yes --> F2[Stage 2: Findings Node]
        P2 -- No --> Zero2[No Relevant Provision Output]
        F2 --> C2[Stage 3 & 4: Multi-Gate Verification]
        C2 --> W2[Stage 5: Output JSONL]
    end
    
    W1 --> Synth[Report Synthesis & Consolidation]
    W2 --> Synth
    Zero1 --> Synth
    Zero2 --> Synth
    Exit1 --> Synth
    
    Synth --> Risk{Risk Level Gate}
    Risk -- Prohibited / Critical --> AutoRejectOut[Auto-Reject Outcome]
    Risk -- Safe / Medium / High --> FullReport[Full Compliance Report & Dashboard]
```

### Agent Roles

1. **Compliance Orchestrator (`Agent3`):**
   * Manages the conversation state, prompting the user with an interactive 6-question questionnaire (or parsing a raw JSON input).
   * Runs the **Triage Router** (`router_agent`) to determine if there is an EU nexus, if an AI system is present, and if personal data is processed.
   * Invokes specialist checkers dynamically using isolated multiprocessing runners (`InMemoryRunner`).
   * Consolidation: Sorts findings by severity, maps risk levels, and generates structured markdown findings tables.
   * Status Gate: Triggers an auto-reject outcome if a system is flagged under Prohibited AI or Critical GDPR classifications.
2. **EU AI Act Checker (`Agent1`):**
   * Performs similarity searches on the EU AI Act vector store (`AIActVectorStore`) using embedding representations of compliance dimensions.
   * Runs compliance assessments on retrieved chunks via the `compliance-assessment` skill.
   * Applies the **Multi-Gate Verification** process to qualify compliance findings.
3. **GDPR Checker (`Agent2`):**
   * Parallels the architecture of `Agent1` but references the GDPR article database and outputs personal data protection compliance flags.

---

## 🔒 Multi-Gate Verification System

To prevent hallucinated compliance claims and verify quotes, both specialists pass findings through a multi-gate verification pipeline:

| Gate | Name | Description | Evaluation Method |
| :--- | :--- | :--- | :--- |
| **Gate 1** | **Relevance Alignment (`score_1`)** | Checks if the system description matches the retrieved provision. | If vector similarity is $\ge 0.75$ but the agent claims it does not apply, confidence is marked `LOW`. |
| **Gate 2** | **Citation Matching (`score_2`)** | Verifies that the supporting quote is present verbatim in the regulation source text. | Exact-string substring search (case-insensitive & whitespace-normalized) between the quote and the source document. |
| **Gate 3** | **Faithfulness (`score_3`)** | Checks for semantic drift or hallucination between the generated finding and the source article. | Computes the Cosine Similarity of embeddings using `text-embedding-004` (or local fallback). Must be $\ge 0.35$. |

---

## 🚀 Setup & Installation

### Prerequisites
* Python 3.11 up to 3.13
* **uv** (Astral's fast Python package manager)
* Gemini API Key (Optional; defaults to local CPU SentenceTransformers if not provided)

### Step 1: Clone and Install Dependencies
Install all required project dependencies using `uv`:
```bash
# Clone the repository
cd Capstone_project

# Install python dependencies
uv sync
```

### Step 2: Configure Environment Variables
Copy the `.env.example` in `compliance_orchestrator` to the root (or in the subfolders) and add your `GEMINI_API_KEY`:
```bash
export GEMINI_API_KEY="your-api-key-here"
```
> [!NOTE]
> If no API key is specified, the system will run in **local offline mode**, utilizing `all-MiniLM-L6-v2` via `sentence-transformers` for embedding generation and mock endpoints for LLM generations.

---

## 💻 Running the Web Dashboard

A premium glassmorphic dashboard allows you to submit system questionnaires and monitor compliance triage in real-time.

Start the local server containing both the API and the web frontend:
```bash
python run_web_demo.py
```

Open your browser and navigate to:
**[http://localhost:8000/demo](http://localhost:8000/demo)**

### Key Dashboard Features:
* **Interactive Questionnaire:** Onboard new AI systems step-by-step.
* **Jurisdictional Routing Status:** Instantly view if the system has an EU nexus, uses AI, or processes personal data.
* **Risk Meter:** Real-time grading of the EU AI Act and GDPR risk severity.
* **Verification Scorecards:** Review `score_1`, `score_2`, and `score_3` confidence indexes directly inside clean tabular formats.

---

## 🧪 Testing

Run unit and integration tests across the compliance suite to verify correctness:
```bash
# Run all tests
uv run pytest
```
