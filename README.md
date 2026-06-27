# QuantLens

**Hierarchical Multi-Agent Financial Analysis System**

QuantLens is a research-grade financial analysis system that combines a locally-hosted LLM, a cloud-based quality reviewer, and a fine-tuned FinBERT classifier into a unified multi-agent architecture. Given a free-text financial query, it routes the request to the appropriate specialist agent, runs the response through a quality gate, and returns a structured, reviewed answer.

The system also includes a Ring 1 ripple effect discovery agent — a proof-of-concept implementation of AFRED (Autonomous Financial Ripple Effect Discovery) — which autonomously identifies companies affected by a financial event without requiring a predefined target list.

---

## Architecture

```
User Query
    │
    ▼
Master Agent  ──────────────────────────────────────────────────┐
    │                                                            │
    │  classifies intent                                         │
    │                                                            │
    ├──── "news"  ──────▶  News Agent                           │
    │                        └── NewsAPI + LLM summarization     │
    │                                                            │
    ├──── "risk"  ──────▶  Risk Profile Agent                   │
    │                        └── Portfolio analysis + scoring    │
    │                                                            │
    ├──── "ripple" ─────▶  Ripple Effect Agent (AFRED)          │
    │                        └── KG traversal + impact reasoning │
    │                                                            │
    └──── "unknown" ────▶  Graceful fallback                    │
                                                                 │
                           Reviewer Agent  ◀─────────────────────┘
                               └── Gemini Flash quality gate
                                   (hallucination, relevance,
                                    harmful advice, formatting)
                                        │
                                        ▼
                                   Final Response
```

---

## Key Features

- **Intent classification** using a structured LLM prompt with JSON output and keyword fallback
- **Fine-tuned FinBERT** event classifier achieving 96% held-out accuracy on 10-class financial taxonomy, running 14x faster than the baseline LLM
- **Quality review gate** with Gemini Flash as primary reviewer and Ollama fallback, checking hallucination, harmful advice, relevance, and formatting
- **Retry loop** — failed reviews trigger a second specialist attempt with reviewer feedback included
- **AFRED Ring 1 prototype** — autonomous entity discovery from raw financial event text via financial knowledge graph traversal
- **Plaid-format mock portfolios** for realistic portfolio analysis without live data connections
- **Advisor questionnaire flow** for new investor risk profiling
- **React frontend** with Material UI, communicating via REST API

---

## Tech Stack

| Layer | Technology |
|---|---|
| Primary LLM | Llama 3.2 3B via Ollama (local) |
| Quality Reviewer | Gemini Flash (cloud) |
| Event Classifier | Fine-tuned FinBERT (local) |
| Backend | FastAPI + Python 3.14 |
| Frontend | React + Material UI |
| Knowledge Graph | NetworkX |
| Hardware tested | Apple M3 |

---

## Project Structure

```
QuantLens/
├── server.py                 # FastAPI app, all REST endpoints
├── masterAgent.py            # Orchestrator: intent classification + routing
├── newsAgent.py              # News retrieval and LLM summarization
├── riskProfileAgent.py       # Portfolio risk scoring and narrative
├── advisorAgent.py           # New investor questionnaire and profiling
├── reviewerAgent.py          # Quality gate: Gemini Flash + Ollama fallback
├── rippleAgent.py            # AFRED Ring 1 prototype
├── rippleKnowledgeGraph.py   # Financial knowledge graph: nodes, edges, traversal
├── bertClassifier.py         # FinBERT wrapper with confidence thresholding
├── llmClient.py              # Ollama client wrapper
├── geminiClient.py           # Gemini Flash client wrapper
├── newsApiTool.py            # NewsAPI integration
├── stockEnrichment.py        # Company metadata and sector classification
├── baseAgent.py              # Base class for all agents
├── advisorAgent.py           # Questionnaire flow and investor profiling
├── mockPortfolios.py         # Five Plaid-format mock user portfolios
├── questionnaire.py          # Risk tolerance questionnaire definition
├── main.py                   # CLI entry point
├── fine_tune_bert.py         # FinBERT fine-tuning script
└── requirements.txt
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/chat` | Free-text query routed through Master Agent |
| POST | `/api/questionnaire/submit` | Submit questionnaire responses |
| GET | `/api/questionnaire/questions` | Fetch questionnaire for frontend |
| POST | `/api/portfolio/analyze` | Direct portfolio risk analysis |
| GET | `/api/portfolio/users` | List available mock users |
| GET | `/api/health` | System health check |

---

## Setup and Installation

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- Node.js 18+ (for frontend)
- Gemini API key (optional, falls back to Ollama reviewer)
- NewsAPI key (optional, required for news queries)

### Backend

```bash
# Clone the repo
git clone https://github.com/yourusername/quantlens.git
cd quantlens/QuantLens

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Pull the LLM
ollama pull llama3.2:3b

# Create .env file
cat > .env << 'EOF'
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
GEMINI_API_KEY=your_gemini_key_here
NEWSAPI_KEY=your_newsapi_key_here
EOF

# Start the backend
python server.py
```

Backend runs on `http://localhost:8000`

### Frontend

```bash
cd ../stock-analysis-app
npm install
npm run dev
```

Frontend runs on `http://localhost:5173`

### CLI Mode

```bash
cd QuantLens
python main.py
```

---

## The AFRED Prototype

The Ripple Effect Agent is a Ring 1 proof-of-concept for Autonomous Financial Ripple Effect Discovery. It addresses a gap in existing financial AI systems: every surveyed system (FinCon, TradingAgents, MarketSenseAI, FinRipple) accepts a predefined company list as input. AFRED treats entity discovery as the output.

### Pipeline

```
Raw Event Text
      │
      ▼
Stage 1: Event Parser (LLM)
      └── Extracts source entity, event type, market dynamic
      │
      ▼
Stage 2: Graph Discovery (Deterministic)
      └── Traverses financial knowledge graph
          finds Ring 1 entities via typed edges
      │
      ▼
Stage 3: Ripple Reasoner (LLM, per entity)
      └── Reasons about direction, mechanism,
          confidence, and time horizon
      │
      ▼
Stage 4: Confidence Filter (Deterministic)
      └── Scores and ranks by composite formula:
          strength (30%) + confidence (30%) +
          magnitude (20%) + revenue exposure (20%)
      │
      ▼
Ranked Impact Set
```

### Validation Result: Apple M3 Announcement

```
Input:  "Apple announced the M3 chip, a 40% performance improvement over M2"

Output:
  NEGATIVELY AFFECTED:
    INTC (Intel)     — Score: 0.82 — horizontal_competitor (critical)
    QCOM (Qualcomm)  — Score: 0.74 — horizontal_competitor (major)

  POSITIVELY AFFECTED:
    TSM  (TSMC)      — Score: 0.91 — fabrication_supplier (critical)
    ARM  (ARM Holdings) — Score: 0.78 — ip_licensor (major)

  RING 2 (spawned cloud infrastructure graph):
    AMZN (AWS)       — Score: 0.61
    MSFT (Azure)     — Score: 0.58
    GOOGL (GCP)      — Score: 0.55

  Entities discovered: 7  |  Graphs traversed: 2  |  Time: 43 seconds
```

### Knowledge Graph Schema

**Node types:** COMPANY, SECTOR, GEOGRAPHIC_CHOKEPOINT, SOVEREIGN_ENTITY

**Edge types:**
- `fabrication_supplier` — manufacturing dependency
- `horizontal_competitor` — same product market
- `ip_licensor` — intellectual property relationship
- `customer_downstream` — major customer relationship
- `geographic_dependency` — physical infrastructure dependency

---

## FinBERT Evaluation Results

| Model | Parameters | Accuracy |
|---|---|---|
| Llama 3.2 3B Zero-Shot | 3B | 78.0% |
| FinBERT Zero-Shot | 110M | 67.0% |
| FinBERT Fine-Tuned (in-sample) | 110M | 99.2% |
| FinBERT Fine-Tuned (held-out) | 110M | **96.0%** |

Fine-tuned on 400 labeled examples across 10 financial event categories. Trained in ~5 minutes on CPU. **14x faster inference** than the baseline LLM with 18 percentage points higher accuracy on held-out data.

---

## Research Findings

**Architecture matching beats scale.** A 110M parameter encoder fine-tuned on 400 domain-specific examples outperforms a 3B parameter generalist decoder by 18 percentage points while running 14x faster.

**Framing sensitivity.** The same financial event produces classification confidence variance of 0.12 to 0.19 depending on headline phrasing across different news sources, sufficient to change routing decisions in some cases.

**Geopolitical energy chain regularity.** Six major geopolitical energy disruptions from 1973 to 2022 produce structurally identical causal chains through the same company nodes, suggesting the pattern is learnable from historical data.

**SUTVA violation in parallel MDP propagation.** When multiple agents traverse a connected financial network simultaneously, the standard Bayesian fusion rule breaks down due to treatment non-independence across network nodes.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | Yes | Ollama server URL, default `http://localhost:11434` |
| `OLLAMA_MODEL` | Yes | Model name, default `llama3.2:3b` |
| `GEMINI_API_KEY` | No | Falls back to Ollama reviewer if not set |
| `NEWSAPI_KEY` | No | Required for news agent queries |

---

## Related Project

**AFRED** — The full autonomous financial ripple effect discovery research pipeline, including multi-hop cross-sector graph spawning, dynamic state builder, and geopolitical event handling, lives in the companion repository.

---

## License

MIT
