"""
FastAPI Server for Finance Multi-Agent System

Endpoints:
  POST /api/chat                    → Master Agent (free-text, classifies intent)
  POST /api/questionnaire/submit    → Advisor Agent directly (no Master routing)
  GET  /api/questionnaire/questions → Returns questionnaire for frontend to render
  POST /api/portfolio/analyze       → Risk Agent directly (no Master routing)
  GET  /api/portfolio/users         → List available mock users
  GET  /api/health                  → System health check
"""

import os
import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from llmClient import OllamaClient
from geminiClient import GeminiClient
from newsAgent import NewsAgent
from riskProfileAgent import RiskProfileAgent
from advisorAgent import AdvisorAgent
from reviewerAgent import ReviewerAgent
from masterAgent import MasterAgent
from mockPortfolios import MOCK_USERS, list_users


# ═══════════════════════════════════════════════════════════════
# Request / Response Models
# ═══════════════════════════════════════════════════════════════


class ChatRequest(BaseModel):
    """Free-text query routed through Master Agent."""

    query: str
    user_id: Optional[str] = (
        None  # If set, loads this user's portfolio for risk queries
    )


class QuestionnaireSubmitRequest(BaseModel):
    """Questionnaire answers from frontend."""

    responses: dict  # {question_id: selected_option_index}


class PortfolioAnalyzeRequest(BaseModel):
    """Direct portfolio analysis request."""

    user_id: str


class AgentResponse(BaseModel):
    """Standard response from any endpoint."""

    success: bool
    output: str
    metadata: dict = {}
    review: dict = {}
    time_seconds: float = 0


# ═══════════════════════════════════════════════════════════════
# App Initialization
# ═══════════════════════════════════════════════════════════════

load_dotenv()

# Globals — initialized in lifespan
llm_client = None
gemini_client = None
news_agent = None
risk_agent = None
advisor_agent = None
reviewer = None
master_agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all agents on startup."""
    global llm_client, gemini_client, news_agent, risk_agent, advisor_agent, reviewer, master_agent

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    news_api_key = os.getenv("NEWSAPI_KEY", "")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")

    # LLM clients
    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)

    gemini_client = None
    if gemini_api_key and gemini_api_key != "your_gemini_key_here":
        gemini_client = GeminiClient(api_key=gemini_api_key)

    # Agents
    news_agent = NewsAgent(llm_client=llm_client, news_api_key=news_api_key)
    risk_agent = RiskProfileAgent(llm_client=llm_client)
    advisor_agent = AdvisorAgent(llm_client=llm_client)
    reviewer = ReviewerAgent(gemini_client=gemini_client, ollama_client=llm_client)
    master_agent = MasterAgent(
        llm_client=llm_client,
        news_agent=news_agent,
        risk_agent=risk_agent,
        reviewer=reviewer,
    )

    print(
        f"✓ Agents initialized | Model: {ollama_model} | Reviewer: {reviewer.get_backend_name()}"
    )
    yield
    print("Shutting down...")


app = FastAPI(
    title="Finance Multi-Agent API",
    version="0.6",
    lifespan=lifespan,
)

# CORS — allow React frontend (typically localhost:3000 or localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════
# Review Helper
# ═══════════════════════════════════════════════════════════════


def run_with_review(agent_name: str, agent_result: dict, user_query: str) -> tuple:
    """
    Run the reviewer on an agent's output. Retry once if failed.
    Returns: (final_output, review_metadata)
    """
    if not agent_result["success"]:
        return agent_result["output"], {}

    final_output = agent_result["output"]
    review_metadata = {}

    for attempt in range(1, reviewer.MAX_RETRIES + 2):
        review_result = reviewer.review(
            user_query=user_query,
            agent_response=final_output,
            source_data=None,
        )

        review_metadata[f"attempt_{attempt}"] = {
            "verdict": review_result["verdict"],
            "checks": review_result["checks"],
            "feedback": review_result["feedback"],
            "backend": review_result.get("backend", "unknown"),
        }

        if review_result["passed"]:
            review_metadata["passed"] = True
            review_metadata["attempts"] = attempt
            return final_output, review_metadata

        # Retry not implemented for direct endpoints (they bypass Master)
        # Just attach warnings and return
        if attempt > reviewer.MAX_RETRIES:
            break

    warnings = reviewer.format_warnings(review_result.get("warnings", []))
    review_metadata["passed"] = False
    review_metadata["attempts"] = attempt
    return final_output + warnings, review_metadata


# ═══════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════


@app.get("/api/health")
async def health_check():
    """System health check."""
    ollama_ok = llm_client.is_available() if llm_client else False
    gemini_ok = False
    if gemini_client:
        try:
            gemini_ok = gemini_client.is_available()
        except Exception:
            pass

    return {
        "status": "ok" if ollama_ok else "degraded",
        "ollama": "connected" if ollama_ok else "disconnected",
        "gemini": "connected" if gemini_ok else "unavailable",
        "reviewer_backend": reviewer.get_backend_name() if reviewer else "none",
        "agents": ["NewsAgent", "RiskProfileAgent", "AdvisorAgent"],
    }


# ─── Questionnaire Endpoints ─────────────────────────────────


@app.get("/api/questionnaire/questions")
async def get_questions():
    """Return all questionnaire questions for the frontend to render."""
    return {
        "questions": advisor_agent.get_questions(),
        "total": len(advisor_agent.get_questions()),
    }


@app.post("/api/questionnaire/submit", response_model=AgentResponse)
async def submit_questionnaire(req: QuestionnaireSubmitRequest):
    """
    Submit questionnaire responses → AdvisorAgent → Reviewer → Response.
    Goes directly to AdvisorAgent, bypasses Master.
    """
    start = time.time()

    # Validate responses
    if not req.responses:
        raise HTTPException(status_code=400, detail="No responses provided")

    # Execute advisor agent
    result = advisor_agent.execute(
        {
            "questionnaire_responses": req.responses,
            "query": "",
        }
    )

    if not result["success"]:
        return AgentResponse(
            success=False,
            output=result["output"],
            metadata=result.get("metadata", {}),
            time_seconds=round(time.time() - start, 1),
        )

    # Review
    final_output, review_meta = run_with_review(
        agent_name="AdvisorAgent",
        agent_result=result,
        user_query="New investor risk assessment",
    )

    return AgentResponse(
        success=True,
        output=final_output,
        metadata=result.get("metadata", {}),
        review=review_meta,
        time_seconds=round(time.time() - start, 1),
    )


# ─── Portfolio Endpoints ──────────────────────────────────────


@app.get("/api/portfolio/users")
async def get_users():
    """List available mock user profiles."""
    return {"users": list_users()}


@app.post("/api/portfolio/analyze", response_model=AgentResponse)
async def analyze_portfolio(req: PortfolioAnalyzeRequest):
    """
    Analyze an existing user's portfolio → RiskAgent → Reviewer → Response.
    Goes directly to RiskAgent, bypasses Master.
    """
    start = time.time()

    user_data = MOCK_USERS.get(req.user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not found")

    result = risk_agent.execute(
        {
            "query": "Analyze this portfolio's risk profile",
            "portfolio": user_data,
        }
    )

    if not result["success"]:
        return AgentResponse(
            success=False,
            output=result["output"],
            metadata=result.get("metadata", {}),
            time_seconds=round(time.time() - start, 1),
        )

    final_output, review_meta = run_with_review(
        agent_name="RiskProfileAgent",
        agent_result=result,
        user_query="Portfolio risk analysis",
    )

    return AgentResponse(
        success=True,
        output=final_output,
        metadata=result.get("metadata", {}),
        review=review_meta,
        time_seconds=round(time.time() - start, 1),
    )


# ─── Chat Endpoint (Master Agent) ────────────────────────────


@app.post("/api/chat", response_model=AgentResponse)
async def chat(req: ChatRequest):
    """
    Free-text query routed through Master Agent.
    Master classifies intent and routes to appropriate slave.
    """
    start = time.time()

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    # Load user if specified
    if req.user_id:
        user_data = MOCK_USERS.get(req.user_id)
        if user_data:
            master_agent.set_user(user_data)
        else:
            raise HTTPException(
                status_code=404, detail=f"User '{req.user_id}' not found"
            )

    result = master_agent.execute({"query": req.query})

    return AgentResponse(
        success=result["success"],
        output=result["output"],
        metadata=result.get("metadata", {}),
        review=result.get("metadata", {}).get("review", {}),
        time_seconds=round(time.time() - start, 1),
    )


# ═══════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
