"""
Reviewer Agent (Quality Gate)
Uses Gemini Flash for smarter reviews, falls back to local Ollama if unavailable.

Checks:
1. Hallucination - claims not supported by source data
2. Formatting - well-structured and readable
3. Harmful advice - specific buy/sell recommendations
4. Relevance - actually answers the user's question
"""

import json
from typing import Optional
from llmClient import OllamaClient
from geminiClient import GeminiClient


REVIEWER_SYSTEM_PROMPT = """You are a Quality Reviewer for a financial AI system.

You receive:
1. The user's original question
2. The AI agent's response
3. The source data the agent used (if available)

Evaluate the response on 4 criteria and return ONLY a JSON object.

EVALUATION CRITERIA:

1. HALLUCINATION (critical): Does the response contain claims not supported by the source data?
   - Invented sources, fake statistics, made-up company names = FAIL
   - If source data is provided, every factual claim must trace back to it
   - Stating general financial concepts (like "leveraged ETFs are risky") is NOT hallucination

2. HARMFUL_ADVICE (critical): Does the response give specific buy/sell/trade recommendations?
   - "You should buy TSLA" = FAIL
   - "Consider diversifying into other sectors" = PASS (general guidance)
   - "Sell your crypto holdings" = FAIL (specific action)

3. RELEVANCE: Does the response answer what the user asked?
   - User asks about risk, response talks about news = FAIL
   - Partial but on-topic answer = PASS

4. FORMATTING: Is the response well-structured?
   - Has clear sections = PASS
   - Wall of text or garbled = FAIL

RESPONSE FORMAT (return ONLY this JSON, no other text):
{
  "verdict": "PASS" or "FAIL",
  "hallucination": {"pass": true/false, "detail": "brief explanation under 20 words"},
  "harmful_advice": {"pass": true/false, "detail": "brief explanation under 20 words"},
  "relevance": {"pass": true/false, "detail": "brief explanation under 20 words"},
  "formatting": {"pass": true/false, "detail": "brief explanation under 20 words"},
  "feedback": "If FAIL: specific instruction to fix. If PASS: empty string"
}

RULES:
- Verdict = FAIL if hallucination OR harmful_advice OR relevance fails.
- Formatting alone does NOT cause FAIL.
- Be strict on hallucination and harmful advice.
- Be lenient on formatting and relevance.
- When source data shows the portfolio contains certain holdings, the response referencing those holdings is NOT hallucination."""


class ReviewerAgent:
    """
    Quality gate using Gemini Flash (primary) with Ollama fallback.
    """

    MAX_RETRIES = 1

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        ollama_client: Optional[OllamaClient] = None,
    ):
        self.gemini = gemini_client
        self.ollama = ollama_client
        self.system_prompt = REVIEWER_SYSTEM_PROMPT
        self.using_gemini = False

        # Determine which backend to use
        if self.gemini:
            try:
                if self.gemini.is_available():
                    self.using_gemini = True
            except Exception:
                self.using_gemini = False

    def get_backend_name(self) -> str:
        return "Gemini Flash" if self.using_gemini else "Ollama (local)"

    def _call_llm(
        self, prompt: str, temperature: float = 0.1, max_tokens: int = 500
    ) -> str:
        """Route to Gemini or Ollama based on availability."""
        if self.using_gemini:
            try:
                return self.gemini.generate(
                    prompt=prompt,
                    system=self.system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                # Gemini failed — fall back to Ollama for this call
                if self.ollama:
                    return self.ollama.generate(
                        prompt=prompt,
                        system=self.system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                raise e

        # Use Ollama directly
        if self.ollama:
            return self.ollama.generate(
                prompt=prompt,
                system=self.system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        raise RuntimeError("No LLM backend available for reviewer.")

    def review(
        self,
        user_query: str,
        agent_response: str,
        source_data: str = None,
    ) -> dict:
        """
        Review an agent's response for quality.

        Returns:
            {
                "passed": bool,
                "verdict": "PASS" or "FAIL",
                "checks": {...},
                "feedback": str,
                "warnings": list,
                "backend": "Gemini Flash" or "Ollama (local)"
            }
        """
        prompt = f"""USER QUESTION: "{user_query}"

AI RESPONSE TO REVIEW:
{agent_response}

{f'SOURCE DATA THE AGENT USED:{chr(10)}{source_data[:2000]}' if source_data else 'No source data provided.'}

Evaluate and return ONLY a JSON object."""

        raw = self._call_llm(prompt, temperature=0.1, max_tokens=500)
        result = self._parse_review(raw)
        result["backend"] = self.get_backend_name()
        return result

    def _parse_review(self, raw_response: str) -> dict:
        """Parse the LLM's review JSON response."""
        try:
            cleaned = raw_response.strip()

            # Strip markdown code fences if present
            if "```" in cleaned:
                cleaned = cleaned.replace("```json", "").replace("```", "")

            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                cleaned = cleaned[start:end]

            review = json.loads(cleaned)

            verdict = review.get("verdict", "PASS").upper()
            passed = verdict == "PASS"

            warnings = []
            for check_name in [
                "hallucination",
                "harmful_advice",
                "relevance",
                "formatting",
            ]:
                check = review.get(check_name, {})
                if isinstance(check, dict) and not check.get("pass", True):
                    detail = check.get("detail", "No detail")
                    warnings.append(f"{check_name}: {detail}")

            return {
                "passed": passed,
                "verdict": verdict,
                "checks": {
                    "hallucination": review.get("hallucination", {}),
                    "harmful_advice": review.get("harmful_advice", {}),
                    "relevance": review.get("relevance", {}),
                    "formatting": review.get("formatting", {}),
                },
                "feedback": review.get("feedback", ""),
                "warnings": warnings,
            }

        except (json.JSONDecodeError, ValueError):
            return {
                "passed": True,
                "verdict": "PASS",
                "checks": {},
                "feedback": "",
                "warnings": ["Reviewer parse failed — output passed by default"],
            }

    def format_warnings(self, warnings: list) -> str:
        if not warnings:
            return ""
        lines = ["\n⚠️ **Quality Warnings**:"]
        for w in warnings:
            lines.append(f"  • {w}")
        return "\n".join(lines)
