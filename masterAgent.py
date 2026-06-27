"""
Master Agent (Orchestrator)
Routes queries to: NewsAgent, RiskProfileAgent
Quality gate: ReviewerAgent checks all outputs before user sees them
"""

import json
from baseAgent import BaseAgent
from newsAgent import NewsAgent
from riskProfileAgent import RiskProfileAgent
from reviewerAgent import ReviewerAgent
from llmClient import OllamaClient

MASTER_AGENT_SYSTEM_PROMPT = """You classify user queries. Respond with ONLY a JSON object, no other text.

Available agents:
- "news": for questions about recent news, market events, stock news, company announcements
- "risk": for questions about portfolio risk, investment style, portfolio analysis, diversification, risk assessment, portfolio review, holdings analysis
- "unknown": for anything else

Respond ONLY with: {"intent": "news" or "risk" or "unknown", "reasoning": "why", "refined_query": "the query"}"""

MASTER_FINAL_RESPONSE_PROMPT = """Present this specialist analysis to the user cleanly.
- Keep the specialist's analysis intact.
- Add a one-sentence intro.
- Do NOT add information the specialist didn't provide.
- Keep it brief."""

MASTER_RETRY_PROMPT = """The previous response was flagged by our quality reviewer.

Reviewer feedback: {feedback}

Original user question: "{query}"

Previous response that was rejected:
{previous_response}

Please generate an improved response that addresses the reviewer's feedback.
Keep it factual, well-structured, and based only on the data available."""


class MasterAgent(BaseAgent):

    def __init__(
        self,
        llm_client: OllamaClient,
        news_agent: NewsAgent,
        risk_agent: RiskProfileAgent,
        reviewer: ReviewerAgent,
        user_data: dict = None,
    ):
        super().__init__(
            name="MasterAgent",
            role="master",
            llm_client=llm_client,
            system_prompt=MASTER_AGENT_SYSTEM_PROMPT,
        )
        self.agents = {"news": news_agent, "risk": risk_agent}
        self.reviewer = reviewer
        self.user_data = user_data

    def set_user(self, user_data: dict):
        self.user_data = user_data

    def execute(self, task: dict) -> dict:
        query = task.get("query", "")
        if not query:
            return {
                "success": False,
                "output": "No query provided.",
                "metadata": {"agent": self.name},
            }

        # Step 1: Classify
        classification = self._classify_intent(query)
        intent = classification.get("intent", "unknown")
        refined_query = classification.get("refined_query", query)

        # Step 2: Route to slave agent
        if intent == "news":
            agent_result = self.agents["news"].execute(
                {"query": refined_query, "context": {"original_query": query}}
            )
        elif intent == "risk":
            if not self.user_data:
                return {
                    "success": False,
                    "output": "No user loaded. Use 'user <id>' to load a portfolio first.",
                    "metadata": {"agent": self.name, "intent": "risk"},
                }
            agent_result = self.agents["risk"].execute(
                {"query": refined_query, "portfolio": self.user_data}
            )
        elif intent == "unknown":
            return {
                "success": True,
                "output": self._handle_unknown(),
                "metadata": {
                    "agent": self.name,
                    "intent": "unknown",
                    "classification": classification,
                },
            }
        else:
            return {
                "success": False,
                "output": f"No agent for intent: '{intent}'.",
                "metadata": {"agent": self.name},
            }

        if not agent_result["success"]:
            return {
                "success": False,
                "output": f"Specialist error: {agent_result['output']}",
                "metadata": {
                    "agent": self.name,
                    "intent": intent,
                    "slave_metadata": agent_result["metadata"],
                },
            }

        # Step 3: Format response
        final_output = self._format_final_response(query, agent_result)

        # Step 4: Review loop (max 1 retry)
        review_metadata = {}
        source_data = agent_result.get("output", "")  # The raw slave output as source

        for attempt in range(1, self.reviewer.MAX_RETRIES + 2):  # 1 original + 1 retry
            review_result = self.reviewer.review(
                user_query=query,
                agent_response=final_output,
                source_data=source_data,
            )

            review_metadata[f"attempt_{attempt}"] = {
                "verdict": review_result["verdict"],
                "checks": review_result["checks"],
                "feedback": review_result["feedback"],
                "backend": review_result.get("backend", "unknown"),
            }

            if review_result["passed"]:
                # Passed review — send to user
                return {
                    "success": True,
                    "output": final_output,
                    "metadata": {
                        "agent": self.name,
                        "intent": intent,
                        "classification": classification,
                        "slave_metadata": agent_result["metadata"],
                        "review": review_metadata,
                        "review_passed": True,
                        "attempts": attempt,
                    },
                }

            # Failed review — retry if we have attempts left
            if attempt <= self.reviewer.MAX_RETRIES:
                # Ask the slave agent to retry with feedback
                retry_result = self._retry_with_feedback(
                    intent=intent,
                    query=query,
                    refined_query=refined_query,
                    previous_output=final_output,
                    feedback=review_result["feedback"],
                )

                if retry_result and retry_result["success"]:
                    final_output = self._format_final_response(query, retry_result)
                    agent_result = retry_result
                    source_data = retry_result.get("output", "")

        # Exhausted retries — send output WITH warnings
        warnings_text = self.reviewer.format_warnings(review_result["warnings"])
        final_with_warnings = final_output + warnings_text

        return {
            "success": True,
            "output": final_with_warnings,
            "metadata": {
                "agent": self.name,
                "intent": intent,
                "classification": classification,
                "slave_metadata": agent_result["metadata"],
                "review": review_metadata,
                "review_passed": False,
                "attempts": attempt,
            },
        }

    def _retry_with_feedback(
        self,
        intent: str,
        query: str,
        refined_query: str,
        previous_output: str,
        feedback: str,
    ) -> dict:
        """Re-run the slave agent with reviewer feedback included."""
        retry_query = f"""{refined_query}

IMPORTANT CONTEXT: A previous response was rejected by quality review.
Reviewer feedback: {feedback}
Fix these issues in your new response."""

        if intent == "news":
            return self.agents["news"].execute(
                {
                    "query": retry_query,
                    "context": {"original_query": query, "is_retry": True},
                }
            )
        elif intent == "risk":
            return self.agents["risk"].execute(
                {"query": retry_query, "portfolio": self.user_data}
            )

        return None

    def _classify_intent(self, query: str) -> dict:
        prompt = f'Classify this query: "{query}"'
        raw_response = self._call_llm(prompt, temperature=0.1, max_tokens=150)
        try:
            cleaned = raw_response.strip()
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                cleaned = cleaned[start:end]
            classification = json.loads(cleaned)
            if "intent" not in classification:
                classification["intent"] = "unknown"
            if "refined_query" not in classification:
                classification["refined_query"] = query
            intent = classification["intent"].lower().strip()
            if intent not in ("news", "risk", "unknown"):
                intent = "news"
            classification["intent"] = intent
            return classification
        except (json.JSONDecodeError, ValueError):
            lower_q = query.lower()
            risk_kw = [
                "risk",
                "portfolio",
                "diversif",
                "holdings",
                "allocation",
                "safe",
                "aggressive",
                "moderate",
                "risky",
                "analyze",
                "review",
                "conservative",
            ]
            if any(kw in lower_q for kw in risk_kw):
                return {
                    "intent": "risk",
                    "reasoning": "keyword match",
                    "refined_query": query,
                }
            return {"intent": "news", "reasoning": "default", "refined_query": query}

    def _format_final_response(self, original_query: str, agent_result: dict) -> str:
        prompt = f"""User asked: "{original_query}"

Specialist ({agent_result['metadata']['agent']}) response:

{agent_result['output']}

Present this to the user. Keep the analysis intact, add a brief one-sentence intro."""
        return self.llm_client.generate(
            prompt=prompt,
            system=MASTER_FINAL_RESPONSE_PROMPT,
            temperature=0.2,
            max_tokens=800,
        )

    def _handle_unknown(self) -> str:
        return (
            "I can't answer that yet. Currently I can help with:\n"
            "  • Financial news and market events\n"
            "  • Portfolio risk analysis and investment insights\n\n"
            "More agents coming soon."
        )
