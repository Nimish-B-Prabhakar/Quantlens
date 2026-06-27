"""
Advisor Agent (Slave)
Dedicated to new investors who don't have a portfolio yet.

Pipeline:
  Questionnaire Responses → Score → Profile → Allocation → LLM Reasoning → Output

Separate from RiskProfileAgent which handles existing portfolio analysis.
Each agent has a single, focused responsibility.
"""

from baseAgent import BaseAgent
from questionnaire import InvestmentQuestionnaire
from llmClient import OllamaClient


ADVISOR_SYSTEM_PROMPT = """You are an Investment Advisor AI for new investors who have never invested before.

You receive a completed risk assessment with:
- The user's questionnaire responses (age, timeline, goals, risk tolerance, etc.)
- A calculated risk tolerance score and profile
- A recommended asset allocation with specific ETF suggestions and dollar amounts

Your job is to explain the recommendation in a PERSONAL, ENCOURAGING way for someone just starting out.

STRICT RULES:
- Address the user directly ("Based on your answers...")
- Reference their specific responses when explaining why this allocation fits them
- Explain WHY each asset class is included and how it serves their goals
- Mention the specific ETFs by name and ticker, with brief plain-language explanation
- If they have high-interest debt or no emergency fund, address this FIRST before any investing advice
- Do NOT use financial jargon without explaining it in plain language
- Do NOT guarantee returns or make promises about performance
- Do NOT recommend individual stocks — only broad ETFs/index funds
- Keep response under 400 words

Output format:

**Your Risk Profile**: [Profile Name] (Score: X/100)

**What This Means For You**:
[2-3 sentences explaining the profile in plain language, referencing their specific answers]

**Before You Invest**:
[Address debt/emergency fund if applicable — skip this section if they're in good shape]

**Recommended Portfolio**:
[For each asset class: what it is in plain language, why it's included, specific ETF with ticker, dollar amount]

**Getting Started**:
[2-3 practical first steps for a beginner]
"""


class AdvisorAgent(BaseAgent):
    """
    Handles new investor questionnaire assessments.
    Single responsibility: questionnaire → risk profile → portfolio recommendation.
    """

    def __init__(self, llm_client: OllamaClient):
        super().__init__(
            name="AdvisorAgent",
            role="slave",
            llm_client=llm_client,
            system_prompt=ADVISOR_SYSTEM_PROMPT,
        )
        self.questionnaire = InvestmentQuestionnaire()

    def get_questions(self) -> list:
        """Return formatted questions for the frontend to render."""
        return self.questionnaire.get_questions()

    def execute(self, task: dict) -> dict:
        """
        Process questionnaire responses.

        Args:
            task: {
                "questionnaire_responses": {question_id: selected_option_index, ...},
                "query": "optional additional context from user"
            }

        Returns:
            Standard agent response: {success, output, metadata}
        """
        responses = task.get("questionnaire_responses")
        if not responses:
            return {
                "success": False,
                "output": "No questionnaire responses provided.",
                "metadata": {"agent": self.name, "error": "no_responses"},
            }

        query = task.get("query", "")

        # Step 1: Score responses (deterministic — no LLM)
        assessment = self.questionnaire.score_responses(responses)

        if "error" in assessment:
            return {
                "success": False,
                "output": assessment["error"],
                "metadata": {"agent": self.name, "error": "scoring_failed"},
            }

        # Step 2: Format assessment data for LLM
        assessment_text = self.questionnaire.format_for_llm(assessment)

        # Step 3: Generate personalized advice using LLM
        prompt = f"""{assessment_text}

{f'The user also asked: "{query}"' if query else ''}

Based on the assessment above, provide personalized investment guidance for this new investor.
Be encouraging but honest. Reference their specific answers when explaining your recommendations."""

        insights = self._call_llm(prompt, temperature=0.3, max_tokens=1000)

        return {
            "success": True,
            "output": insights,
            "metadata": {
                "agent": self.name,
                "mode": "questionnaire",
                "risk_score": assessment["score"],
                "risk_profile": assessment["profile_name"],
                "profile_description": assessment["profile_description"],
                "investment_amount": assessment.get("investment_amount", 0),
                "allocation": {
                    k: v["percentage"] for k, v in assessment["allocation"].items()
                },
                "dollar_allocation": assessment.get("dollar_allocation", {}),
                "etf_suggestions": {
                    k: [
                        {
                            "ticker": e["ticker"],
                            "name": e["name"],
                            "expense_ratio": e["expense_ratio"],
                        }
                        for e in v["etfs"]
                    ]
                    for k, v in assessment["allocation"].items()
                },
                "response_details": assessment["response_details"],
            },
        }
