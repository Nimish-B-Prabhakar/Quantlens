"""
Investment Questionnaire Engine
For new investors who don't have a portfolio yet.

Pipeline:
  Questionnaire → Score risk tolerance → Determine profile → Recommend allocation → LLM explains reasoning

Scoring methodology:
- Each question has weighted answer options (0-10 points)
- Total score maps to one of 5 risk profiles
- Each profile has a model allocation (stocks/bonds/international/alternatives/cash)
- Specific ETF suggestions are mapped to each asset class
"""

# ═══════════════════════════════════════════════════════════════
# QUESTIONNAIRE DEFINITION
# Each question has: id, text, options (with display text + score)
# Higher score = higher risk tolerance
# ═══════════════════════════════════════════════════════════════

QUESTIONS = [
    {
        "id": "age",
        "text": "What is your age?",
        "type": "choice",
        "options": [
            {"label": "Under 25", "score": 10},
            {"label": "25-35", "score": 8},
            {"label": "36-45", "score": 6},
            {"label": "46-55", "score": 4},
            {"label": "56-65", "score": 2},
            {"label": "Over 65", "score": 1},
        ],
        "weight": 1.0,
    },
    {
        "id": "investment_amount",
        "text": "How much are you looking to invest initially?",
        "type": "choice",
        "options": [
            {"label": "Under $1,000", "score": 3},
            {"label": "$1,000 - $10,000", "score": 5},
            {"label": "$10,000 - $50,000", "score": 7},
            {"label": "$50,000 - $100,000", "score": 8},
            {"label": "Over $100,000", "score": 9},
        ],
        "weight": 0.6,
    },
    {
        "id": "monthly_contribution",
        "text": "How much can you invest monthly on an ongoing basis?",
        "type": "choice",
        "options": [
            {"label": "Nothing - this is a one-time investment", "score": 2},
            {"label": "$50 - $200/month", "score": 4},
            {"label": "$200 - $500/month", "score": 6},
            {"label": "$500 - $1,000/month", "score": 8},
            {"label": "Over $1,000/month", "score": 10},
        ],
        "weight": 0.6,
    },
    {
        "id": "timeline",
        "text": "When do you expect to need this money?",
        "type": "choice",
        "options": [
            {"label": "Less than 1 year", "score": 1},
            {"label": "1-3 years", "score": 3},
            {"label": "3-5 years", "score": 5},
            {"label": "5-10 years", "score": 7},
            {"label": "10-20 years", "score": 9},
            {"label": "20+ years (retirement)", "score": 10},
        ],
        "weight": 1.5,  # Timeline is the most important factor
    },
    {
        "id": "income_stability",
        "text": "How would you describe your income?",
        "type": "choice",
        "options": [
            {"label": "Unstable / Variable (freelance, gig work)", "score": 3},
            {"label": "Somewhat stable (contract work, commissions)", "score": 5},
            {"label": "Stable salary with some variability (bonuses)", "score": 7},
            {
                "label": "Very stable (government, tenured, long-term employment)",
                "score": 9,
            },
        ],
        "weight": 0.8,
    },
    {
        "id": "risk_reaction",
        "text": "If your investment dropped 20% in one month, what would you do?",
        "type": "choice",
        "options": [
            {
                "label": "Sell everything immediately - I can't handle losses",
                "score": 1,
            },
            {"label": "Sell some to reduce my exposure", "score": 3},
            {"label": "Hold and wait for recovery", "score": 6},
            {"label": "Buy more - it's on sale!", "score": 10},
        ],
        "weight": 1.2,  # Risk behavior is critical
    },
    {
        "id": "investment_goal",
        "text": "What is your primary investment goal?",
        "type": "choice",
        "options": [
            {"label": "Preserve my money - don't lose what I have", "score": 1},
            {"label": "Generate steady income (dividends, interest)", "score": 3},
            {"label": "Balanced growth with some income", "score": 6},
            {"label": "Aggressive growth - maximize long-term returns", "score": 9},
            {
                "label": "Speculative - I want the highest possible returns and accept high risk",
                "score": 10,
            },
        ],
        "weight": 1.2,
    },
    {
        "id": "existing_debt",
        "text": "Do you have any high-interest debt (credit cards, personal loans)?",
        "type": "choice",
        "options": [
            {"label": "Yes, significant debt (over $10,000)", "score": 2},
            {"label": "Yes, some debt ($1,000 - $10,000)", "score": 4},
            {"label": "Only low-interest debt (mortgage, student loans)", "score": 7},
            {"label": "No debt at all", "score": 9},
        ],
        "weight": 0.7,
    },
    {
        "id": "emergency_fund",
        "text": "Do you have an emergency fund (3-6 months of expenses saved)?",
        "type": "choice",
        "options": [
            {"label": "No emergency fund", "score": 2},
            {"label": "Less than 3 months saved", "score": 4},
            {"label": "3-6 months saved", "score": 7},
            {"label": "More than 6 months saved", "score": 9},
        ],
        "weight": 0.8,
    },
    {
        "id": "experience",
        "text": "What is your investment experience?",
        "type": "choice",
        "options": [
            {"label": "Complete beginner - never invested before", "score": 3},
            {
                "label": "Some knowledge - read about it but haven't done much",
                "score": 5,
            },
            {
                "label": "Intermediate - have invested in stocks/funds before",
                "score": 7,
            },
            {"label": "Experienced - actively manage investments", "score": 9},
        ],
        "weight": 0.6,
    },
]


# ═══════════════════════════════════════════════════════════════
# RISK PROFILES & MODEL ALLOCATIONS
# Each profile has a target allocation across asset classes
# ═══════════════════════════════════════════════════════════════

RISK_PROFILES = {
    "Very Conservative": {
        "score_range": (0, 25),
        "description": "Capital preservation is the priority. Minimal exposure to market volatility. Ideal for short timelines or very low risk tolerance.",
        "allocation": {
            "US Bonds": 45,
            "US Large Cap": 15,
            "Dividend Equity": 15,
            "International Developed": 5,
            "Cash / Money Market": 20,
        },
    },
    "Conservative": {
        "score_range": (26, 40),
        "description": "Stability with modest growth. Heavy bond allocation with blue-chip equity exposure. Good for medium timelines with moderate risk tolerance.",
        "allocation": {
            "US Bonds": 30,
            "US Large Cap": 25,
            "Dividend Equity": 15,
            "International Developed": 10,
            "US Mid/Small Cap": 5,
            "Cash / Money Market": 15,
        },
    },
    "Moderate": {
        "score_range": (41, 60),
        "description": "Balanced growth and stability. Classic 60/40 style allocation with diversification across geographies and asset classes.",
        "allocation": {
            "US Large Cap": 30,
            "International Developed": 15,
            "US Bonds": 20,
            "Dividend Equity": 10,
            "US Mid/Small Cap": 10,
            "International Emerging": 5,
            "Cash / Money Market": 10,
        },
    },
    "Aggressive": {
        "score_range": (61, 80),
        "description": "Growth-focused with higher volatility tolerance. Heavy equity exposure across US and international markets. Suitable for long timelines.",
        "allocation": {
            "US Large Cap": 35,
            "US Mid/Small Cap": 15,
            "International Developed": 15,
            "International Emerging": 10,
            "US Bonds": 10,
            "Sector/Thematic": 10,
            "Cash / Money Market": 5,
        },
    },
    "Very Aggressive": {
        "score_range": (81, 100),
        "description": "Maximum growth potential with high volatility. Concentrated equity positions with sector bets. Only for very long timelines and high risk tolerance.",
        "allocation": {
            "US Large Cap": 30,
            "US Mid/Small Cap": 20,
            "International Developed": 10,
            "International Emerging": 10,
            "Sector/Thematic": 20,
            "US Bonds": 5,
            "Cash / Money Market": 5,
        },
    },
}


# ═══════════════════════════════════════════════════════════════
# ETF SUGGESTIONS PER ASSET CLASS
# These are broad, low-cost index funds — not individual stocks
# ═══════════════════════════════════════════════════════════════

ETF_SUGGESTIONS = {
    "US Large Cap": [
        {
            "ticker": "VOO",
            "name": "Vanguard S&P 500 ETF",
            "expense_ratio": 0.03,
            "reason": "Tracks the 500 largest US companies. The gold standard for broad US market exposure at rock-bottom cost.",
        },
        {
            "ticker": "VTI",
            "name": "Vanguard Total Stock Market ETF",
            "expense_ratio": 0.03,
            "reason": "Covers the entire US market including small and mid caps. Slightly broader than S&P 500.",
        },
    ],
    "US Bonds": [
        {
            "ticker": "BND",
            "name": "Vanguard Total Bond Market ETF",
            "expense_ratio": 0.03,
            "reason": "Broad exposure to US investment-grade bonds. Acts as a stabilizer when stocks drop.",
        },
        {
            "ticker": "AGG",
            "name": "iShares Core US Aggregate Bond ETF",
            "expense_ratio": 0.03,
            "reason": "Similar to BND with slightly different index methodology. Largest bond ETF by assets.",
        },
    ],
    "Dividend Equity": [
        {
            "ticker": "SCHD",
            "name": "Schwab US Dividend Equity ETF",
            "expense_ratio": 0.06,
            "reason": "High-quality dividend stocks selected for financial strength and consistent payouts. Good balance of income and growth.",
        },
        {
            "ticker": "VYM",
            "name": "Vanguard High Dividend Yield ETF",
            "expense_ratio": 0.06,
            "reason": "Broad basket of above-average dividend-paying US companies. More diversified than SCHD.",
        },
    ],
    "International Developed": [
        {
            "ticker": "VXUS",
            "name": "Vanguard Total International Stock ETF",
            "expense_ratio": 0.07,
            "reason": "One-stop shop for all non-US stocks. Includes both developed and emerging markets.",
        },
        {
            "ticker": "VEA",
            "name": "Vanguard FTSE Developed Markets ETF",
            "expense_ratio": 0.05,
            "reason": "Developed markets only (Europe, Japan, Australia). Less volatile than including emerging markets.",
        },
    ],
    "International Emerging": [
        {
            "ticker": "VWO",
            "name": "Vanguard FTSE Emerging Markets ETF",
            "expense_ratio": 0.08,
            "reason": "Exposure to China, India, Brazil, Taiwan and other high-growth economies. Higher risk but higher growth potential.",
        },
    ],
    "US Mid/Small Cap": [
        {
            "ticker": "VO",
            "name": "Vanguard Mid-Cap ETF",
            "expense_ratio": 0.04,
            "reason": "Mid-sized US companies that are past startup phase but still have significant growth runway.",
        },
        {
            "ticker": "VB",
            "name": "Vanguard Small-Cap ETF",
            "expense_ratio": 0.05,
            "reason": "Small US companies with the highest growth potential. More volatile but historically outperforms large caps over long periods.",
        },
    ],
    "Sector/Thematic": [
        {
            "ticker": "VGT",
            "name": "Vanguard Information Technology ETF",
            "expense_ratio": 0.10,
            "reason": "Concentrated technology exposure. Higher growth potential but more volatile than broad market.",
        },
        {
            "ticker": "QQQ",
            "name": "Invesco QQQ (Nasdaq 100)",
            "expense_ratio": 0.20,
            "reason": "Top 100 non-financial Nasdaq stocks. Heavy tech tilt with proven long-term performance.",
        },
    ],
    "Cash / Money Market": [
        {
            "ticker": "VMFXX",
            "name": "Vanguard Federal Money Market Fund",
            "expense_ratio": 0.11,
            "reason": "Safe parking for cash allocation. Currently yields around 4-5% with near-zero risk. Keeps your money liquid for rebalancing.",
        },
    ],
}


class InvestmentQuestionnaire:
    """
    Collects user responses, scores risk tolerance, determines profile,
    and builds a recommended allocation with specific ETF suggestions.
    """

    def __init__(self):
        self.questions = QUESTIONS
        self.profiles = RISK_PROFILES
        self.etf_suggestions = ETF_SUGGESTIONS

    def get_questions(self) -> list:
        """Return all questions for the UI to render."""
        return [
            {
                "id": q["id"],
                "text": q["text"],
                "options": [
                    {"label": opt["label"], "value": i}
                    for i, opt in enumerate(q["options"])
                ],
            }
            for q in self.questions
        ]

    def score_responses(self, responses: dict) -> dict:
        """
        Score user responses and determine risk profile.

        Args:
            responses: {question_id: selected_option_index, ...}
                e.g., {"age": 1, "timeline": 4, "risk_reaction": 2, ...}

        Returns:
            Full assessment result with score, profile, allocation, and ETF picks
        """
        # ── Calculate weighted score ──
        raw_scores = {}
        total_weighted = 0
        total_weight = 0

        for question in self.questions:
            qid = question["id"]
            answer_index = responses.get(qid)

            if answer_index is None:
                continue

            if not (0 <= answer_index < len(question["options"])):
                continue

            selected = question["options"][answer_index]
            raw_score = selected["score"]
            weight = question["weight"]

            raw_scores[qid] = {
                "answer": selected["label"],
                "score": raw_score,
                "weight": weight,
                "weighted_score": raw_score * weight,
            }

            total_weighted += raw_score * weight
            total_weight += weight

        if total_weight == 0:
            return {"error": "No valid responses provided"}

        # Normalize to 0-100
        max_possible = 10 * total_weight  # Max score per question is 10
        normalized_score = round((total_weighted / max_possible) * 100, 1)

        # ── Determine risk profile ──
        profile_name = "Moderate"  # Default
        for name, profile in self.profiles.items():
            low, high = profile["score_range"]
            if low <= normalized_score <= high:
                profile_name = name
                break

        profile = self.profiles[profile_name]

        # ── Build recommended allocation with ETF picks ──
        allocation_with_etfs = {}
        for asset_class, percentage in profile["allocation"].items():
            etfs = self.etf_suggestions.get(asset_class, [])
            allocation_with_etfs[asset_class] = {
                "percentage": percentage,
                "etfs": etfs,
            }

        # ── Calculate suggested dollar amounts ──
        investment_amount = self._extract_investment_amount(responses)
        dollar_allocation = {}
        if investment_amount:
            for asset_class, data in allocation_with_etfs.items():
                dollar_allocation[asset_class] = round(
                    investment_amount * (data["percentage"] / 100), 2
                )

        return {
            "score": normalized_score,
            "profile_name": profile_name,
            "profile_description": profile["description"],
            "response_details": raw_scores,
            "allocation": allocation_with_etfs,
            "dollar_allocation": dollar_allocation,
            "investment_amount": investment_amount,
        }

    def _extract_investment_amount(self, responses: dict) -> float:
        """Extract approximate investment amount from questionnaire response."""
        amount_index = responses.get("investment_amount")
        if amount_index is None:
            return 0

        # Map option index to approximate dollar amount (midpoint of range)
        amount_map = {
            0: 500,  # Under $1,000
            1: 5000,  # $1,000 - $10,000
            2: 30000,  # $10,000 - $50,000
            3: 75000,  # $50,000 - $100,000
            4: 150000,  # Over $100,000
        }
        return amount_map.get(amount_index, 0)

    def format_for_llm(self, assessment: dict) -> str:
        """
        Format the full assessment into a text prompt for the LLM
        to generate personalized reasoning and advice.
        """
        lines = []
        lines.append(f"NEW INVESTOR RISK ASSESSMENT RESULTS:")
        lines.append(f"")
        lines.append(f"Risk Tolerance Score: {assessment['score']}/100")
        lines.append(f"Risk Profile: {assessment['profile_name']}")
        lines.append(f"Profile Description: {assessment['profile_description']}")
        lines.append(f"")

        lines.append(f"USER RESPONSES:")
        for qid, detail in assessment["response_details"].items():
            lines.append(
                f"  {qid}: {detail['answer']} (score: {detail['score']}/10, weight: {detail['weight']})"
            )

        lines.append(f"")
        lines.append(f"RECOMMENDED ALLOCATION:")
        for asset_class, data in assessment["allocation"].items():
            lines.append(f"  {asset_class}: {data['percentage']}%")
            for etf in data["etfs"]:
                dollar = ""
                if assessment.get("dollar_allocation", {}).get(asset_class):
                    dollar = f" (${assessment['dollar_allocation'][asset_class]:,.0f})"
                lines.append(f"    → {etf['ticker']} ({etf['name']}){dollar}")
                lines.append(
                    f"      Expense ratio: {etf['expense_ratio']}% | {etf['reason']}"
                )

        if assessment.get("investment_amount"):
            lines.append(f"")
            lines.append(
                f"TOTAL INVESTMENT AMOUNT: ${assessment['investment_amount']:,.0f}"
            )
            lines.append(f"")
            lines.append(f"DOLLAR ALLOCATION:")
            for asset_class, amount in assessment.get("dollar_allocation", {}).items():
                lines.append(f"  {asset_class}: ${amount:,.0f}")

        return "\n".join(lines)
