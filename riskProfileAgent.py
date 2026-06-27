"""
Risk Profile Agent (Slave)
Responsible for:
1. Parsing Plaid-format portfolio data (holdings + securities arrays)
2. Enriching holdings with sector, beta, market cap from the enrichment service
3. Running a deterministic risk scoring algorithm
4. Using the LLM to generate personalized insights

Pipeline:
  Plaid Data → Parse → Enrich → Score → LLM Insights → Output
"""

from baseAgent import BaseAgent
from stockEnrichment import StockEnrichmentService
from llmClient import OllamaClient


RISK_AGENT_SYSTEM_PROMPT = """You are a Portfolio Risk Analyst AI.

You receive a detailed portfolio analysis with:
- Risk score and classification
- Every holding with its sector, beta, gain/loss, and risk level
- Concentration metrics, sector breakdown, and scoring factors

Your job is to give SPECIFIC, PERSONALIZED insights about THIS portfolio.

STRICT RULES:
- Reference actual ticker symbols, sectors, and percentages from the data.
- Do NOT give generic advice. Every point must tie to specific holdings.
- Do NOT recommend buying or selling specific stocks.
- Keep response under 300 words.

Output format:

**Risk Profile**: [Very Conservative / Conservative / Moderate / Aggressive / Very Aggressive] (Score: X/100)

**Portfolio Strengths**:
- [Specific strength referencing actual holdings]
- [Another strength]

**Key Risks**:
- [Specific risk referencing actual holdings]
- [Another risk]

**Suggestions**:
- [Actionable suggestion based on portfolio gaps]
- [Another suggestion]
"""


class RiskProfileAgent(BaseAgent):
    """
    Evaluates a user's risk profile from Plaid-format portfolio data.
    Uses stock enrichment for financial metadata and LLM for insights.
    """

    def __init__(self, llm_client: OllamaClient):
        super().__init__(
            name="RiskProfileAgent",
            role="slave",
            llm_client=llm_client,
            system_prompt=RISK_AGENT_SYSTEM_PROMPT,
        )
        self.enrichment = StockEnrichmentService()

    def execute(self, task: dict) -> dict:
        """
        Evaluate portfolio risk from Plaid-format data.

        Args:
            task: {
                "query": "user's question (optional)",
                "portfolio": { plaid_response format with holdings + securities }
            }
        """
        portfolio = task.get("portfolio")
        if not portfolio:
            return {
                "success": False,
                "output": "No portfolio data provided.",
                "metadata": {"agent": self.name, "error": "no_portfolio"},
            }

        # Step 1: Parse Plaid data — join holdings with securities
        plaid_data = portfolio.get("plaid_response", portfolio)
        holdings = self._parse_plaid_holdings(plaid_data)

        if not holdings:
            return {
                "success": False,
                "output": "Could not parse portfolio holdings from Plaid data.",
                "metadata": {"agent": self.name, "error": "parse_failed"},
            }

        # Step 2: Enrich each holding with sector, beta, etc.
        enriched_holdings = self._enrich_holdings(holdings)

        # Step 3: Run deterministic risk scoring
        score_result = self._calculate_risk_score(enriched_holdings)

        # Step 4: Generate LLM insights
        insights = self._generate_insights(
            task.get("query", ""),
            score_result,
            enriched_holdings,
        )

        return {
            "success": True,
            "output": insights,
            "metadata": {
                "agent": self.name,
                "risk_level": score_result["risk_level"],
                "risk_score": score_result["score"],
                "total_holdings": len(enriched_holdings),
                "scoring_breakdown": score_result,
            },
        }

    # ─── Step 1: Parse Plaid Format ─────────────────────────────

    def _parse_plaid_holdings(self, plaid_data: dict) -> list:
        """
        Join Plaid's separate holdings[] and securities[] arrays
        into a unified list of positions.
        """
        holdings_raw = plaid_data.get("holdings", [])
        securities_raw = plaid_data.get("securities", [])

        # Build a lookup map: security_id → security details
        securities_map = {}
        for sec in securities_raw:
            securities_map[sec["security_id"]] = sec

        parsed = []
        for holding in holdings_raw:
            security_id = holding.get("security_id", "")
            security = securities_map.get(security_id, {})

            ticker = security.get("ticker_symbol")
            security_type = security.get("type", "unknown")

            # Skip cash holdings for risk analysis
            if security_type == "cash" or security.get("is_cash_equivalent"):
                continue

            quantity = holding.get("quantity", 0)
            cost_basis = holding.get("cost_basis", 0)
            current_price = holding.get("institution_price", 0)
            current_value = holding.get("institution_value", 0)

            # Calculate per-share avg price from total cost basis
            avg_price = cost_basis / quantity if quantity > 0 else 0
            gain_loss = current_value - cost_basis
            gain_loss_pct = (
                ((current_value - cost_basis) / cost_basis * 100)
                if cost_basis > 0
                else 0
            )

            parsed.append(
                {
                    "ticker": ticker,
                    "name": security.get("name", "Unknown"),
                    "security_type": security_type,
                    "quantity": quantity,
                    "avg_price": round(avg_price, 2),
                    "current_price": current_price,
                    "current_value": round(current_value, 2),
                    "cost_basis": round(cost_basis, 2),
                    "gain_loss": round(gain_loss, 2),
                    "gain_loss_pct": round(gain_loss_pct, 2),
                }
            )

        return parsed

    # ─── Step 2: Enrich Holdings ─────────────────────────────────

    def _enrich_holdings(self, holdings: list) -> list:
        """
        Add sector, beta, market cap, risk classification to each holding
        using the stock enrichment service.
        """
        tickers = [h["ticker"] for h in holdings if h["ticker"]]
        enrichments = self.enrichment.enrich_batch(tickers)

        for holding in holdings:
            ticker = holding.get("ticker")
            if ticker and ticker in enrichments:
                enrich_data = enrichments[ticker]
                holding["sector"] = enrich_data["sector"]
                holding["industry"] = enrich_data["industry"]
                holding["beta"] = enrich_data["beta"]
                holding["market_cap"] = enrich_data["market_cap"]
                holding["is_dividend"] = enrich_data["is_dividend"]
                holding["is_leveraged"] = enrich_data["is_leveraged"]
                holding["asset_class"] = enrich_data["asset_class"]
                holding["stock_risk"] = self.enrichment.get_risk_classification(
                    enrich_data
                )
            else:
                holding["sector"] = "Unknown"
                holding["industry"] = "Unknown"
                holding["beta"] = 1.5
                holding["market_cap"] = "unknown"
                holding["is_dividend"] = False
                holding["is_leveraged"] = False
                holding["asset_class"] = "equity"
                holding["stock_risk"] = "medium"

        return holdings

    # ─── Step 3: Risk Scoring Algorithm ──────────────────────────

    def _calculate_risk_score(self, holdings: list) -> dict:
        """
        Deterministic risk scoring. Same portfolio → same score, always.

        Factors (weighted):
        1. Weighted average beta           (30%) - portfolio volatility
        2. High-risk holdings allocation   (25%) - % in high-risk stocks
        3. Concentration risk              (15%) - top position size
        4. Sector concentration            (15%) - largest sector weight
        5. Speculative indicators          (15%) - leveraged ETFs, crypto, meme stocks

        Score 0-100:
          0-20  = Very Conservative
          21-40 = Conservative
          41-60 = Moderate
          61-80 = Aggressive
          81-100 = Very Aggressive
        """
        total_value = sum(h["current_value"] for h in holdings)
        if total_value == 0:
            return {"score": 50, "risk_level": "Moderate", "factors": {}}

        # ── Factor 1: Weighted Average Beta (0-100) ──
        weighted_beta = sum(
            (h["current_value"] / total_value) * h.get("beta", 1.0) for h in holdings
        )
        # Beta typically ranges 0-3.5, map to 0-100
        beta_score = min(100, (weighted_beta / 2.5) * 100)

        # ── Factor 2: High-Risk Allocation (0-100) ──
        risk_weights = {"low": 0, "medium": 0.4, "high": 1.0}
        high_risk_score = (
            sum(
                (h["current_value"] / total_value)
                * risk_weights.get(h.get("stock_risk", "medium"), 0.5)
                for h in holdings
            )
            * 100
        )

        # ── Factor 3: Concentration Risk (0-100) ──
        position_pcts = sorted(
            [(h["current_value"] / total_value * 100) for h in holdings],
            reverse=True,
        )
        top_pct = position_pcts[0] if position_pcts else 0
        top3_pct = sum(position_pcts[:3])
        # Top holding > 25% is risky, top3 > 50% is risky
        concentration_score = min(100, (top_pct * 2.0) + (top3_pct * 0.6))

        # ── Factor 4: Sector Concentration (0-100) ──
        sector_values = {}
        for h in holdings:
            s = h.get("sector", "Unknown")
            sector_values[s] = sector_values.get(s, 0) + h["current_value"]
        sector_pcts = sorted(
            [(v / total_value * 100) for v in sector_values.values()],
            reverse=True,
        )
        top_sector_pct = sector_pcts[0] if sector_pcts else 0
        num_sectors = len(sector_values)
        # 1-2 sectors = very concentrated, 6+ = well diversified
        sector_score = min(100, (top_sector_pct * 1.0) + max(0, (4 - num_sectors) * 15))

        # ── Factor 5: Speculative Indicators (0-100) ──
        leveraged_pct = (
            sum(h["current_value"] for h in holdings if h.get("is_leveraged"))
            / total_value
            * 100
        )
        crypto_pct = (
            sum(
                h["current_value"]
                for h in holdings
                if h.get("asset_class") == "crypto_adjacent"
            )
            / total_value
            * 100
        )
        small_cap_pct = (
            sum(
                h["current_value"]
                for h in holdings
                if h.get("market_cap") in ("small", "micro")
            )
            / total_value
            * 100
        )

        speculative_score = min(
            100,
            (leveraged_pct * 3.0)  # Leveraged ETFs heavily penalized
            + (crypto_pct * 2.0)  # Crypto-adjacent penalized
            + (small_cap_pct * 1.0),  # Small caps moderately penalized
        )

        # ── Weighted Final Score ──
        final_score = (
            beta_score * 0.30
            + high_risk_score * 0.25
            + concentration_score * 0.15
            + sector_score * 0.15
            + speculative_score * 0.15
        )
        final_score = round(min(100, max(0, final_score)), 1)

        # ── Classification ──
        if final_score <= 20:
            risk_level = "Very Conservative"
        elif final_score <= 40:
            risk_level = "Conservative"
        elif final_score <= 60:
            risk_level = "Moderate"
        elif final_score <= 80:
            risk_level = "Aggressive"
        else:
            risk_level = "Very Aggressive"

        # ── Build sector breakdown for metadata ──
        sector_breakdown = {
            s: round(v / total_value * 100, 1)
            for s, v in sorted(sector_values.items(), key=lambda x: -x[1])
        }

        return {
            "score": final_score,
            "risk_level": risk_level,
            "factors": {
                "weighted_beta": round(weighted_beta, 2),
                "beta_score": round(beta_score, 1),
                "high_risk_score": round(high_risk_score, 1),
                "concentration_score": round(concentration_score, 1),
                "sector_concentration_score": round(sector_score, 1),
                "speculative_score": round(speculative_score, 1),
            },
            "stats": {
                "total_value": round(total_value, 2),
                "num_holdings": len(holdings),
                "num_sectors": num_sectors,
                "top_holding": max(holdings, key=lambda h: h["current_value"])[
                    "ticker"
                ],
                "top_holding_pct": round(top_pct, 1),
                "top_sector": max(sector_values, key=sector_values.get),
                "top_sector_pct": round(top_sector_pct, 1),
                "leveraged_pct": round(leveraged_pct, 1),
                "crypto_pct": round(crypto_pct, 1),
                "dividend_pct": round(
                    sum(h["current_value"] for h in holdings if h.get("is_dividend"))
                    / total_value
                    * 100,
                    1,
                ),
                "losing_positions": sum(1 for h in holdings if h["gain_loss"] < 0),
            },
            "sector_breakdown": sector_breakdown,
        }

    # ─── Step 4: LLM Insights ────────────────────────────────────

    def _generate_insights(
        self, user_query: str, score_result: dict, holdings: list
    ) -> str:
        """Generate human-readable insights using the LLM."""
        total_value = score_result["stats"]["total_value"]

        # Build holdings summary for LLM
        holdings_lines = []
        for h in sorted(holdings, key=lambda x: x["current_value"], reverse=True):
            pct = round(h["current_value"] / total_value * 100, 1)
            holdings_lines.append(
                f"  {h['ticker']} ({h['name']}): ${h['current_value']:,.0f} ({pct}%) "
                f"| Sector: {h['sector']} | Beta: {h['beta']} | Risk: {h['stock_risk']} "
                f"| P/L: {h['gain_loss_pct']:+.1f}%"
            )

        # Build sector summary
        sector_lines = [
            f"  {sector}: {pct}%"
            for sector, pct in score_result["sector_breakdown"].items()
        ]

        factors = score_result["factors"]
        stats = score_result["stats"]

        prompt = f"""PORTFOLIO RISK EVALUATION RESULTS:

Risk Score: {score_result['score']}/100 → {score_result['risk_level']}

Scoring Factors (each 0-100, higher = riskier):
- Portfolio Beta Score: {factors['beta_score']} (weighted avg beta: {factors['weighted_beta']})
- High-Risk Holdings: {factors['high_risk_score']}
- Position Concentration: {factors['concentration_score']}
- Sector Concentration: {factors['sector_concentration_score']}
- Speculative Indicators: {factors['speculative_score']}

Portfolio Stats:
- Total Value: ${total_value:,.0f}
- Holdings: {stats['num_holdings']} stocks across {stats['num_sectors']} sectors
- Largest Position: {stats['top_holding']} at {stats['top_holding_pct']}%
- Top Sector: {stats['top_sector']} at {stats['top_sector_pct']}%
- Leveraged ETFs: {stats['leveraged_pct']}%
- Crypto-adjacent: {stats['crypto_pct']}%
- Dividend-paying: {stats['dividend_pct']}%
- Losing Positions: {stats['losing_positions']}

Sector Allocation:
{chr(10).join(sector_lines)}

All Holdings (by value):
{chr(10).join(holdings_lines)}

{f'User question: "{user_query}"' if user_query else ''}

Provide your analysis based ONLY on the data above."""

        return self._call_llm(prompt, temperature=0.2, max_tokens=800)
