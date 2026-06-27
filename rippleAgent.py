"""
Ripple Effect Agent (Slave)
═══════════════════════════════════════════════════════════════

Prototype implementation of Ring 1 Autonomous Financial Ripple Effect Discovery.
Given a raw financial event, discovers which entities are affected, through what
mechanism, in which direction, and with what confidence.

PIPELINE:
1. Event Parser (LLM)        → Classify event, extract source entity
2. Graph Discovery (Code)    → Find Ring 1 entities from knowledge graph
3. Ripple Reasoner (LLM)     → Reason about impact direction/mechanism per entity
4. Confidence Filter (Code)  → Score, rank, prune weak signals

ARCHITECTURAL PRINCIPLE:
LLM → Deterministic → LLM → Deterministic
Use LLMs for reasoning tasks, use code for systematic/structural tasks.

This agent demonstrates the feasibility of the AFRED concept described in the
PhD research proposal, operating as a Ring 1 prototype with a static knowledge graph.
"""

import json
import time
from typing import Optional

from baseAgent import BaseAgent
from llmClient import OllamaClient
from rippleKnowledgeGraph import FinancialKnowledgeGraph


# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPTS (Separate prompts for separate LLM tasks)
# ═══════════════════════════════════════════════════════════════

EVENT_PARSER_PROMPT = """You are a financial event parser. Given a raw financial event (news headline, press release, etc.), extract structured information.

Respond with ONLY a JSON object:
{
    "source_entity_ticker": "AAPL",
    "source_entity_name": "Apple Inc.",
    "event_type": "product_launch",
    "market_dynamic": "competitive_threat",
    "sentiment_for_source": "positive",
    "affected_segments": ["semiconductors", "laptops"],
    "magnitude": "major",
    "summary": "One sentence summary of the event's market significance"
}

EVENT TYPES (choose one):
- product_launch: New product, feature, or service announcement
- earnings_surprise: Quarterly results significantly above or below expectations
- regulatory_action: Government regulation, fine, antitrust action, policy change
- supply_disruption: Supply chain problem, shortage, factory shutdown
- management_change: CEO/executive departure, hiring, restructuring
- merger_acquisition: M&A announcement, takeover bid, merger completion
- pricing_change: Price increase/decrease, fee changes, subscription changes
- tech_breakthrough: Technical achievement, patent, research milestone
- partnership: New business partnership, strategic alliance, joint venture
- geopolitical: Trade war, sanctions, political event affecting markets

MARKET DYNAMICS (choose one):
- competitive_threat: Event threatens competitors' market position
- demand_increase: Event increases demand for related products/services
- demand_decrease: Event reduces demand for related products/services
- supply_constraint: Event restricts supply of something
- pricing_pressure: Event puts pressure on prices in the market
- regulatory_pressure: Event creates compliance burden or regulatory risk
- market_expansion: Event opens new market opportunities
- technology_shift: Event signals a shift in technology direction

MAGNITUDE: "major", "moderate", or "minor"

IMPORTANT:
- source_entity_ticker must be a real stock ticker
- If you don't know the exact ticker, use your best knowledge
- Be specific about affected_segments — list the specific product/market areas"""

RIPPLE_REASONER_PROMPT = """You are a financial causal reasoning engine. Given a financial event and an entity that may be affected, reason about the specific impact.

You will receive:
1. The parsed event (what happened)
2. An affected entity (found via relationship graph)
3. The relationship between the source and this entity

Your job: Reason about how THIS SPECIFIC EVENT affects THIS SPECIFIC ENTITY through THIS SPECIFIC RELATIONSHIP.

Respond with ONLY a JSON object:
{
    "direction": "negative",
    "mechanism": "Apple's M3 chip with 40% better performance directly threatens Intel's laptop processor market share, where Intel derives ~50% of Client Computing revenue",
    "confidence": "high",
    "confidence_reasoning": "Direct competitive overlap in laptop processors; Apple has been steadily gaining market share from Intel since Apple Silicon transition",
    "magnitude": "high",
    "time_horizon": "medium_term"
}

RULES:
- direction: "positive", "negative", or "mixed" (ONLY these three values)
- mechanism: MUST reference the specific event AND the specific company. No generic statements.
- confidence: "high", "medium", or "low"
- magnitude: "high", "moderate", or "low"
- time_horizon: "immediate" (days), "medium_term" (weeks), "long_term" (months+)
- For mixed signals, explain BOTH the positive and negative mechanisms
- Do NOT assume impact direction just from relationship type — reason about the SPECIFIC event"""

AGENT_SYSTEM_PROMPT = """You are a Financial Ripple Effect Discovery agent. You identify which companies are affected by financial events and explain the causal mechanisms. You produce structured, evidence-based analysis."""


# ═══════════════════════════════════════════════════════════════
# RIPPLE AGENT
# ═══════════════════════════════════════════════════════════════


class RippleAgent(BaseAgent):
    """
    Autonomous Ring 1 ripple effect discovery agent.

    Given a raw financial event, discovers affected entities,
    reasons about causal mechanisms, and produces a ranked impact set.
    """

    def __init__(self, llm_client: OllamaClient):
        super().__init__(
            name="RippleAgent",
            role="slave",
            llm_client=llm_client,
            system_prompt=AGENT_SYSTEM_PROMPT,
        )
        self.knowledge_graph = FinancialKnowledgeGraph()

    def execute(self, task: dict) -> dict:
        """
        Main pipeline: Event → Parse → Discover → Reason → Filter → Output.

        Args:
            task: {"query": "raw event text"}

        Returns:
            Standard agent response with ripple impact set in metadata
        """
        event_text = task.get("query", "")
        if not event_text:
            return {
                "success": False,
                "output": "No event text provided.",
                "metadata": {"agent": self.name, "error": "no_input"},
            }

        pipeline_start = time.time()
        timing = {}

        # ─── Stage 1: Parse Event (LLM) ──────────────────────
        t0 = time.time()
        parsed_event = self._parse_event(event_text)
        timing["parse_s"] = round(time.time() - t0, 2)

        if not parsed_event:
            return {
                "success": False,
                "output": "Failed to parse the financial event.",
                "metadata": {"agent": self.name, "error": "parse_failed"},
            }

        source_ticker = parsed_event.get("source_entity_ticker", "").upper()
        source_company = self.knowledge_graph.get_company(source_ticker)

        if not source_company:
            # Try fuzzy match
            name = parsed_event.get("source_entity_name", "")
            found = self.knowledge_graph.find_ticker(name)
            if found:
                source_ticker = found
                source_company = self.knowledge_graph.get_company(source_ticker)
            else:
                return {
                    "success": False,
                    "output": f"Source entity '{source_ticker}' not found in knowledge graph. "
                    f"Graph contains {self.knowledge_graph.get_stats()['total_companies']} companies.",
                    "metadata": {
                        "agent": self.name,
                        "error": "entity_not_found",
                        "parsed_event": parsed_event,
                    },
                }

        # ─── Stage 2: Graph Discovery (Deterministic) ─────────
        t0 = time.time()
        event_type = parsed_event.get("event_type", "product_launch")
        ring1_entities = self.knowledge_graph.get_ring1_entities(
            source_ticker, event_type
        )
        timing["discovery_s"] = round(time.time() - t0, 4)

        if not ring1_entities:
            return {
                "success": True,
                "output": f"No Ring 1 entities found for {source_ticker} ({event_type}). "
                "The knowledge graph may not have relationships for this entity/event type.",
                "metadata": {
                    "agent": self.name,
                    "parsed_event": parsed_event,
                    "entities_found": 0,
                },
            }

        # ─── Stage 3: Ripple Reasoning (LLM, per entity) ─────
        t0 = time.time()
        impact_set = []

        for entity in ring1_entities:
            reasoning = self._reason_about_impact(parsed_event, entity, event_text)
            if reasoning:
                impact_set.append(
                    {
                        **entity,
                        "direction": reasoning.get("direction", "mixed"),
                        "mechanism": reasoning.get("mechanism", ""),
                        "confidence": reasoning.get("confidence", "low"),
                        "confidence_reasoning": reasoning.get(
                            "confidence_reasoning", ""
                        ),
                        "impact_magnitude": reasoning.get("magnitude", "low"),
                        "time_horizon": reasoning.get("time_horizon", "medium_term"),
                    }
                )

        timing["reasoning_s"] = round(time.time() - t0, 2)

        # ─── Stage 4: Confidence Filtering (Deterministic) ────
        t0 = time.time()
        ranked_impacts = self._filter_and_rank(impact_set)
        timing["filter_s"] = round(time.time() - t0, 4)

        # ─── Format Output ────────────────────────────────────
        timing["total_s"] = round(time.time() - pipeline_start, 2)
        output_text = self._format_output(
            parsed_event, source_ticker, source_company, ranked_impacts
        )

        return {
            "success": True,
            "output": output_text,
            "metadata": {
                "agent": self.name,
                "mode": "ripple_discovery",
                "source_entity": source_ticker,
                "source_name": source_company["name"],
                "event_type": event_type,
                "parsed_event": parsed_event,
                "entities_discovered": len(ring1_entities),
                "entities_after_filter": len(ranked_impacts),
                "impact_set": ranked_impacts,
                "timing": timing,
            },
        }

    # ─── Stage 1: Event Parsing ──────────────────────────────

    def _parse_event(self, event_text: str) -> Optional[dict]:
        """Use LLM to parse raw event into structured representation."""
        prompt = f"""Parse this financial event:

"{event_text}"

Extract the source entity, event type, market dynamic, and other fields as specified."""

        raw = self.llm_client.generate(
            prompt=prompt,
            system=EVENT_PARSER_PROMPT,
            temperature=0.1,
            max_tokens=300,
        )

        return self._extract_json(raw)

    # ─── Stage 3: Ripple Reasoning ───────────────────────────

    def _reason_about_impact(
        self, parsed_event: dict, entity: dict, raw_event: str
    ) -> Optional[dict]:
        """Use LLM to reason about impact on a specific entity."""
        prompt = f"""FINANCIAL EVENT:
{raw_event}

Event Type: {parsed_event.get('event_type', 'unknown')}
Source Entity: {parsed_event.get('source_entity_ticker', '?')} ({parsed_event.get('source_entity_name', '?')})
Market Dynamic: {parsed_event.get('market_dynamic', 'unknown')}
Source Sentiment: {parsed_event.get('sentiment_for_source', 'unknown')}

AFFECTED ENTITY TO ANALYZE:
Ticker: {entity['ticker']}
Name: {entity['name']}
Sector: {entity['sector']}
Relationship to Source: {entity['relationship']}
Relationship Strength: {entity['strength']}
Context: {entity['context']}
Revenue Exposure: {entity.get('revenue_exposure', 0) * 100:.0f}% of revenue tied to this relationship

Reason about how this specific event impacts {entity['name']} through their {entity['relationship']} relationship with {parsed_event.get('source_entity_name', 'the source')}."""

        raw = self.llm_client.generate(
            prompt=prompt,
            system=RIPPLE_REASONER_PROMPT,
            temperature=0.2,
            max_tokens=300,
        )

        return self._extract_json(raw)

    # ─── Stage 4: Confidence Filtering & Ranking ─────────────

    def _filter_and_rank(self, impact_set: list) -> list:
        """
        Apply confidence scoring, filter weak signals, and rank by actionability.

        Scoring formula:
        score = (strength_weight * 0.3) + (confidence_weight * 0.3) +
                (magnitude_weight * 0.2) + (revenue_weight * 0.2)

        This is deterministic — no LLM involved.
        """
        strength_scores = {"critical": 1.0, "major": 0.7, "moderate": 0.4, "minor": 0.2}
        confidence_scores = {"high": 1.0, "medium": 0.6, "low": 0.3}
        magnitude_scores = {"high": 1.0, "moderate": 0.6, "low": 0.3}

        scored = []
        for impact in impact_set:
            strength_w = strength_scores.get(impact.get("strength", "minor"), 0.2)
            confidence_w = confidence_scores.get(impact.get("confidence", "low"), 0.3)
            magnitude_w = magnitude_scores.get(
                impact.get("impact_magnitude", "low"), 0.3
            )

            # Revenue exposure: normalize 0-1 (cap at 0.5 = 50%)
            revenue_w = min(1.0, impact.get("revenue_exposure", 0) * 2)

            composite = (
                strength_w * 0.30
                + confidence_w * 0.30
                + magnitude_w * 0.20
                + revenue_w * 0.20
            )

            impact["composite_score"] = round(composite, 3)
            scored.append(impact)

        # Sort by composite score descending
        scored.sort(key=lambda x: x["composite_score"], reverse=True)

        # Prune entries with very low scores (< 0.25)
        filtered = [s for s in scored if s["composite_score"] >= 0.25]

        return filtered

    # ─── Output Formatting ───────────────────────────────────

    def _format_output(
        self,
        parsed_event: dict,
        source_ticker: str,
        source_company: dict,
        impacts: list,
    ) -> str:
        """Format the impact set into readable output."""
        lines = []
        lines.append(f"**RIPPLE EFFECT ANALYSIS**")
        lines.append(f"**Event**: {parsed_event.get('summary', 'Financial event')}")
        lines.append(f"**Source**: {source_ticker} ({source_company['name']})")
        lines.append(
            f"**Event Type**: {parsed_event.get('event_type', 'unknown')} | "
            f"**Magnitude**: {parsed_event.get('magnitude', 'unknown')}"
        )
        lines.append(f"**Entities Discovered**: {len(impacts)} Ring 1 impacts")
        lines.append("")

        if not impacts:
            lines.append("No significant Ring 1 impacts identified.")
            return "\n".join(lines)

        # Group by direction
        positive = [i for i in impacts if i["direction"] == "positive"]
        negative = [i for i in impacts if i["direction"] == "negative"]
        mixed = [i for i in impacts if i["direction"] == "mixed"]

        if negative:
            lines.append("**NEGATIVELY AFFECTED:**")
            for i in negative:
                lines.append(
                    f"  {i['ticker']} ({i['name']}) — Score: {i['composite_score']:.2f}"
                )
                lines.append(f"    Relationship: {i['relationship']} ({i['strength']})")
                lines.append(f"    Mechanism: {i['mechanism']}")
                lines.append(
                    f"    Confidence: {i['confidence']} | Magnitude: {i['impact_magnitude']} | Horizon: {i['time_horizon']}"
                )
                lines.append("")

        if positive:
            lines.append("**POSITIVELY AFFECTED:**")
            for i in positive:
                lines.append(
                    f"  {i['ticker']} ({i['name']}) — Score: {i['composite_score']:.2f}"
                )
                lines.append(f"    Relationship: {i['relationship']} ({i['strength']})")
                lines.append(f"    Mechanism: {i['mechanism']}")
                lines.append(
                    f"    Confidence: {i['confidence']} | Magnitude: {i['impact_magnitude']} | Horizon: {i['time_horizon']}"
                )
                lines.append("")

        if mixed:
            lines.append("**MIXED / UNCERTAIN:**")
            for i in mixed:
                lines.append(
                    f"  {i['ticker']} ({i['name']}) — Score: {i['composite_score']:.2f}"
                )
                lines.append(f"    Relationship: {i['relationship']} ({i['strength']})")
                lines.append(f"    Mechanism: {i['mechanism']}")
                lines.append(
                    f"    Confidence: {i['confidence']} | Magnitude: {i['impact_magnitude']} | Horizon: {i['time_horizon']}"
                )
                lines.append("")

        return "\n".join(lines)

    # ─── Utilities ───────────────────────────────────────────

    def _extract_json(self, raw: str) -> Optional[dict]:
        """Extract JSON from LLM response, handling markdown fences and preamble."""
        try:
            cleaned = raw.strip()
            # Remove markdown fences
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0]
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0]

            # Find JSON object
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(cleaned[start:end])
        except (json.JSONDecodeError, ValueError, IndexError):
            pass
        return None
