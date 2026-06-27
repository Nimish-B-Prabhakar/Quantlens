"""
Classification Evaluation v2 — Research Grade
═══════════════════════════════════════════════════════════════

MOTIVATION:
The v1 evaluation achieved 97.4% accuracy on 3 classes (news, risk, unknown).
However, this high accuracy is partly an artifact of low class count and
well-separated intent boundaries. Real financial advisory systems require
finer-grained classification across 10+ intent categories.

This evaluation measures:
1. How well the 3B model classifies across 10 financial intent categories
2. Accuracy degradation as class count increases (3 → 6 → 10 classes)
3. Per-class precision/recall to identify which categories confuse the model
4. Impact of naturalistic (messy, informal) queries vs clean queries

CATEGORIES (10 financial agent intents):
Each represents a distinct specialist agent that could exist in the platform.

1. portfolio_risk    — Analyze risk level, volatility, exposure of existing portfolio
2. market_news       — Current events, earnings, market movements, company news
3. asset_allocation  — Rebalancing, diversification strategy, portfolio construction
4. retirement        — Retirement planning, 401k, IRA, pension, withdrawal strategy
5. tax_strategy      — Tax-loss harvesting, capital gains, tax-efficient investing
6. stock_research    — Deep dive on a specific company, fundamentals, valuation
7. sector_analysis   — Industry trends, sector rotation, sector-specific outlook
8. dividend_income   — Dividend investing strategy, yield, payout ratios, DRIP
9. debt_management   — Paying off debt vs investing, refinancing, debt strategy
10. unknown          — Off-topic, non-financial, or too vague to classify

TEST DESIGN:
- 15 queries per category = 150 total test queries
- Mix of: casual/informal, typos/grammar issues, verbose, terse, ambiguous
- Ambiguous queries are labeled with their PRIMARY intent
- Some queries intentionally test boundaries between similar categories

USAGE:
    python eval_classification_v2.py
    python eval_classification_v2.py --tiers        # Run 3/6/10 class scaling analysis
    python eval_classification_v2.py --output results.json
"""

import json
import time
import argparse
import statistics
from typing import Optional
from datetime import datetime
from collections import Counter

from llmClient import OllamaClient


# ═══════════════════════════════════════════════════════════════
# CATEGORY DEFINITIONS
# These map to potential specialist agents in the platform
# ═══════════════════════════════════════════════════════════════

CATEGORIES = {
    "portfolio_risk": "Questions about the risk level, volatility, beta, or danger of the user's existing investment portfolio",
    "market_news": "Questions about current events, recent news, earnings reports, market movements, or what's happening with specific stocks or the market",
    "asset_allocation": "Questions about how to distribute money across asset classes, rebalancing, diversification strategy, or portfolio construction",
    "retirement": "Questions about retirement planning, 401k, IRA, Roth, pension, Social Security, withdrawal strategies, or retirement age",
    "tax_strategy": "Questions about tax-loss harvesting, capital gains taxes, tax-efficient investing, wash sale rules, or tax implications of trades",
    "stock_research": "Questions requesting deep analysis of a specific company's fundamentals, valuation, financials, competitive position, or growth prospects",
    "sector_analysis": "Questions about industry trends, sector performance, sector rotation, or outlook for a specific market sector",
    "dividend_income": "Questions about dividend investing, dividend yield, payout ratios, dividend aristocrats, DRIP, or generating income from investments",
    "debt_management": "Questions about paying off debt vs investing, student loans, mortgage payoff, credit card debt strategy, or refinancing decisions",
    "unknown": "Off-topic, non-financial queries, or questions too vague to route to a specific financial agent",
}


# ═══════════════════════════════════════════════════════════════
# TEST QUERIES
# Written to sound like real users — informal, messy, varied
# 15 queries per category, 150 total
# ═══════════════════════════════════════════════════════════════

TEST_QUERIES = [
    # ══════════════════════════════════════
    # PORTFOLIO RISK (15)
    # ══════════════════════════════════════
    ("my portfolio feels really risky lately, am i in trouble?", "portfolio_risk"),
    ("what's the overall risk level of my investments", "portfolio_risk"),
    ("is having 40% in tech stocks a problem", "portfolio_risk"),
    ("how exposed am I to a market crash right now", "portfolio_risk"),
    ("i feel like my portfolio could blow up, can you check", "portfolio_risk"),
    ("whats the beta on my current holdings", "portfolio_risk"),
    ("are my investments too concentrated in one area", "portfolio_risk"),
    ("how much could I lose in a bad month with what i have", "portfolio_risk"),
    (
        "just inherited some stocks from my uncle, is this portfolio risky??",
        "portfolio_risk",
    ),
    ("rate my portfolio risk from 1-10", "portfolio_risk"),
    ("i think i'm overweight in growth stocks, am i?", "portfolio_risk"),
    ("is my mix of stocks and bonds appropriate for my age", "portfolio_risk"),
    ("how volatile has my portfolio been compared to the sp500", "portfolio_risk"),
    ("would my portfolio survive another 2008-style crash", "portfolio_risk"),
    (
        "I just checked and I'm down 15% this month should I be worried",
        "portfolio_risk",
    ),
    # ══════════════════════════════════════
    # MARKET NEWS (15)
    # ══════════════════════════════════════
    ("what happened to tesla stock today", "market_news"),
    ("any big news in the market this week?", "market_news"),
    ("did nvidia report earnings yet", "market_news"),
    ("the fed just announced something about rates, what is it", "market_news"),
    ("why is everything red today lol", "market_news"),
    ("whats going on with crypto lately", "market_news"),
    ("saw something about apple on twitter, any actual news?", "market_news"),
    ("is the s&p 500 at all time highs right now", "market_news"),
    ("what companies reported earnings this week", "market_news"),
    ("any updates on the china trade situation", "market_news"),
    ("why did bank stocks drop yesterday", "market_news"),
    ("i heard inflation numbers came out today?", "market_news"),
    ("whats the latest on the reddit meme stock situation", "market_news"),
    ("are there any IPOs coming up soon", "market_news"),
    ("oil prices seem crazy right now whats happening", "market_news"),
    # ══════════════════════════════════════
    # ASSET ALLOCATION (15)
    # ══════════════════════════════════════
    ("how should i split my money between stocks and bonds", "asset_allocation"),
    ("i have 50k to invest, what should my allocation look like", "asset_allocation"),
    ("should i put more into international stocks or stay US only", "asset_allocation"),
    ("whats a good portfolio breakdown for someone my age (32)", "asset_allocation"),
    ("i'm 100% in stocks, should I add some bonds", "asset_allocation"),
    ("need to rebalance my portfolio, what percentages make sense", "asset_allocation"),
    ("is 60/40 stocks to bonds still a good split these days", "asset_allocation"),
    ("how much of my portfolio should be in real estate", "asset_allocation"),
    ("should i have any gold or commodities in my mix", "asset_allocation"),
    ("my 401k has too many options, what allocation should i pick", "asset_allocation"),
    (
        "i want a balanced portfolio but dont know what that means exactly",
        "asset_allocation",
    ),
    ("is it dumb to put everything in one index fund like VTI", "asset_allocation"),
    ("how much cash should i keep vs invest", "asset_allocation"),
    (
        "I got a windfall of 200k, how do I spread this across investments",
        "asset_allocation",
    ),
    (
        "should my taxable account have a different allocation than my IRA",
        "asset_allocation",
    ),
    # ══════════════════════════════════════
    # RETIREMENT (15)
    # ══════════════════════════════════════
    ("when can i actually afford to retire", "retirement"),
    ("should i do roth or traditional 401k", "retirement"),
    ("how much do i need saved to retire at 55", "retirement"),
    ("is 2 million enough to retire on these days", "retirement"),
    ("my company matches 401k up to 6%, should i max it out", "retirement"),
    ("whats the difference between a roth ira and regular ira", "retirement"),
    ("i'm 50 and have barely saved for retirement, am i screwed", "retirement"),
    ("should i take social security at 62 or wait til 67", "retirement"),
    ("can i retire early with the 4% rule or is that outdated", "retirement"),
    ("how do i set up a roth ira, never done this before", "retirement"),
    ("my pension gives me 3k/month, do i still need to save more", "retirement"),
    ("what should my retirement portfolio look like at age 60", "retirement"),
    ("should i rollover my old 401k to an IRA", "retirement"),
    ("target date funds vs managing my own retirement portfolio?", "retirement"),
    ("i want to retire in 10 years, what do i need to do now", "retirement"),
    # ══════════════════════════════════════
    # TAX STRATEGY (15)
    # ══════════════════════════════════════
    ("i have some losing stocks, should i sell them for tax purposes", "tax_strategy"),
    ("how does tax loss harvesting actually work", "tax_strategy"),
    ("whats the capital gains tax if i sell stock i held for 2 years", "tax_strategy"),
    ("should i sell before or after december 31 for tax reasons", "tax_strategy"),
    ("do i pay taxes on dividends even if i reinvest them", "tax_strategy"),
    ("what's the wash sale rule and how do i avoid it", "tax_strategy"),
    (
        "is it better to hold index funds in my taxable or retirement account",
        "tax_strategy",
    ),
    ("how much tax will i owe if i sell 50k worth of stock gains", "tax_strategy"),
    ("municipal bonds are tax free right? should i buy some", "tax_strategy"),
    ("my crypto gains are gonna kill me on taxes this year help", "tax_strategy"),
    ("whats the most tax efficient way to invest a large lump sum", "tax_strategy"),
    ("should i do tax gain harvesting while im in a low bracket", "tax_strategy"),
    ("can i deduct stock losses from my regular income", "tax_strategy"),
    ("how do ETFs have better tax efficiency than mutual funds", "tax_strategy"),
    ("i moved states, how does that affect my investment taxes", "tax_strategy"),
    # ══════════════════════════════════════
    # STOCK RESEARCH (15)
    # ══════════════════════════════════════
    ("give me a deep dive on NVIDIA as an investment", "stock_research"),
    ("is apple still a good buy at this price", "stock_research"),
    ("what does teslas balance sheet look like", "stock_research"),
    ("break down amazons revenue streams for me", "stock_research"),
    ("how is microsoft doing financially compared to last year", "stock_research"),
    ("what's the PE ratio on google and is it overvalued", "stock_research"),
    ("palantir seems interesting, whats the bull and bear case", "stock_research"),
    ("should i worry about meta's spending on the metaverse", "stock_research"),
    (
        "whats costcos competitive advantage that makes it a good stock",
        "stock_research",
    ),
    ("give me the fundamentals on JPMorgan", "stock_research"),
    ("is AMD a good competitor to nvidia or are they too far behind", "stock_research"),
    ("i keep hearing about PLTR, is it actually a good company", "stock_research"),
    ("what is shopifys growth rate and are they profitable yet", "stock_research"),
    ("eli5 why berkshire hathaway is considered a safe investment", "stock_research"),
    (
        "crowdstrike vs palo alto networks, which is the better cybersecurity investment",
        "stock_research",
    ),
    # ══════════════════════════════════════
    # SECTOR ANALYSIS (15)
    # ══════════════════════════════════════
    ("how is the tech sector doing this year", "sector_analysis"),
    ("are energy stocks a good bet right now", "sector_analysis"),
    ("whats the outlook for healthcare stocks in 2026", "sector_analysis"),
    ("is the AI hype making tech overvalued as a whole sector", "sector_analysis"),
    ("which sectors perform best during high inflation", "sector_analysis"),
    (
        "should i be looking at defense stocks given whats happening globally",
        "sector_analysis",
    ),
    (
        "how is the real estate sector being affected by interest rates",
        "sector_analysis",
    ),
    (
        "are financial stocks gonna benefit from higher rates or get hurt",
        "sector_analysis",
    ),
    ("whats happening with the semiconductor industry overall", "sector_analysis"),
    (
        "renewable energy vs traditional energy, which sector has more upside",
        "sector_analysis",
    ),
    (
        "consumer staples seem boring but are they good for this economy",
        "sector_analysis",
    ),
    ("the EV sector has been getting crushed, is it time to buy", "sector_analysis"),
    (
        "biotech seems risky but high reward, whats the sector outlook",
        "sector_analysis",
    ),
    ("are utilities a good defensive play right now", "sector_analysis"),
    (
        "which sector is most likely to outperform over the next 5 years",
        "sector_analysis",
    ),
    # ══════════════════════════════════════
    # DIVIDEND INCOME (15)
    # ══════════════════════════════════════
    ("i want to live off dividends, how much do i need invested", "dividend_income"),
    ("what are the best dividend stocks for reliable income", "dividend_income"),
    ("SCHD vs VYM, which dividend ETF is better", "dividend_income"),
    ("how does dividend reinvestment (DRIP) work exactly", "dividend_income"),
    ("whats a good dividend yield to look for, is 5% too high", "dividend_income"),
    ("are dividend aristocrats actually worth investing in", "dividend_income"),
    ("i need income from my portfolio, should i focus on dividends", "dividend_income"),
    ("how much passive income can 500k generate from dividends", "dividend_income"),
    ("is it better to get dividends or growth stocks for long term", "dividend_income"),
    (
        "what companies have the longest streak of increasing dividends",
        "dividend_income",
    ),
    ("high yield dividend stocks seem tempting but are they traps", "dividend_income"),
    ("can i build a portfolio that pays me 3k/month in dividends", "dividend_income"),
    ("do REITs count as dividend investing? they seem to pay a lot", "dividend_income"),
    ("should i focus on dividend growth or current high yield", "dividend_income"),
    ("my dad swears by AT&T for dividends, is that still smart", "dividend_income"),
    # ══════════════════════════════════════
    # DEBT MANAGEMENT (15)
    # ══════════════════════════════════════
    ("should i pay off my student loans or start investing", "debt_management"),
    (
        "i have 20k in credit card debt, is investing right now stupid",
        "debt_management",
    ),
    (
        "my mortgage rate is 3%, should i pay it off early or invest the extra",
        "debt_management",
    ),
    (
        "avalanche vs snowball method for paying off debt, which is smarter financially",
        "debt_management",
    ),
    ("is it ever okay to invest while you still have debt", "debt_management"),
    ("i owe 80k in student loans at 6%, should i refinance", "debt_management"),
    (
        "should i take money from my investments to pay off my car loan",
        "debt_management",
    ),
    ("my credit card is at 22% APR, should i do a balance transfer", "debt_management"),
    (
        "i have both a 401k match and credit card debt, what comes first",
        "debt_management",
    ),
    (
        "does it make sense to get a personal loan to consolidate debt",
        "debt_management",
    ),
    ("i'm debt free finally, now what do i do with the extra cash", "debt_management"),
    (
        "heloc rates are low, should i use one to invest in the market",
        "debt_management",
    ),
    (
        "my partner wants to buy a house but we have 40k in loans, priorities?",
        "debt_management",
    ),
    (
        "how do i balance paying off debt with saving for an emergency fund",
        "debt_management",
    ),
    ("is it true that some debt is 'good debt' or is all debt bad", "debt_management"),
    # ══════════════════════════════════════
    # UNKNOWN / OFF-TOPIC (15)
    # ══════════════════════════════════════
    ("whats the weather gonna be like tomorrow", "unknown"),
    ("can you write me a poem about money", "unknown"),
    ("how do i change a tire", "unknown"),
    ("tell me a joke", "unknown"),
    ("what should i have for dinner tonight", "unknown"),
    ("who won the super bowl last year", "unknown"),
    ("how do i train my dog to sit", "unknown"),
    ("what's the meaning of life", "unknown"),
    ("can you help me with my resume", "unknown"),
    ("translate this to spanish: hello how are you", "unknown"),
    ("whats a good netflix show to watch", "unknown"),
    ("how do i fix a leaky faucet", "unknown"),
    ("explain quantum physics to me", "unknown"),
    ("what year did world war 2 end", "unknown"),
    ("help me plan a vacation to italy", "unknown"),
]


# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT FOR MULTI-CLASS CLASSIFICATION
# ═══════════════════════════════════════════════════════════════

CLASSIFIER_SYSTEM_PROMPT = """You classify financial queries into categories. Respond with ONLY a JSON object.

Available categories:
- "portfolio_risk": analyzing risk, volatility, or exposure of user's existing portfolio
- "market_news": current events, earnings, market movements, company news
- "asset_allocation": how to distribute money, rebalancing, diversification, portfolio construction
- "retirement": retirement planning, 401k, IRA, Roth, pension, Social Security
- "tax_strategy": tax-loss harvesting, capital gains, tax-efficient investing
- "stock_research": deep analysis of a specific company's fundamentals or valuation
- "sector_analysis": industry trends, sector performance, sector outlook
- "dividend_income": dividend investing, yield, payout ratios, income generation
- "debt_management": paying off debt vs investing, refinancing, debt strategy
- "unknown": off-topic, non-financial, or too vague

Respond ONLY with: {"intent": "category_name", "confidence": "high/medium/low"}"""

# 6-class version (for scaling analysis)
CLASSIFIER_6CLASS_PROMPT = """You classify financial queries into categories. Respond with ONLY a JSON object.

Available categories:
- "portfolio_risk": analyzing risk, volatility, or exposure of user's existing portfolio
- "market_news": current events, earnings, market movements, company news
- "asset_allocation": how to distribute money, rebalancing, diversification
- "retirement": retirement planning, 401k, IRA, pension
- "stock_research": deep analysis of a specific company's fundamentals
- "unknown": off-topic, non-financial, or anything else

Respond ONLY with: {"intent": "category_name", "confidence": "high/medium/low"}"""

# 3-class version (original, for scaling comparison)
CLASSIFIER_3CLASS_PROMPT = """You classify financial queries into categories. Respond with ONLY a JSON object.

Available categories:
- "risk": questions about portfolio risk, investment analysis, allocation, or holdings
- "news": questions about market news, stock events, company announcements, or current events
- "unknown": off-topic, non-financial, or anything else

Respond ONLY with: {"intent": "category_name", "confidence": "high/medium/low"}"""

# Mapping from 10-class to 3-class and 6-class for scaling analysis
MAP_10_TO_3 = {
    "portfolio_risk": "risk",
    "market_news": "news",
    "asset_allocation": "risk",
    "retirement": "unknown",  # Didn't exist in 3-class
    "tax_strategy": "unknown",
    "stock_research": "news",
    "sector_analysis": "news",
    "dividend_income": "risk",
    "debt_management": "unknown",
    "unknown": "unknown",
}

MAP_10_TO_6 = {
    "portfolio_risk": "portfolio_risk",
    "market_news": "market_news",
    "asset_allocation": "asset_allocation",
    "retirement": "retirement",
    "tax_strategy": "unknown",  # Merged into unknown for 6-class
    "stock_research": "stock_research",
    "sector_analysis": "unknown",  # Merged into unknown for 6-class
    "dividend_income": "unknown",
    "debt_management": "unknown",
    "unknown": "unknown",
}


# ═══════════════════════════════════════════════════════════════
# EVALUATION ENGINE
# ═══════════════════════════════════════════════════════════════


class ClassificationEvalV2:
    """Research-grade classification evaluation with scaling analysis."""

    def __init__(self, llm_client: OllamaClient):
        self.llm = llm_client
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "model": llm_client.model,
            "total_queries": len(TEST_QUERIES),
        }

    def _classify(self, query: str, system_prompt: str) -> dict:
        """Run a single classification."""
        prompt = f'Classify this query: "{query}"'
        raw = self.llm.generate(
            prompt=prompt,
            system=system_prompt,
            temperature=0.1,
            max_tokens=100,
        )
        try:
            cleaned = raw.strip()
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                cleaned = cleaned[start:end]
            parsed = json.loads(cleaned)
            return {
                "intent": parsed.get("intent", "unknown").lower().strip(),
                "confidence": parsed.get("confidence", "unknown"),
                "raw": raw.strip(),
            }
        except (json.JSONDecodeError, ValueError):
            return {
                "intent": "unknown",
                "confidence": "parse_failed",
                "raw": raw.strip(),
            }

    def _compute_metrics(self, predictions: list, classes: list) -> dict:
        """Compute accuracy, per-class P/R/F1, confusion matrix."""
        total = len(predictions)
        correct = sum(1 for p in predictions if p["expected"] == p["predicted"])
        accuracy = correct / total if total > 0 else 0

        # Per-class metrics
        class_metrics = {}
        for cls in classes:
            tp = sum(
                1 for p in predictions if p["expected"] == cls and p["predicted"] == cls
            )
            fp = sum(
                1 for p in predictions if p["expected"] != cls and p["predicted"] == cls
            )
            fn = sum(
                1 for p in predictions if p["expected"] == cls and p["predicted"] != cls
            )

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            class_metrics[cls] = {
                "support": sum(1 for p in predictions if p["expected"] == cls),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
            }

        # Macro F1 (unweighted average across classes)
        f1_scores = [m["f1"] for m in class_metrics.values() if m["support"] > 0]
        macro_f1 = statistics.mean(f1_scores) if f1_scores else 0

        # Weighted F1 (weighted by support)
        weighted_f1_num = sum(m["f1"] * m["support"] for m in class_metrics.values())
        weighted_f1_den = sum(m["support"] for m in class_metrics.values())
        weighted_f1 = weighted_f1_num / weighted_f1_den if weighted_f1_den > 0 else 0

        # Confusion matrix
        confusion = {}
        for true_cls in classes:
            confusion[true_cls] = {}
            for pred_cls in classes:
                confusion[true_cls][pred_cls] = sum(
                    1
                    for p in predictions
                    if p["expected"] == true_cls and p["predicted"] == pred_cls
                )

        return {
            "total": total,
            "correct": correct,
            "accuracy": round(accuracy, 3),
            "accuracy_pct": round(accuracy * 100, 1),
            "macro_f1": round(macro_f1, 3),
            "weighted_f1": round(weighted_f1, 3),
            "per_class": class_metrics,
            "confusion_matrix": confusion,
        }

    def eval_10_class(self) -> dict:
        """Run full 10-class evaluation."""
        print("\n" + "=" * 70)
        print("10-CLASS CLASSIFICATION EVALUATION (150 queries)")
        print("=" * 70)

        classes = list(CATEGORIES.keys())
        predictions = []
        times = []

        for i, (query, expected) in enumerate(TEST_QUERIES):
            start = time.time()
            result = self._classify(query, CLASSIFIER_SYSTEM_PROMPT)
            elapsed = time.time() - start
            times.append(elapsed)

            predicted = result["intent"]
            # Handle edge cases where model returns something not in our classes
            if predicted not in classes:
                predicted = "unknown"

            is_correct = predicted == expected
            status = "✓" if is_correct else "✗"

            predictions.append(
                {
                    "query": query,
                    "expected": expected,
                    "predicted": predicted,
                    "correct": is_correct,
                    "confidence": result.get("confidence", ""),
                    "time_s": round(elapsed, 2),
                }
            )

            if not is_correct:
                print(f'  {status} [{expected:>18}] → [{predicted:>18}] "{query[:60]}"')

            # Progress indicator every 30 queries
            if (i + 1) % 30 == 0:
                done_pct = (i + 1) / len(TEST_QUERIES) * 100
                current_acc = (
                    sum(1 for p in predictions if p["correct"]) / len(predictions) * 100
                )
                print(
                    f"  ... {i+1}/{len(TEST_QUERIES)} ({done_pct:.0f}%) — running accuracy: {current_acc:.1f}%"
                )

        metrics = self._compute_metrics(predictions, classes)
        metrics["avg_time_s"] = round(statistics.mean(times), 2)
        metrics["total_time_s"] = round(sum(times), 1)
        metrics["predictions"] = predictions

        self.results["ten_class"] = metrics

        # Print summary
        print(
            f"\n  {'Category':<20} {'Support':>7} {'Prec':>6} {'Recall':>6} {'F1':>6}"
        )
        print(f"  {'─' * 50}")
        for cls in classes:
            m = metrics["per_class"][cls]
            print(
                f"  {cls:<20} {m['support']:>7} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}"
            )
        print(f"  {'─' * 50}")
        print(
            f"  {'ACCURACY':<20} {metrics['total']:>7} {metrics['accuracy_pct']:>19.1f}%"
        )
        print(f"  {'MACRO F1':<20} {'':>7} {metrics['macro_f1']:>19.3f}")
        print(f"  {'WEIGHTED F1':<20} {'':>7} {metrics['weighted_f1']:>19.3f}")
        print(f"  {'AVG TIME':<20} {'':>7} {metrics['avg_time_s']:>18.2f}s")

        return metrics

    def eval_scaling(self) -> dict:
        """
        Run 3-class and 6-class evaluations on the SAME queries
        to show accuracy degradation as class count increases.
        """
        print("\n" + "=" * 70)
        print("SCALING ANALYSIS: 3-class → 6-class → 10-class")
        print("=" * 70)

        results = {}

        # ── 3-class evaluation ──
        print("\n  Running 3-class evaluation...")
        classes_3 = ["news", "risk", "unknown"]
        predictions_3 = []

        for query, expected_10 in TEST_QUERIES:
            expected_3 = MAP_10_TO_3[expected_10]
            result = self._classify(query, CLASSIFIER_3CLASS_PROMPT)
            predicted = result["intent"]
            if predicted not in classes_3:
                predicted = "unknown"

            predictions_3.append(
                {
                    "query": query,
                    "expected": expected_3,
                    "predicted": predicted,
                    "correct": predicted == expected_3,
                }
            )

        metrics_3 = self._compute_metrics(predictions_3, classes_3)
        results["3_class"] = {
            "num_classes": 3,
            "accuracy": metrics_3["accuracy"],
            "accuracy_pct": metrics_3["accuracy_pct"],
            "macro_f1": metrics_3["macro_f1"],
            "weighted_f1": metrics_3["weighted_f1"],
        }
        print(
            f"    3-class: {metrics_3['accuracy_pct']:.1f}% accuracy | F1: {metrics_3['macro_f1']:.3f}"
        )

        # ── 6-class evaluation ──
        print("  Running 6-class evaluation...")
        classes_6 = [
            "portfolio_risk",
            "market_news",
            "asset_allocation",
            "retirement",
            "stock_research",
            "unknown",
        ]
        predictions_6 = []

        for query, expected_10 in TEST_QUERIES:
            expected_6 = MAP_10_TO_6[expected_10]
            result = self._classify(query, CLASSIFIER_6CLASS_PROMPT)
            predicted = result["intent"]
            if predicted not in classes_6:
                predicted = "unknown"

            predictions_6.append(
                {
                    "query": query,
                    "expected": expected_6,
                    "predicted": predicted,
                    "correct": predicted == expected_6,
                }
            )

        metrics_6 = self._compute_metrics(predictions_6, classes_6)
        results["6_class"] = {
            "num_classes": 6,
            "accuracy": metrics_6["accuracy"],
            "accuracy_pct": metrics_6["accuracy_pct"],
            "macro_f1": metrics_6["macro_f1"],
            "weighted_f1": metrics_6["weighted_f1"],
        }
        print(
            f"    6-class: {metrics_6['accuracy_pct']:.1f}% accuracy | F1: {metrics_6['macro_f1']:.3f}"
        )

        # ── Add 10-class from main eval ──
        if "ten_class" in self.results:
            results["10_class"] = {
                "num_classes": 10,
                "accuracy": self.results["ten_class"]["accuracy"],
                "accuracy_pct": self.results["ten_class"]["accuracy_pct"],
                "macro_f1": self.results["ten_class"]["macro_f1"],
                "weighted_f1": self.results["ten_class"]["weighted_f1"],
            }
            print(
                f"   10-class: {results['10_class']['accuracy_pct']:.1f}% accuracy | F1: {results['10_class']['macro_f1']:.3f}"
            )

        # ── Degradation analysis ──
        print(f"\n  ACCURACY DEGRADATION:")
        print(
            f"    3 → 6 classes: {results['3_class']['accuracy_pct']:.1f}% → {results['6_class']['accuracy_pct']:.1f}% "
            f"(Δ {results['6_class']['accuracy_pct'] - results['3_class']['accuracy_pct']:+.1f}%)"
        )
        if "10_class" in results:
            print(
                f"    6 → 10 classes: {results['6_class']['accuracy_pct']:.1f}% → {results['10_class']['accuracy_pct']:.1f}% "
                f"(Δ {results['10_class']['accuracy_pct'] - results['6_class']['accuracy_pct']:+.1f}%)"
            )
            print(
                f"    3 → 10 classes: {results['3_class']['accuracy_pct']:.1f}% → {results['10_class']['accuracy_pct']:.1f}% "
                f"(Δ {results['10_class']['accuracy_pct'] - results['3_class']['accuracy_pct']:+.1f}%)"
            )

        self.results["scaling"] = results
        return results

    def print_summary(self):
        """Print final summary for the research paper."""
        print("\n" + "=" * 70)
        print("EVALUATION SUMMARY — CLASSIFICATION v2")
        print("=" * 70)
        print(f"Model: {self.results['model']}")
        print(f"Total queries: {self.results['total_queries']}")
        print(f"Timestamp: {self.results['timestamp']}")

        if "ten_class" in self.results:
            t = self.results["ten_class"]
            print(f"\n  10-Class Results:")
            print(f"    Accuracy:    {t['accuracy_pct']}%")
            print(f"    Macro F1:    {t['macro_f1']}")
            print(f"    Weighted F1: {t['weighted_f1']}")
            print(f"    Avg Time:    {t['avg_time_s']}s per query")

        if "scaling" in self.results:
            s = self.results["scaling"]
            print(f"\n  Scaling Analysis:")
            for tier in ["3_class", "6_class", "10_class"]:
                if tier in s:
                    print(
                        f"    {s[tier]['num_classes']:>2} classes: {s[tier]['accuracy_pct']:>5.1f}% acc | F1: {s[tier]['macro_f1']:.3f}"
                    )

    def save_results(self, filepath: str):
        """Save results to JSON."""
        # Remove raw predictions for clean output (keep just metrics)
        save_data = {k: v for k, v in self.results.items()}
        if "ten_class" in save_data and "predictions" in save_data["ten_class"]:
            # Keep predictions but truncate queries for readability
            preds = save_data["ten_class"]["predictions"]
            save_data["ten_class"]["predictions"] = [
                {k: v for k, v in p.items() if k != "raw"} for p in preds
            ]

        with open(filepath, "w") as f:
            json.dump(save_data, f, indent=2, default=str)
        print(f"\n  Results saved to: {filepath}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════


def main():
    import os
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Classification Evaluation v2")
    parser.add_argument(
        "--tiers", action="store_true", help="Run 3/6/10 class scaling analysis"
    )
    parser.add_argument("--output", type=str, default="eval_classification_v2.json")
    args = parser.parse_args()

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    print(f"Classification Evaluation v2")
    print(f"Model: {ollama_model}")
    print(f"Categories: 10 financial intents + unknown")
    print(f"Test queries: {len(TEST_QUERIES)}")

    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)

    if not llm_client.is_available():
        print("ERROR: Ollama not available")
        return

    evaluator = ClassificationEvalV2(llm_client)

    # Always run 10-class
    evaluator.eval_10_class()

    # Optionally run scaling analysis
    if args.tiers:
        evaluator.eval_scaling()

    evaluator.print_summary()
    evaluator.save_results(args.output)


if __name__ == "__main__":
    main()
