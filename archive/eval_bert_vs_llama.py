"""
BERT vs Llama Classification Comparison
═══════════════════════════════════════════════════════════════

Runs BOTH FinBERT (zero-shot) and Llama 3.2 3B on the same
classification test queries to produce a direct head-to-head
comparison for the research paper.

Tests two tasks:
1. Intent Classification (10 financial categories, 150 queries)
2. Event Type Classification (10 event types, 15 ripple test events)

USAGE:
    pip install torch transformers

    # Run both intent and event type comparisons
    python eval_bert_vs_llama.py

    # Intent classification only
    python eval_bert_vs_llama.py --task intent

    # Event type only (tests the specific failures from ripple eval)
    python eval_bert_vs_llama.py --task event_type

    # Save results
    python eval_bert_vs_llama.py --output bert_vs_llama_results.json

OUTPUT:
    Side-by-side accuracy, per-class F1, speed comparison, and
    specific queries where BERT succeeds and Llama fails (or vice versa).
"""

import json
import time
import argparse
import statistics
from datetime import datetime
from collections import Counter

from bertClassifier import BERTFinancialClassifier, INTENT_LABELS, EVENT_TYPE_LABELS
from eval_ripple import HISTORICAL_EVENTS
from llmClient import OllamaClient

# ═══════════════════════════════════════════════════════════════
# CLASSIFIER SYSTEM PROMPT (originally in eval_classification_v2)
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

# ═══════════════════════════════════════════════════════════════
# TEST QUERIES — 150 naturalistic queries, 15 per category
# (originally in eval_classification_v2)
# ═══════════════════════════════════════════════════════════════

TEST_QUERIES = [
    # PORTFOLIO RISK (15)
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
    # MARKET NEWS (15)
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
    # ASSET ALLOCATION (15)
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
    # RETIREMENT (15)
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
    # TAX STRATEGY (15)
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
    # STOCK RESEARCH (15)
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
    # SECTOR ANALYSIS (15)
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
    # DIVIDEND INCOME (15)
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
    # DEBT MANAGEMENT (15)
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
    # UNKNOWN (15)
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
# EVENT TYPE TEST DATA (from ripple eval)
# ═══════════════════════════════════════════════════════════════

EVENT_TYPE_TESTS = [
    (
        "NVIDIA reports Q4 earnings with revenue of $22.1 billion, beating estimates by 20%, driven by massive AI GPU demand",
        "earnings_surprise",
    ),
    (
        "Apple announces M3 MacBook Pro with 40% faster performance than M2, powered by 3nm TSMC process",
        "product_launch",
    ),
    (
        "Tesla cuts prices on Model Y by 15% across all markets to boost demand amid increasing competition",
        "pricing_change",
    ),
    (
        "Meta Platforms reports record advertising revenue, up 25% year-over-year, driven by Reels and AI-powered ad targeting",
        "earnings_surprise",
    ),
    (
        "TSMC announces plans to build a third semiconductor fab in Arizona, investing $65 billion total in US manufacturing",
        "partnership",
    ),
    (
        "Eli Lilly's weight loss drug Zepbound shows 25% body weight reduction in Phase 3 trial, exceeding expectations",
        "product_launch",
    ),
    (
        "Amazon Web Services announces 30% price reduction on core compute and storage services",
        "pricing_change",
    ),
    (
        "EU imposes $15 billion antitrust fine on Google for search monopoly practices and mandates opening search data to competitors",
        "regulatory_action",
    ),
    (
        "JPMorgan Chase reports record Q4 profit of $12.1 billion, investment banking revenue surges 50%",
        "earnings_surprise",
    ),
    (
        "Netflix adds 13 million subscribers in Q4, introduces ad-supported tier that beats expectations with strong advertiser demand",
        "earnings_surprise",
    ),
    (
        "CrowdStrike suffers major global IT outage affecting 8.5 million Windows devices due to faulty security update",
        "supply_disruption",
    ),
    (
        "Visa reports cross-border transaction volumes up 18% as international travel fully recovers to pre-pandemic levels",
        "earnings_surprise",
    ),
    (
        "Exxon Mobil announces $60 billion acquisition of Pioneer Natural Resources, becoming largest Permian Basin producer",
        "merger_acquisition",
    ),
    (
        "Microsoft invests $10 billion in OpenAI and integrates GPT-4 across all Office products as Copilot",
        "partnership",
    ),
    (
        "Walmart reports e-commerce sales growth of 23% and raises full-year guidance, online grocery market share hits 30%",
        "earnings_surprise",
    ),
]


# ═══════════════════════════════════════════════════════════════
# EVALUATION ENGINE
# ═══════════════════════════════════════════════════════════════


def compute_metrics(predictions, classes):
    """Compute accuracy, per-class P/R/F1."""
    total = len(predictions)
    correct = sum(1 for p in predictions if p["expected"] == p["predicted"])
    accuracy = correct / total if total > 0 else 0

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
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }

    f1_scores = [m["f1"] for m in class_metrics.values() if m["support"] > 0]
    macro_f1 = statistics.mean(f1_scores) if f1_scores else 0

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "accuracy_pct": round(accuracy * 100, 1),
        "macro_f1": round(macro_f1, 3),
        "per_class": class_metrics,
    }


def run_intent_comparison(bert_clf, llm_client, verbose=False):
    """Run BERT vs Llama on 150 intent classification queries."""
    print("\n" + "=" * 70)
    print("INTENT CLASSIFICATION: BERT vs Llama (150 queries)")
    print("=" * 70)

    bert_predictions = []
    llama_predictions = []
    bert_times = []
    llama_times = []

    # Track specific disagreements
    bert_wins = []  # BERT correct, Llama wrong
    llama_wins = []  # Llama correct, BERT wrong
    both_wrong = []
    both_right = 0

    for i, (query, expected) in enumerate(TEST_QUERIES):
        # ── BERT Classification ──
        bert_result = bert_clf.classify(query)
        bert_pred = bert_result["label"]
        bert_conf = bert_result["confidence"]
        bert_time = bert_result["time_ms"]
        bert_times.append(bert_time)

        if bert_pred not in INTENT_LABELS:
            bert_pred = "unknown"

        bert_predictions.append(
            {
                "query": query,
                "expected": expected,
                "predicted": bert_pred,
                "confidence": bert_conf,
            }
        )

        # ── Llama Classification ──
        prompt = f'Classify this query: "{query}"'
        t0 = time.time()
        raw = llm_client.generate(
            prompt=prompt,
            system=CLASSIFIER_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=100,
        )
        llama_time = (time.time() - t0) * 1000
        llama_times.append(llama_time)

        try:
            cleaned = raw.strip()
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                parsed = json.loads(cleaned[start:end])
                llama_pred = parsed.get("intent", "unknown").lower().strip()
                llama_conf = parsed.get("confidence", "unknown")
            else:
                llama_pred = "unknown"
                llama_conf = "parse_failed"
        except (json.JSONDecodeError, ValueError):
            llama_pred = "unknown"
            llama_conf = "parse_failed"

        if llama_pred not in INTENT_LABELS:
            llama_pred = "unknown"

        llama_predictions.append(
            {
                "query": query,
                "expected": expected,
                "predicted": llama_pred,
                "confidence": llama_conf,
            }
        )

        # ── Track disagreements ──
        bert_correct = bert_pred == expected
        llama_correct = llama_pred == expected

        if bert_correct and llama_correct:
            both_right += 1
        elif bert_correct and not llama_correct:
            bert_wins.append(
                {
                    "query": query,
                    "expected": expected,
                    "bert": bert_pred,
                    "llama": llama_pred,
                    "bert_conf": bert_conf,
                }
            )
        elif not bert_correct and llama_correct:
            llama_wins.append(
                {
                    "query": query,
                    "expected": expected,
                    "bert": bert_pred,
                    "llama": llama_pred,
                    "bert_conf": bert_conf,
                }
            )
        else:
            both_wrong.append(
                {
                    "query": query,
                    "expected": expected,
                    "bert": bert_pred,
                    "llama": llama_pred,
                }
            )

        # Progress
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/150 done")

    # ── Compute metrics ──
    bert_metrics = compute_metrics(bert_predictions, INTENT_LABELS)
    llama_metrics = compute_metrics(llama_predictions, INTENT_LABELS)

    bert_avg_time = statistics.mean(bert_times)
    llama_avg_time = statistics.mean(llama_times)

    # ── Print Results ──
    print(
        f"\n  {'Metric':<25} {'BERT (FinBERT)':>15} {'Llama 3.2 3B':>15} {'Winner':>10}"
    )
    print(f"  {'─' * 65}")
    print(
        f"  {'Accuracy':<25} {bert_metrics['accuracy_pct']:>14.1f}% {llama_metrics['accuracy_pct']:>14.1f}% {'BERT' if bert_metrics['accuracy'] > llama_metrics['accuracy'] else 'Llama':>10}"
    )
    print(
        f"  {'Macro F1':<25} {bert_metrics['macro_f1']:>15.3f} {llama_metrics['macro_f1']:>15.3f} {'BERT' if bert_metrics['macro_f1'] > llama_metrics['macro_f1'] else 'Llama':>10}"
    )
    print(
        f"  {'Avg Time (ms)':<25} {bert_avg_time:>14.1f}ms {llama_avg_time:>13.1f}ms {'BERT' if bert_avg_time < llama_avg_time else 'Llama':>10}"
    )
    print(
        f"  {'Speed Factor':<25} {'':>15} {llama_avg_time/bert_avg_time:>14.0f}x {'':>10}"
    )
    print(f"\n  {'Both correct':<25} {both_right:>15}")
    print(f"  {'BERT wins (B✓ L✗)':<25} {len(bert_wins):>15}")
    print(f"  {'Llama wins (B✗ L✓)':<25} {len(llama_wins):>15}")
    print(f"  {'Both wrong':<25} {len(both_wrong):>15}")

    # Per-class comparison
    print(f"\n  {'Category':<20} {'BERT F1':>8} {'Llama F1':>9} {'Winner':>8}")
    print(f"  {'─' * 50}")
    for cls in INTENT_LABELS:
        bf1 = bert_metrics["per_class"][cls]["f1"]
        lf1 = llama_metrics["per_class"][cls]["f1"]
        winner = "BERT" if bf1 > lf1 else ("Llama" if lf1 > bf1 else "Tie")
        print(f"  {cls:<20} {bf1:>8.3f} {lf1:>9.3f} {winner:>8}")

    if verbose and bert_wins:
        print(f"\n  BERT wins (correct where Llama failed):")
        for w in bert_wins[:10]:
            print(f"    \"{w['query'][:60]}\"")
            print(
                f"      Expected: {w['expected']} | BERT: {w['bert']} (conf: {w['bert_conf']:.2f}) | Llama: {w['llama']}"
            )

    if verbose and llama_wins:
        print(f"\n  Llama wins (correct where BERT failed):")
        for w in llama_wins[:10]:
            print(f"    \"{w['query'][:60]}\"")
            print(
                f"      Expected: {w['expected']} | BERT: {w['bert']} | Llama: {w['llama']}"
            )

    return {
        "task": "intent_classification",
        "queries": 150,
        "bert": {
            **bert_metrics,
            "avg_time_ms": round(bert_avg_time, 1),
            "model": "ProsusAI/finbert",
        },
        "llama": {
            **llama_metrics,
            "avg_time_ms": round(llama_avg_time, 1),
            "model": "llama3.2:3b",
        },
        "disagreements": {
            "both_correct": both_right,
            "bert_wins": len(bert_wins),
            "llama_wins": len(llama_wins),
            "both_wrong": len(both_wrong),
            "bert_win_details": bert_wins[:20],
            "llama_win_details": llama_wins[:20],
        },
        "speedup_factor": round(llama_avg_time / bert_avg_time, 1),
    }


def run_event_type_comparison(bert_clf_evt, llm_client, verbose=False):
    """Run BERT vs Llama on event type classification (the ripple parser task)."""
    print("\n" + "=" * 70)
    print("EVENT TYPE CLASSIFICATION: BERT vs Llama (15 events)")
    print("=" * 70)
    print("  (This tests the exact task where Llama failed on Google antitrust)")

    bert_predictions = []
    llama_predictions = []

    from rippleAgent import EVENT_PARSER_PROMPT

    for event_text, expected in EVENT_TYPE_TESTS:
        # ── BERT ──
        bert_result = bert_clf_evt.classify(event_text)
        bert_pred = bert_result["label"]
        bert_conf = bert_result["confidence"]

        bert_predictions.append(
            {
                "query": event_text[:80],
                "expected": expected,
                "predicted": bert_pred,
                "confidence": bert_conf,
            }
        )

        # ── Llama (full event parser) ──
        prompt = f'Parse this financial event:\n\n"{event_text}"\n\nExtract the source entity, event type, market dynamic, and other fields as specified.'
        raw = llm_client.generate(
            prompt=prompt,
            system=EVENT_PARSER_PROMPT,
            temperature=0.1,
            max_tokens=300,
        )

        try:
            cleaned = raw.strip()
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0]
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                parsed = json.loads(cleaned[start_idx:end_idx])
                llama_pred = parsed.get("event_type", "unknown").lower().strip()
            else:
                llama_pred = "unknown"
        except (json.JSONDecodeError, ValueError):
            llama_pred = "unknown"

        llama_predictions.append(
            {
                "query": event_text[:80],
                "expected": expected,
                "predicted": llama_pred,
            }
        )

        bert_correct = "✓" if bert_pred == expected else "✗"
        llama_correct = "✓" if llama_pred == expected else "✗"
        print(
            f'  BERT:{bert_correct} Llama:{llama_correct} [{expected:>18}] "{event_text[:55]}..."'
        )
        if bert_pred != expected:
            print(f"       BERT predicted: {bert_pred} (conf: {bert_conf:.2f})")
        if llama_pred != expected:
            print(f"       Llama predicted: {llama_pred}")

    bert_correct_count = sum(
        1 for p in bert_predictions if p["expected"] == p["predicted"]
    )
    llama_correct_count = sum(
        1 for p in llama_predictions if p["expected"] == p["predicted"]
    )

    print(f"\n  Event Type Results:")
    print(f"    BERT:  {bert_correct_count}/15 ({bert_correct_count/15*100:.1f}%)")
    print(f"    Llama: {llama_correct_count}/15 ({llama_correct_count/15*100:.1f}%)")

    # Specifically check Google antitrust (the failure case)
    google_bert = bert_predictions[7]  # Index 7 is Google antitrust
    google_llama = llama_predictions[7]
    print(f"\n  KEY TEST — Google EU Antitrust (evt_008):")
    print(f"    Expected: regulatory_action")
    print(
        f"    BERT:     {google_bert['predicted']} (conf: {google_bert['confidence']:.2f})"
    )
    print(f"    Llama:    {google_llama['predicted']}")

    return {
        "task": "event_type_classification",
        "events": 15,
        "bert": {
            "correct": bert_correct_count,
            "accuracy_pct": round(bert_correct_count / 15 * 100, 1),
            "predictions": bert_predictions,
        },
        "llama": {
            "correct": llama_correct_count,
            "accuracy_pct": round(llama_correct_count / 15 * 100, 1),
            "predictions": llama_predictions,
        },
        "google_antitrust_test": {
            "bert": google_bert["predicted"],
            "llama": google_llama["predicted"],
            "expected": "regulatory_action",
        },
    }


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════


def main():
    import os
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="BERT vs Llama Classification Comparison"
    )
    parser.add_argument(
        "--task", choices=["intent", "event_type", "both"], default="both"
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=str, default="eval_bert_vs_llama.json")
    parser.add_argument(
        "--bert-model",
        type=str,
        default="ProsusAI/finbert",
        help="HuggingFace model name (default: ProsusAI/finbert)",
    )
    args = parser.parse_args()

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    print(f"BERT vs Llama Classification Comparison")
    print(f"BERT model: {args.bert_model}")
    print(f"Llama model: {ollama_model}")

    # Initialize Llama
    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)
    if not llm_client.is_available():
        print("ERROR: Ollama not available. Run: ollama serve")
        return

    results = {
        "timestamp": datetime.now().isoformat(),
        "bert_model": args.bert_model,
        "llama_model": ollama_model,
    }

    if args.task in ["intent", "both"]:
        bert_intent = BERTFinancialClassifier(task="intent", model_name=args.bert_model)
        results["intent"] = run_intent_comparison(bert_intent, llm_client, args.verbose)

    if args.task in ["event_type", "both"]:
        bert_event = BERTFinancialClassifier(
            task="event_type", model_name=args.bert_model
        )
        results["event_type"] = run_event_type_comparison(
            bert_event, llm_client, args.verbose
        )

    # Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {args.output}")

    # Final summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)
    if "intent" in results:
        r = results["intent"]
        print(f"  Intent Classification (150 queries):")
        print(
            f"    BERT:  {r['bert']['accuracy_pct']}% accuracy | {r['bert']['avg_time_ms']}ms avg"
        )
        print(
            f"    Llama: {r['llama']['accuracy_pct']}% accuracy | {r['llama']['avg_time_ms']}ms avg"
        )
        print(f"    BERT is {r['speedup_factor']}x faster")
    if "event_type" in results:
        r = results["event_type"]
        print(f"  Event Type Classification (15 events):")
        print(f"    BERT:  {r['bert']['accuracy_pct']}%")
        print(f"    Llama: {r['llama']['accuracy_pct']}%")


if __name__ == "__main__":
    main()
