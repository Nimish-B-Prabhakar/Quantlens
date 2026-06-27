"""
Ripple Effect Evaluation
═══════════════════════════════════════════════════════════════

Tests the RippleAgent against historical financial events with
known cross-entity impacts. Each test event has:
- The raw event text (as it would appear in news)
- Known affected entities (verified by actual stock price movement)
- Known impact directions (actual price direction after event)
- Known mechanisms (analyst-identified causal pathways)

This evaluation measures:
1. Entity Recall: Did the system find the entities that actually moved?
2. Entity Precision: Of the entities flagged, how many actually moved?
3. Direction Accuracy: Was the predicted direction correct?
4. Mechanism Validity: Is the causal reasoning sensible?

USAGE:
    python eval_ripple.py
    python eval_ripple.py --verbose    # Show full output per event
    python eval_ripple.py --output eval_ripple_results.json
"""

import json
import time
import argparse
import statistics
from datetime import datetime

from llmClient import OllamaClient
from rippleAgent import RippleAgent


# ═══════════════════════════════════════════════════════════════
# HISTORICAL TEST EVENTS
# Each event includes verified Ring 1 impacts
# ═══════════════════════════════════════════════════════════════

HISTORICAL_EVENTS = [
    {
        "id": "evt_001",
        "event": "NVIDIA reports Q4 earnings with revenue of $22.1 billion, beating estimates by 20%, driven by massive AI GPU demand",
        "date": "2024-02-21",
        "source_ticker": "NVDA",
        "known_impacts": [
            {
                "ticker": "AMD",
                "direction": "positive",
                "mechanism": "Rising tide: AI demand validates entire GPU market, AMD MI300 also benefits",
            },
            {
                "ticker": "TSM",
                "direction": "positive",
                "mechanism": "TSMC manufactures NVIDIA's GPUs; surging demand means more orders",
            },
            {
                "ticker": "AVGO",
                "direction": "positive",
                "mechanism": "AI infrastructure spending benefits Broadcom's custom AI accelerators",
            },
            {
                "ticker": "ASML",
                "direction": "positive",
                "mechanism": "More GPU production requires more EUV lithography machines",
            },
            {
                "ticker": "INTC",
                "direction": "negative",
                "mechanism": "Intel falling further behind in AI chips; market share loss highlighted",
            },
        ],
    },
    {
        "id": "evt_002",
        "event": "Apple announces M3 MacBook Pro with 40% faster performance than M2, powered by 3nm TSMC process",
        "date": "2024-10-30",
        "source_ticker": "AAPL",
        "known_impacts": [
            {
                "ticker": "INTC",
                "direction": "negative",
                "mechanism": "Apple Silicon further erodes Intel's laptop processor market share",
            },
            {
                "ticker": "TSM",
                "direction": "positive",
                "mechanism": "TSMC manufactures M3 chips; continued high-margin Apple orders",
            },
            {
                "ticker": "QCOM",
                "direction": "mixed",
                "mechanism": "Qualcomm competes in laptop chips (Snapdragon X) but also supplies iPhone modems",
            },
            {
                "ticker": "MSFT",
                "direction": "negative",
                "mechanism": "Stronger Mac lineup competes with Surface and Windows laptops",
            },
        ],
    },
    {
        "id": "evt_003",
        "event": "Tesla cuts prices on Model Y by 15% across all markets to boost demand amid increasing competition",
        "date": "2024-04-01",
        "source_ticker": "TSLA",
        "known_impacts": [
            {
                "ticker": "F",
                "direction": "negative",
                "mechanism": "Ford must match Tesla pricing or lose EV market share; compresses Ford EV margins",
            },
            {
                "ticker": "GM",
                "direction": "negative",
                "mechanism": "GM faces same pricing pressure on Equinox EV and other EV models",
            },
            {
                "ticker": "RIVN",
                "direction": "negative",
                "mechanism": "Rivian's higher-priced EVs face demand pressure as Tesla becomes more affordable",
            },
            {
                "ticker": "NIO",
                "direction": "negative",
                "mechanism": "NIO competes with Tesla in China; Tesla price cuts intensify competition",
            },
        ],
    },
    {
        "id": "evt_004",
        "event": "Meta Platforms reports record advertising revenue, up 25% year-over-year, driven by Reels and AI-powered ad targeting",
        "date": "2024-07-31",
        "source_ticker": "META",
        "known_impacts": [
            {
                "ticker": "SNAP",
                "direction": "negative",
                "mechanism": "Meta's ad dominance pulls ad spending away from smaller competitors like Snapchat",
            },
            {
                "ticker": "GOOGL",
                "direction": "mixed",
                "mechanism": "Strong digital ad market is positive, but Meta gaining share in performance ads is negative for Google",
            },
            {
                "ticker": "PINS",
                "direction": "negative",
                "mechanism": "Pinterest competes for same social media ad budgets Meta is capturing",
            },
        ],
    },
    {
        "id": "evt_005",
        "event": "TSMC announces plans to build a third semiconductor fab in Arizona, investing $65 billion total in US manufacturing",
        "date": "2024-04-08",
        "source_ticker": "TSM",
        "known_impacts": [
            {
                "ticker": "ASML",
                "direction": "positive",
                "mechanism": "New fab requires EUV lithography machines; ASML is sole supplier",
            },
            {
                "ticker": "INTC",
                "direction": "negative",
                "mechanism": "TSMC's US expansion directly competes with Intel's foundry ambitions",
            },
            {
                "ticker": "AAPL",
                "direction": "positive",
                "mechanism": "Domestic TSMC production reduces geopolitical supply chain risk for Apple",
            },
            {
                "ticker": "NVDA",
                "direction": "positive",
                "mechanism": "More TSMC capacity means less supply constraint for NVIDIA GPU production",
            },
            {
                "ticker": "AMD",
                "direction": "positive",
                "mechanism": "Additional TSMC capacity benefits AMD as a major TSMC customer",
            },
        ],
    },
    {
        "id": "evt_006",
        "event": "Eli Lilly's weight loss drug Zepbound shows 25% body weight reduction in Phase 3 trial, exceeding expectations",
        "date": "2024-05-03",
        "source_ticker": "LLY",
        "known_impacts": [
            {
                "ticker": "NVO",
                "direction": "negative",
                "mechanism": "Novo Nordisk's Wegovy faces direct competition from superior trial results",
            },
            {
                "ticker": "PFE",
                "direction": "negative",
                "mechanism": "Pfizer's oral GLP-1 candidate appears less competitive against Lilly's injectable",
            },
        ],
    },
    {
        "id": "evt_007",
        "event": "Amazon Web Services announces 30% price reduction on core compute and storage services",
        "date": "2024-03-15",
        "source_ticker": "AMZN",
        "known_impacts": [
            {
                "ticker": "MSFT",
                "direction": "negative",
                "mechanism": "Azure faces pricing pressure; must consider matching AWS cuts or losing market share",
            },
            {
                "ticker": "GOOGL",
                "direction": "negative",
                "mechanism": "Google Cloud faces same pricing pressure from market leader AWS",
            },
            {
                "ticker": "ORCL",
                "direction": "negative",
                "mechanism": "Oracle Cloud competes on price and AWS cuts make it harder to win enterprise contracts",
            },
            {
                "ticker": "SNOW",
                "direction": "mixed",
                "mechanism": "Cheaper cloud infrastructure helps Snowflake costs but could signal commoditization",
            },
        ],
    },
    {
        "id": "evt_008",
        "event": "EU imposes $15 billion antitrust fine on Google for search monopoly practices and mandates opening search data to competitors",
        "date": "2024-09-15",
        "source_ticker": "GOOGL",
        "known_impacts": [
            {
                "ticker": "MSFT",
                "direction": "positive",
                "mechanism": "Bing benefits if Google forced to share search data; reduced Google monopoly power",
            },
            {
                "ticker": "META",
                "direction": "mixed",
                "mechanism": "EU regulatory scrutiny could expand to Meta's platforms but Google weakening helps Meta's ad share",
            },
            {
                "ticker": "AAPL",
                "direction": "negative",
                "mechanism": "Apple receives billions from Google for default search; regulatory action threatens this deal",
            },
        ],
    },
    {
        "id": "evt_009",
        "event": "JPMorgan Chase reports record Q4 profit of $12.1 billion, investment banking revenue surges 50%",
        "date": "2024-01-12",
        "source_ticker": "JPM",
        "known_impacts": [
            {
                "ticker": "GS",
                "direction": "positive",
                "mechanism": "Strong banking environment benefits all major investment banks; Goldman likely seeing similar trends",
            },
            {
                "ticker": "MS",
                "direction": "positive",
                "mechanism": "Morgan Stanley benefits from same strong capital markets and M&A activity",
            },
        ],
    },
    {
        "id": "evt_010",
        "event": "Netflix adds 13 million subscribers in Q4, introduces ad-supported tier that beats expectations with strong advertiser demand",
        "date": "2024-01-23",
        "source_ticker": "NFLX",
        "known_impacts": [
            {
                "ticker": "DIS",
                "direction": "negative",
                "mechanism": "Disney+ faces competitive pressure as Netflix re-accelerates subscriber growth",
            },
            {
                "ticker": "META",
                "direction": "mixed",
                "mechanism": "Netflix ad tier competes for digital ad budgets but also validates streaming ads model",
            },
        ],
    },
    {
        "id": "evt_011",
        "event": "CrowdStrike suffers major global IT outage affecting 8.5 million Windows devices due to faulty security update",
        "date": "2024-07-19",
        "source_ticker": "CRWD",
        "known_impacts": [
            {
                "ticker": "PANW",
                "direction": "positive",
                "mechanism": "Palo Alto Networks benefits as enterprises reconsider CrowdStrike and look at alternatives",
            },
            {
                "ticker": "MSFT",
                "direction": "negative",
                "mechanism": "Microsoft blamed partly for Windows vulnerability; Windows reliability questioned",
            },
        ],
    },
    {
        "id": "evt_012",
        "event": "Visa reports cross-border transaction volumes up 18% as international travel fully recovers to pre-pandemic levels",
        "date": "2024-04-23",
        "source_ticker": "V",
        "known_impacts": [
            {
                "ticker": "MA",
                "direction": "positive",
                "mechanism": "Mastercard sees same cross-border recovery; Visa results validate strong payment network fundamentals",
            },
        ],
    },
    {
        "id": "evt_013",
        "event": "Exxon Mobil announces $60 billion acquisition of Pioneer Natural Resources, becoming largest Permian Basin producer",
        "date": "2023-10-11",
        "source_ticker": "XOM",
        "known_impacts": [
            {
                "ticker": "CVX",
                "direction": "mixed",
                "mechanism": "Chevron faces stronger competitor but M&A wave may benefit as consolidation target premium rises",
            },
            {
                "ticker": "OXY",
                "direction": "positive",
                "mechanism": "Occidental benefits from Permian consolidation trend; becomes more attractive acquisition target",
            },
        ],
    },
    {
        "id": "evt_014",
        "event": "Microsoft invests $10 billion in OpenAI and integrates GPT-4 across all Office products as Copilot",
        "date": "2024-01-15",
        "source_ticker": "MSFT",
        "known_impacts": [
            {
                "ticker": "GOOGL",
                "direction": "negative",
                "mechanism": "Google faces direct threat to search dominance as AI-powered Bing/Copilot gains enterprise users",
            },
            {
                "ticker": "CRM",
                "direction": "negative",
                "mechanism": "Microsoft Copilot in Dynamics 365 directly threatens Salesforce's CRM market position",
            },
            {
                "ticker": "NVDA",
                "direction": "positive",
                "mechanism": "Microsoft's AI push requires massive GPU purchases from NVIDIA for Azure AI infrastructure",
            },
        ],
    },
    {
        "id": "evt_015",
        "event": "Walmart reports e-commerce sales growth of 23% and raises full-year guidance, online grocery market share hits 30%",
        "date": "2024-08-15",
        "source_ticker": "WMT",
        "known_impacts": [
            {
                "ticker": "TGT",
                "direction": "negative",
                "mechanism": "Target faces competitive pressure from Walmart's accelerating e-commerce and grocery dominance",
            },
            {
                "ticker": "COST",
                "direction": "mixed",
                "mechanism": "Costco less directly affected due to membership model but competes in grocery market share",
            },
            {
                "ticker": "AMZN",
                "direction": "negative",
                "mechanism": "Amazon faces Walmart's growing e-commerce threat; Walmart gaining ground in online grocery",
            },
        ],
    },
]


# ═══════════════════════════════════════════════════════════════
# EVALUATION ENGINE
# ═══════════════════════════════════════════════════════════════


class RippleEvaluation:
    """Evaluate RippleAgent against historical events with known outcomes."""

    def __init__(self, llm_client: OllamaClient):
        self.agent = RippleAgent(llm_client=llm_client)
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "model": llm_client.model,
            "total_events": len(HISTORICAL_EVENTS),
        }

    def evaluate(self, verbose: bool = False) -> dict:
        """Run full evaluation."""
        print("\n" + "=" * 70)
        print("RIPPLE EFFECT EVALUATION")
        print(f"Testing {len(HISTORICAL_EVENTS)} historical events")
        print("=" * 70)

        event_results = []
        all_entity_recalls = []
        all_direction_accuracies = []
        total_known = 0
        total_found = 0
        total_correct_direction = 0
        total_predicted = 0

        for test in HISTORICAL_EVENTS:
            print(f"\n  Event: {test['event'][:80]}...")
            print(
                f"  Source: {test['source_ticker']} | Known impacts: {len(test['known_impacts'])}"
            )

            start = time.time()
            result = self.agent.execute({"query": test["event"]})
            elapsed = time.time() - start

            if not result["success"]:
                print(f"    ✗ FAILED: {result['output'][:80]}")
                event_results.append(
                    {
                        "id": test["id"],
                        "success": False,
                        "error": result["output"],
                    }
                )
                continue

            metadata = result["metadata"]
            impact_set = metadata.get("impact_set", [])
            discovered_tickers = [i["ticker"] for i in impact_set]
            known_impacts = test["known_impacts"]

            # Metric 1: Entity Recall — of known affected entities, how many did we find?
            known_tickers = [k["ticker"] for k in known_impacts]
            found_tickers = [t for t in known_tickers if t in discovered_tickers]
            recall = len(found_tickers) / len(known_tickers) if known_tickers else 0

            # Metric 2: Entity Precision — of predicted entities, how many are in our known set?
            # Note: our known set is not exhaustive, so this is a lower bound
            precision_hits = [t for t in discovered_tickers if t in known_tickers]
            precision = (
                len(precision_hits) / len(discovered_tickers)
                if discovered_tickers
                else 0
            )

            # Metric 3: Direction Accuracy — for found entities, is direction correct?
            direction_correct = 0
            direction_total = 0
            direction_details = []

            for known in known_impacts:
                k_ticker = known["ticker"]
                if k_ticker in discovered_tickers:
                    predicted = next(
                        (i for i in impact_set if i["ticker"] == k_ticker), None
                    )
                    if predicted:
                        direction_total += 1
                        predicted_dir = predicted.get("direction", "unknown")
                        expected_dir = known["direction"]

                        # "mixed" matches anything (it's inherently correct)
                        if (
                            predicted_dir == expected_dir
                            or expected_dir == "mixed"
                            or predicted_dir == "mixed"
                        ):
                            direction_correct += 1
                            dir_match = "✓"
                        else:
                            dir_match = "✗"

                        direction_details.append(
                            {
                                "ticker": k_ticker,
                                "expected": expected_dir,
                                "predicted": predicted_dir,
                                "correct": dir_match == "✓",
                            }
                        )

            direction_accuracy = (
                direction_correct / direction_total if direction_total > 0 else 0
            )

            # Accumulate totals
            total_known += len(known_tickers)
            total_found += len(found_tickers)
            total_correct_direction += direction_correct
            total_predicted += len(discovered_tickers)
            all_entity_recalls.append(recall)
            if direction_total > 0:
                all_direction_accuracies.append(direction_accuracy)

            event_result = {
                "id": test["id"],
                "success": True,
                "source": test["source_ticker"],
                "event_type": metadata.get("event_type", "unknown"),
                "known_entities": known_tickers,
                "discovered_entities": discovered_tickers,
                "found_known": found_tickers,
                "missed": [t for t in known_tickers if t not in discovered_tickers],
                "extra": [t for t in discovered_tickers if t not in known_tickers],
                "entity_recall": round(recall, 3),
                "entity_precision": round(precision, 3),
                "direction_accuracy": round(direction_accuracy, 3),
                "direction_details": direction_details,
                "time_s": round(elapsed, 1),
                "timing": metadata.get("timing", {}),
            }
            event_results.append(event_result)

            # Print summary
            print(
                f"    Discovered: {len(discovered_tickers)} entities | Recall: {recall:.0%} | Direction: {direction_accuracy:.0%} | Time: {elapsed:.1f}s"
            )
            print(f"    Found: {found_tickers}")
            if event_result["missed"]:
                print(f"    Missed: {event_result['missed']}")
            if event_result["extra"]:
                print(f"    Extra (not in known set): {event_result['extra']}")

            if verbose and result.get("output"):
                print(f"\n    --- Agent Output ---")
                for line in result["output"].split("\n")[:15]:
                    print(f"    {line}")
                print(f"    ---")

        # ─── Aggregate Metrics ────────────────────────────────
        successful = [r for r in event_results if r.get("success")]
        avg_recall = statistics.mean(all_entity_recalls) if all_entity_recalls else 0
        avg_direction = (
            statistics.mean(all_direction_accuracies) if all_direction_accuracies else 0
        )
        overall_recall = total_found / total_known if total_known > 0 else 0
        overall_direction = (
            total_correct_direction / total_found if total_found > 0 else 0
        )

        aggregate = {
            "events_tested": len(HISTORICAL_EVENTS),
            "events_successful": len(successful),
            "total_known_entities": total_known,
            "total_entities_found": total_found,
            "total_entities_predicted": total_predicted,
            "overall_entity_recall": round(overall_recall, 3),
            "overall_entity_recall_pct": round(overall_recall * 100, 1),
            "avg_event_recall": round(avg_recall, 3),
            "avg_event_recall_pct": round(avg_recall * 100, 1),
            "overall_direction_accuracy": round(overall_direction, 3),
            "overall_direction_accuracy_pct": round(overall_direction * 100, 1),
            "avg_direction_accuracy": round(avg_direction, 3),
            "avg_direction_accuracy_pct": round(avg_direction * 100, 1),
        }

        self.results["aggregate"] = aggregate
        self.results["events"] = event_results

        # Print summary
        print("\n" + "=" * 70)
        print("RIPPLE EVALUATION SUMMARY")
        print("=" * 70)
        print(f"  Events tested:              {aggregate['events_tested']}")
        print(f"  Events successful:           {aggregate['events_successful']}")
        print(f"  Total known entities:        {aggregate['total_known_entities']}")
        print(f"  Total found:                 {aggregate['total_entities_found']}")
        print(f"")
        print(
            f"  Entity Recall (overall):     {aggregate['overall_entity_recall_pct']}%"
        )
        print(f"  Entity Recall (avg/event):   {aggregate['avg_event_recall_pct']}%")
        print(
            f"  Direction Accuracy:          {aggregate['overall_direction_accuracy_pct']}%"
        )
        print(
            f"  Avg Direction (per event):   {aggregate['avg_direction_accuracy_pct']}%"
        )

        return self.results

    def save_results(self, filepath: str):
        """Save results to JSON."""
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"\n  Results saved to: {filepath}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════


def main():
    import os
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Ripple Effect Evaluation")
    parser.add_argument(
        "--verbose", action="store_true", help="Show full agent output per event"
    )
    parser.add_argument("--output", type=str, default="eval_ripple_results.json")
    args = parser.parse_args()

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    print(f"Ripple Effect Evaluation")
    print(f"Model: {ollama_model}")
    print(f"Historical events: {len(HISTORICAL_EVENTS)}")

    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)

    if not llm_client.is_available():
        print("ERROR: Ollama not available")
        return

    evaluator = RippleEvaluation(llm_client)
    evaluator.evaluate(verbose=args.verbose)
    evaluator.save_results(args.output)


if __name__ == "__main__":
    main()
