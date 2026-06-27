"""
Formal Financial Text Classification — 500 Statement Evaluation
═══════════════════════════════════════════════════════════════

Rigorous head-to-head: FinBERT vs Llama 3.2 3B on 500 formal
financial news statements (50 per category, 10 categories).

Tests the hypothesis that BERT outperforms on formal financial
text where its pre-training distribution matches the input.

USAGE:
    python eval_formal_500.py --verbose
    python eval_formal_500.py --output eval_formal_500_results.json

    # BERT only (fast, ~30 seconds)
    python eval_formal_500.py --bert-only

    # Llama only (skip BERT if already have BERT results)
    python eval_formal_500.py --llama-only
"""

import json
import time
import argparse
import statistics
from datetime import datetime
from collections import Counter

from formal_event_dataset import FORMAL_EVENT_TESTS
from bertClassifier import BERTFinancialClassifier, EVENT_TYPE_LABELS
from llmClient import OllamaClient


# System prompt for Llama event type classification
EVENT_TYPE_CLASSIFIER_PROMPT = """You classify financial news events into categories. Respond with ONLY a JSON object.

Available categories:
- "product_launch": New product, feature, service, or vehicle announcement/launch/delivery
- "earnings_surprise": Quarterly/annual financial results, revenue reports, guidance updates
- "regulatory_action": Government regulation, fines, antitrust, FDA/SEC/EU actions, policy changes
- "supply_disruption": Supply chain problems, shortages, factory shutdowns, outages, natural disasters affecting production
- "management_change": CEO/executive changes, departures, appointments, restructuring, succession planning
- "merger_acquisition": M&A deals, acquisitions, mergers, spinoffs, divestitures, joint venture formations
- "pricing_change": Price increases/decreases, fee changes, subscription price changes, production cuts affecting price
- "tech_breakthrough": Technology achievements, patents, research milestones, scientific discoveries
- "partnership": Business partnerships, strategic alliances, multi-year deals, licensing agreements, collaborations
- "geopolitical": Trade wars, sanctions, tariffs, export controls, international conflicts affecting markets

Respond ONLY with: {"event_type": "category_name", "confidence": "high/medium/low"}"""


def compute_metrics(predictions, classes):
    """Compute accuracy, per-class P/R/F1, macro F1."""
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
            "correct": tp,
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


def run_bert(verbose=False, model_name="ProsusAI/finbert"):
    """Run BERT on all 500 statements."""
    print("\n" + "=" * 70)
    print("BERT (FinBERT) — 500 Formal Financial Statements")
    print("=" * 70)

    clf = BERTFinancialClassifier(task="event_type", model_name=model_name)
    predictions = []
    times = []

    for i, (text, expected) in enumerate(FORMAL_EVENT_TESTS):
        result = clf.classify(text)
        predictions.append(
            {
                "text": text[:80],
                "expected": expected,
                "predicted": result["label"],
                "confidence": result["confidence"],
            }
        )
        times.append(result["time_ms"])

        if (i + 1) % 100 == 0:
            correct_so_far = sum(
                1 for p in predictions if p["expected"] == p["predicted"]
            )
            print(
                f"  ... {i+1}/500 done — running accuracy: {correct_so_far/(i+1)*100:.1f}%"
            )

    metrics = compute_metrics(predictions, EVENT_TYPE_LABELS)
    metrics["avg_time_ms"] = round(statistics.mean(times), 1)
    metrics["total_time_s"] = round(sum(times) / 1000, 1)
    metrics["model"] = model_name

    print(f"\n  BERT Results:")
    print(f"    Accuracy: {metrics['accuracy_pct']}%")
    print(f"    Macro F1: {metrics['macro_f1']}")
    print(f"    Avg time: {metrics['avg_time_ms']}ms per query")
    print(f"    Total time: {metrics['total_time_s']}s")

    print(f"\n    {'Category':<22} {'Correct':>8} {'Recall':>8} {'Prec':>8} {'F1':>8}")
    print(f"    {'─' * 55}")
    for cls in EVENT_TYPE_LABELS:
        m = metrics["per_class"][cls]
        print(
            f"    {cls:<22} {m['correct']:>5}/50 {m['recall']:>8.1%} {m['precision']:>8.1%} {m['f1']:>8.3f}"
        )

    return {"metrics": metrics, "predictions": predictions}


def run_llama(verbose=False):
    """Run Llama on all 500 statements."""
    import os
    from dotenv import load_dotenv

    load_dotenv()

    print("\n" + "=" * 70)
    print("LLAMA 3.2 3B — 500 Formal Financial Statements")
    print("=" * 70)

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)
    if not llm_client.is_available():
        print("ERROR: Ollama not available")
        return None

    predictions = []
    times = []

    for i, (text, expected) in enumerate(FORMAL_EVENT_TESTS):
        prompt = f'Classify this financial event:\n\n"{text}"\n\nClassify into the appropriate category.'

        t0 = time.time()
        raw = llm_client.generate(
            prompt=prompt,
            system=EVENT_TYPE_CLASSIFIER_PROMPT,
            temperature=0.1,
            max_tokens=100,
        )
        elapsed_ms = (time.time() - t0) * 1000
        times.append(elapsed_ms)

        # Parse response
        try:
            cleaned = raw.strip()
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0]
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                parsed = json.loads(cleaned[start_idx:end_idx])
                pred = parsed.get("event_type", "unknown").lower().strip()
            else:
                pred = "unknown"
        except (json.JSONDecodeError, ValueError):
            pred = "unknown"

        # Normalize prediction
        if pred not in EVENT_TYPE_LABELS:
            pred = "unknown"

        predictions.append(
            {
                "text": text[:80],
                "expected": expected,
                "predicted": pred,
            }
        )

        if (i + 1) % 100 == 0:
            correct_so_far = sum(
                1 for p in predictions if p["expected"] == p["predicted"]
            )
            print(
                f"  ... {i+1}/500 done — running accuracy: {correct_so_far/(i+1)*100:.1f}%"
            )

    metrics = compute_metrics(predictions, EVENT_TYPE_LABELS)
    metrics["avg_time_ms"] = round(statistics.mean(times), 1)
    metrics["total_time_s"] = round(sum(times) / 1000, 1)
    metrics["model"] = ollama_model

    print(f"\n  Llama Results:")
    print(f"    Accuracy: {metrics['accuracy_pct']}%")
    print(f"    Macro F1: {metrics['macro_f1']}")
    print(f"    Avg time: {metrics['avg_time_ms']}ms per query")
    print(f"    Total time: {metrics['total_time_s']}s")

    print(f"\n    {'Category':<22} {'Correct':>8} {'Recall':>8} {'Prec':>8} {'F1':>8}")
    print(f"    {'─' * 55}")
    for cls in EVENT_TYPE_LABELS:
        m = metrics["per_class"][cls]
        print(
            f"    {cls:<22} {m['correct']:>5}/50 {m['recall']:>8.1%} {m['precision']:>8.1%} {m['f1']:>8.3f}"
        )

    return {"metrics": metrics, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description="Formal Financial 500 — BERT vs Llama")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=str, default="eval_formal_500_results.json")
    parser.add_argument(
        "--bert-only", action="store_true", help="Run only BERT evaluation"
    )
    parser.add_argument(
        "--llama-only", action="store_true", help="Run only Llama evaluation"
    )
    parser.add_argument("--bert-model", type=str, default="ProsusAI/finbert")
    args = parser.parse_args()

    print(f"Formal Financial Text Classification — 500 Statements")
    print(f"Dataset: 10 categories × 50 statements each")

    results = {
        "timestamp": datetime.now().isoformat(),
        "dataset": "formal_financial_500",
        "total_statements": 500,
        "categories": 10,
        "per_category": 50,
    }

    run_b = not args.llama_only
    run_l = not args.bert_only

    if run_b:
        bert_results = run_bert(verbose=args.verbose, model_name=args.bert_model)
        results["bert"] = bert_results["metrics"]

    if run_l:
        llama_results = run_llama(verbose=args.verbose)
        if llama_results:
            results["llama"] = llama_results["metrics"]

    # Head-to-head comparison
    if run_b and run_l and "llama" in results:
        print("\n" + "=" * 70)
        print("HEAD-TO-HEAD COMPARISON")
        print("=" * 70)
        b = results["bert"]
        l = results["llama"]

        print(f"\n  {'Metric':<25} {'BERT':>12} {'Llama':>12} {'Winner':>10}")
        print(f"  {'─' * 60}")
        print(
            f"  {'Accuracy':<25} {b['accuracy_pct']:>11.1f}% {l['accuracy_pct']:>11.1f}% {'BERT' if b['accuracy'] > l['accuracy'] else 'Llama':>10}"
        )
        print(
            f"  {'Macro F1':<25} {b['macro_f1']:>12.3f} {l['macro_f1']:>12.3f} {'BERT' if b['macro_f1'] > l['macro_f1'] else 'Llama':>10}"
        )
        print(
            f"  {'Avg Time':<25} {b['avg_time_ms']:>10.1f}ms {l['avg_time_ms']:>10.1f}ms {'BERT' if b['avg_time_ms'] < l['avg_time_ms'] else 'Llama':>10}"
        )
        print(
            f"  {'Speed Factor':<25} {'':>12} {l['avg_time_ms']/b['avg_time_ms']:>11.0f}x {'':>10}"
        )

        print(f"\n  Per-Category Winner:")
        print(f"  {'Category':<22} {'BERT F1':>8} {'Llama F1':>9} {'Winner':>8}")
        print(f"  {'─' * 50}")
        bert_wins = 0
        llama_wins = 0
        for cls in EVENT_TYPE_LABELS:
            bf1 = b["per_class"][cls]["f1"]
            lf1 = l["per_class"][cls]["f1"]
            winner = "BERT" if bf1 > lf1 else ("Llama" if lf1 > bf1 else "TIE")
            if bf1 > lf1:
                bert_wins += 1
            elif lf1 > bf1:
                llama_wins += 1
            print(f"  {cls:<22} {bf1:>8.3f} {lf1:>9.3f} {winner:>8}")
        print(f"\n  Category wins: BERT {bert_wins} — Llama {llama_wins}")

    # Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
