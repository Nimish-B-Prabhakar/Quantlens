"""
Held-Out Evaluation — Fine-Tuned FinBERT on 500 NEW Statements
═══════════════════════════════════════════════════════════════

TRUE generalization test. The model has NEVER seen these 500
statements during training. Different companies, different
phrasing, different scenarios.

USAGE:
    python eval_holdout_500.py
    python eval_holdout_500.py --output eval_holdout_results.json
"""

import json
import time
import os
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import classification_report, confusion_matrix

from holdout_event_dataset import HOLDOUT_EVENT_TESTS


EVENT_TYPE_LABELS = [
    "product_launch",
    "earnings_surprise",
    "regulatory_action",
    "supply_disruption",
    "management_change",
    "merger_acquisition",
    "pricing_change",
    "tech_breakthrough",
    "partnership",
    "geopolitical",
]

LABEL_TO_ID = {label: idx for idx, label in enumerate(EVENT_TYPE_LABELS)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(EVENT_TYPE_LABELS)}
MODEL_DIR = "./models/finbert-event-classifier"


class FinBERTClassifier(nn.Module):
    def __init__(
        self,
        model_name="ProsusAI/finbert",
        num_classes=10,
        freeze_layers=8,
        dropout=0.3,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


def main():
    parser = argparse.ArgumentParser(description="Held-Out Evaluation")
    parser.add_argument("--output", type=str, default="eval_holdout_results.json")
    args = parser.parse_args()

    print("=" * 70)
    print("HELD-OUT GENERALIZATION TEST — 500 NEW Statements")
    print("=" * 70)
    print("  Model: Fine-tuned FinBERT (trained on original 500)")
    print("  Test set: 500 COMPLETELY NEW statements (never seen)")
    print(f"  Categories: {len(EVENT_TYPE_LABELS)} × 50 each")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Load model
    if not os.path.exists(MODEL_DIR):
        print(f"\n  ERROR: No model at {MODEL_DIR}. Run fine_tune_bert.py first.")
        return

    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        config = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = FinBERTClassifier(
        model_name=config["base_model"],
        num_classes=config["num_classes"],
        freeze_layers=config["freeze_layers"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(
        torch.load(
            os.path.join(MODEL_DIR, "model.pt"), map_location=device, weights_only=True
        )
    )
    model.eval()
    print("  Model loaded successfully.\n")

    # Run evaluation
    predictions = []
    confidences = []
    times = []
    errors = []

    with torch.no_grad():
        for i, (text, expected) in enumerate(HOLDOUT_EVENT_TESTS):
            t0 = time.time()

            encoding = tokenizer(
                text,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)

            logits = model(encoding["input_ids"], encoding["attention_mask"])
            probs = torch.softmax(logits, dim=-1).squeeze(0)

            elapsed_ms = (time.time() - t0) * 1000
            times.append(elapsed_ms)

            pred_id = probs.argmax().item()
            pred_label = ID_TO_LABEL[pred_id]
            confidence = probs[pred_id].item()

            predictions.append(
                {
                    "text": text[:80],
                    "expected": expected,
                    "predicted": pred_label,
                    "confidence": round(confidence, 4),
                }
            )
            confidences.append(confidence)

            if pred_label != expected:
                errors.append(
                    {
                        "text": text[:100],
                        "expected": expected,
                        "predicted": pred_label,
                        "confidence": round(confidence, 4),
                        "runner_up": ID_TO_LABEL[
                            probs.argsort(descending=True)[1].item()
                        ],
                        "runner_up_conf": round(
                            probs.sort(descending=True).values[1].item(), 4
                        ),
                    }
                )

            if (i + 1) % 100 == 0:
                correct_so_far = sum(
                    1 for p in predictions if p["expected"] == p["predicted"]
                )
                print(
                    f"  ... {i+1}/500 — running accuracy: {correct_so_far/(i+1)*100:.1f}%"
                )

    # Results
    y_true = [p["expected"] for p in predictions]
    y_pred = [p["predicted"] for p in predictions]
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)

    print(f"\n{'=' * 70}")
    print(f"RESULTS: HELD-OUT GENERALIZATION")
    print(f"{'=' * 70}")
    print(f"\n  Overall Accuracy: {accuracy:.1%} ({correct}/{len(y_true)})")
    print(f"  Avg Confidence: {sum(confidences)/len(confidences):.3f}")
    print(f"  Avg Inference Time: {sum(times)/len(times):.1f}ms")

    # Classification report
    print(f"\n  Classification Report:")
    report = classification_report(
        y_true, y_pred, target_names=EVENT_TYPE_LABELS, digits=3
    )
    for line in report.split("\n"):
        print(f"    {line}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=EVENT_TYPE_LABELS)
    print(f"\n  Confusion Matrix (rows=true, cols=predicted):")
    header = "  " + " " * 18 + "".join(f"{l[:6]:>7}" for l in EVENT_TYPE_LABELS)
    print(header)
    for i, row in enumerate(cm):
        label = EVENT_TYPE_LABELS[i][:16]
        row_str = "".join(f"{v:>7}" for v in row)
        print(f"  {label:<18}{row_str}")

    # Error analysis
    if errors:
        print(f"\n  ERRORS ({len(errors)} total):")
        for e in errors:
            print(f"    \"{e['text']}\"")
            print(
                f"      Expected: {e['expected']} → Got: {e['predicted']} (conf: {e['confidence']:.2f})"
            )
            print(f"      Runner-up: {e['runner_up']} ({e['runner_up_conf']:.2f})")

    # Compare with training set performance
    print(f"\n{'=' * 70}")
    print(f"GENERALIZATION COMPARISON")
    print(f"{'=' * 70}")
    print(f"  Training set (500 seen statements):     99.2% accuracy")
    print(f"  Held-out set (500 NEW statements):      {accuracy:.1%} accuracy")
    gap = 0.992 - accuracy
    if gap < 0.03:
        print(f"  Gap: {gap:.1%} — EXCELLENT generalization, minimal overfitting")
    elif gap < 0.08:
        print(f"  Gap: {gap:.1%} — Good generalization, slight overfitting")
    else:
        print(f"  Gap: {gap:.1%} — Significant overfitting detected")

    # Save
    per_class = {}
    for cls in EVENT_TYPE_LABELS:
        cls_preds = [
            (p["expected"], p["predicted"]) for p in predictions if p["expected"] == cls
        ]
        tp = sum(1 for t, p in cls_preds if t == p)
        per_class[cls] = {
            "support": len(cls_preds),
            "correct": tp,
            "recall": round(tp / len(cls_preds), 3),
        }

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "finbert-event-classifier (fine-tuned)",
        "test_set": "holdout_500_new_statements",
        "total": len(predictions),
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "accuracy_pct": round(accuracy * 100, 1),
        "avg_confidence": round(sum(confidences) / len(confidences), 3),
        "avg_time_ms": round(sum(times) / len(times), 1),
        "per_class": per_class,
        "errors": errors,
        "generalization_gap": round(gap, 3),
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {args.output}")


if __name__ == "__main__":
    main()
