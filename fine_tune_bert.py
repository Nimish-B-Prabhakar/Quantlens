"""
FinBERT Fine-Tuning for Financial Event Classification
═══════════════════════════════════════════════════════════════

Fine-tunes ProsusAI/finbert on our 500 labeled formal financial
event statements to create a high-accuracy, low-latency classifier.

WHAT THIS DOES:
1. Takes FinBERT (pre-trained on financial text, 110M params)
2. Adds a classification head (1 linear layer → 10 event types)
3. Trains on 400 examples (80%), validates on 100 (20%)
4. Saves the fine-tuned model for inference

WHY FINE-TUNING WORKS HERE:
Zero-shot BERT got 67% — it was comparing embeddings to hand-written
category descriptions. Fine-tuning instead trains a classification
head that learns the decision boundary FROM DATA. The model sees
actual examples of "this text = earnings_surprise" and learns the
pattern directly. Expected improvement: 67% → 90%+.

TRAINING DETAILS:
- Freeze bottom 8 of 12 BERT layers (preserve general knowledge)
- Train top 4 layers + classification head (learn task-specific features)
- Learning rate: 2e-5 (standard for BERT fine-tuning)
- Epochs: 10 with early stopping (patience=3)
- Batch size: 16
- Optimizer: AdamW with weight decay 0.01

USAGE:
    # Train and save model
    python fine_tune_bert.py

    # Train with custom settings
    python fine_tune_bert.py --epochs 15 --lr 3e-5

    # Evaluate only (if model already trained)
    python fine_tune_bert.py --eval-only

REQUIREMENTS:
    pip install torch transformers scikit-learn
"""

import os
import json
import time
import argparse
import random
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from formal_event_dataset import FORMAL_EVENT_TESTS


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════


class EventDataset(Dataset):
    """PyTorch Dataset for financial event classification."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ═══════════════════════════════════════════════════════════════
# MODEL: FinBERT + Classification Head
# ═══════════════════════════════════════════════════════════════


class FinBERTClassifier(nn.Module):
    """
    FinBERT with a classification head for event type classification.

    Architecture:
        FinBERT encoder (110M params, partially frozen)
            → [CLS] token embedding (768-dim)
            → Dropout (0.3)
            → Linear (768 → 10 classes)
    """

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

        # Freeze bottom N layers to preserve general knowledge
        # Only train top layers + classification head
        if freeze_layers > 0:
            # Freeze embeddings
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            # Freeze bottom encoder layers
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"  Parameters: {total:,} total, {trainable:,} trainable ({trainable/total*100:.1f}%)"
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


# ═══════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════


def train_model(args):
    """Full training pipeline."""
    print("\n" + "=" * 70)
    print("FinBERT FINE-TUNING FOR EVENT TYPE CLASSIFICATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print(f"  Base model: {args.model_name}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Frozen layers: {args.freeze_layers}")

    # ── Prepare Data ──────────────────────────────────────────
    texts = [t for t, _ in FORMAL_EVENT_TESTS]
    labels = [LABEL_TO_ID[l] for _, l in FORMAL_EVENT_TESTS]

    # Stratified split: 80% train, 20% validation
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\n  Data split: {len(train_texts)} train, {len(val_texts)} val")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_dataset = EventDataset(train_texts, train_labels, tokenizer)
    val_dataset = EventDataset(val_texts, val_labels, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # ── Build Model ───────────────────────────────────────────
    model = FinBERTClassifier(
        model_name=args.model_name,
        num_classes=len(EVENT_TYPE_LABELS),
        freeze_layers=args.freeze_layers,
        dropout=args.dropout,
    ).to(device)

    # ── Optimizer & Scheduler ─────────────────────────────────
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    criterion = nn.CrossEntropyLoss()

    # ── Training Loop ─────────────────────────────────────────
    best_val_acc = 0
    patience_counter = 0
    training_history = []

    print(
        f"\n  {'Epoch':>5} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>9} {'Time':>7}"
    )
    print(f"  {'─' * 55}")

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels_batch)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels_batch).sum().item()
            total += labels_batch.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_batch = batch["label"].to(device)

                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels_batch)

                val_loss += loss.item()
                preds = logits.argmax(dim=-1)
                val_correct += (preds == labels_batch).sum().item()
                val_total += labels_batch.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        epoch_time = time.time() - epoch_start

        training_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            marker = " ← best"
            # Save best model
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "model.pt"))
            tokenizer.save_pretrained(MODEL_DIR)
            # Save config
            with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
                json.dump(
                    {
                        "base_model": args.model_name,
                        "num_classes": len(EVENT_TYPE_LABELS),
                        "labels": EVENT_TYPE_LABELS,
                        "freeze_layers": args.freeze_layers,
                        "dropout": args.dropout,
                    },
                    f,
                    indent=2,
                )
        else:
            patience_counter += 1

        print(
            f"  {epoch+1:>5} {train_loss:>11.4f} {train_acc:>9.1%} {val_loss:>10.4f} {val_acc:>8.1%} {epoch_time:>6.1f}s{marker}"
        )

        # Early stopping
        if patience_counter >= args.patience:
            print(
                f"\n  Early stopping at epoch {epoch+1} (no improvement for {args.patience} epochs)"
            )
            break

    print(f"\n  Best validation accuracy: {best_val_acc:.1%}")
    print(f"  Model saved to: {MODEL_DIR}")

    return training_history, best_val_acc


# ═══════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════


def evaluate_model(args):
    """Evaluate saved fine-tuned model on full dataset."""
    print("\n" + "=" * 70)
    print("EVALUATING FINE-TUNED FinBERT")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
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

    # Run on ALL 500 statements
    texts = [t for t, _ in FORMAL_EVENT_TESTS]
    labels = [LABEL_TO_ID[l] for _, l in FORMAL_EVENT_TESTS]

    predictions = []
    confidences = []
    times = []

    with torch.no_grad():
        for i, (text, expected_label) in enumerate(FORMAL_EVENT_TESTS):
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
                    "expected": expected_label,
                    "predicted": pred_label,
                    "confidence": round(confidence, 4),
                }
            )
            confidences.append(confidence)

    # Compute metrics
    y_true = [p["expected"] for p in predictions]
    y_pred = [p["predicted"] for p in predictions]

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)

    print(f"\n  Overall Accuracy: {accuracy:.1%} ({correct}/{len(y_true)})")
    print(f"  Avg Confidence: {sum(confidences)/len(confidences):.3f}")
    print(f"  Avg Inference Time: {sum(times)/len(times):.1f}ms")
    print(f"  Total Inference Time: {sum(times)/1000:.1f}s")

    # Per-class report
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

    # Save results
    per_class = {}
    for cls in EVENT_TYPE_LABELS:
        cls_preds = [
            (p["expected"], p["predicted"]) for p in predictions if p["expected"] == cls
        ]
        cls_correct = sum(1 for t, p in cls_preds if t == p)
        per_class[cls] = {
            "support": len(cls_preds),
            "correct": cls_correct,
            "recall": round(cls_correct / len(cls_preds), 3) if cls_preds else 0,
        }

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "finbert-event-classifier (fine-tuned)",
        "base_model": config["base_model"],
        "dataset": "formal_financial_500",
        "total": len(predictions),
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "accuracy_pct": round(accuracy * 100, 1),
        "avg_confidence": round(sum(confidences) / len(confidences), 3),
        "avg_time_ms": round(sum(times) / len(times), 1),
        "per_class": per_class,
        "predictions": predictions,
    }

    output_file = (
        args.output if hasattr(args, "output") else "eval_finbert_finetuned.json"
    )
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_file}")

    return results


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune FinBERT for event classification"
    )
    parser.add_argument("--model-name", type=str, default="ProsusAI/finbert")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--freeze-layers",
        type=int,
        default=8,
        help="Number of BERT layers to freeze (0-12)",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--patience", type=int, default=3, help="Early stopping patience"
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="Skip training, evaluate saved model"
    )
    parser.add_argument("--output", type=str, default="eval_finbert_finetuned.json")
    args = parser.parse_args()

    if args.eval_only:
        if not os.path.exists(MODEL_DIR):
            print(f"ERROR: No saved model at {MODEL_DIR}. Train first.")
            return
        evaluate_model(args)
    else:
        # Train
        random.seed(42)
        torch.manual_seed(42)
        history, best_acc = train_model(args)

        # Evaluate
        evaluate_model(args)

        # Save training history
        with open("training_history_bert.json", "w") as f:
            json.dump({"history": history, "best_val_acc": best_acc}, f, indent=2)
        print(f"\n  Training history saved to: training_history_bert.json")


if __name__ == "__main__":
    main()
