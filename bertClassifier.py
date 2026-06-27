"""
BERT Financial Classifier
═══════════════════════════════════════════════════════════════

Uses FinBERT (or base BERT) as a classification engine for two tasks:
1. Intent Classification (10 financial categories) — replaces Master Agent LLM call
2. Event Type Classification (10 event types) — replaces Ripple Agent Stage 1 LLM call

WHY BERT OVER LLM FOR CLASSIFICATION:
- Architecture: Bidirectional attention sees full context simultaneously
  vs decoder-only LLM that reads left-to-right
- Speed: 110M params → 5-15ms per classification (vs 600ms+ for 3B LLM)
- Determinism: Same input → same output every time, no temperature/sampling variance
- Calibration: Softmax outputs are real probabilities, not vague "high/medium/low"
- Efficiency: Fine-tune on 200 examples in 5 minutes on CPU

ARCHITECTURE:
  ┌─────────────────────────────────┐
  │  FinBERT (110M params)          │
  │  Pretrained on financial text   │
  │  + Classification Head          │
  │    (1 linear layer → N classes) │
  └─────────────────────────────────┘

SETUP:
    pip install torch transformers

USAGE:
    from bertClassifier import BERTFinancialClassifier

    clf = BERTFinancialClassifier(task="intent")
    result = clf.classify("should I do roth or traditional 401k")
    # → {"label": "retirement", "confidence": 0.94, "all_scores": {...}}

    clf_evt = BERTFinancialClassifier(task="event_type")
    result = clf_evt.classify("Apple announces M3 chip with 40% faster performance")
    # → {"label": "product_launch", "confidence": 0.91, "all_scores": {...}}
"""

import json
import time
import os
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel


# ═══════════════════════════════════════════════════════════════
# LABEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════

INTENT_LABELS = [
    "portfolio_risk",
    "market_news",
    "asset_allocation",
    "retirement",
    "tax_strategy",
    "stock_research",
    "sector_analysis",
    "dividend_income",
    "debt_management",
    "unknown",
]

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


# ═══════════════════════════════════════════════════════════════
# ZERO-SHOT BERT CLASSIFIER (No fine-tuning needed)
#
# Uses FinBERT embeddings + cosine similarity to category
# descriptions for classification WITHOUT any training data.
# This is the baseline — fine-tuned version would be better.
# ═══════════════════════════════════════════════════════════════

# Category descriptions used for zero-shot matching
INTENT_DESCRIPTIONS = {
    "portfolio_risk": "analyzing risk level volatility exposure danger of my investment portfolio holdings",
    "market_news": "current news earnings reports market movements stock price changes today recent events",
    "asset_allocation": "how to distribute allocate split money between stocks bonds investments rebalance diversify portfolio construction",
    "retirement": "retirement planning 401k IRA Roth pension social security retire savings withdrawal",
    "tax_strategy": "tax loss harvesting capital gains tax efficient investing wash sale tax implications deductions",
    "stock_research": "deep analysis specific company fundamentals valuation PE ratio balance sheet revenue growth competitive position",
    "sector_analysis": "industry sector trends performance outlook rotation technology energy healthcare financial sector",
    "dividend_income": "dividend investing yield payout ratio income generation DRIP dividend aristocrats passive income",
    "debt_management": "paying off debt student loans credit card mortgage refinance debt vs investing",
    "unknown": "weather food recipes sports entertainment travel cooking non-financial topics jokes poems",
}

EVENT_TYPE_DESCRIPTIONS = {
    "product_launch": "new product announcement feature release service launch device unveiled",
    "earnings_surprise": "quarterly earnings results revenue profit beat miss expectations financial performance report",
    "regulatory_action": "government regulation antitrust fine EU FTC SEC compliance policy enforcement lawsuit ruling",
    "supply_disruption": "supply chain shortage factory shutdown outage disruption production halt component scarcity",
    "management_change": "CEO departure executive hire leadership restructuring board change management transition",
    "merger_acquisition": "acquisition merger takeover buyout deal M&A purchase combine companies",
    "pricing_change": "price cut increase reduction discount fee change subscription cost adjustment",
    "tech_breakthrough": "technology breakthrough patent innovation research milestone technical achievement",
    "partnership": "partnership alliance collaboration joint venture strategic agreement investment deal",
    "geopolitical": "trade war sanctions tariffs political tension international conflict embargo restriction",
}


class BERTFinancialClassifier:
    """
    BERT-based financial text classifier using zero-shot embedding similarity.

    For the capstone prototype, this uses zero-shot classification via
    cosine similarity between the query embedding and pre-computed
    category description embeddings. No training data required.

    For production / fine-tuned version, replace with:
    AutoModelForSequenceClassification fine-tuned on labeled data.
    """

    def __init__(self, task: str = "intent", model_name: str = "ProsusAI/finbert"):
        """
        Args:
            task: "intent" for query classification, "event_type" for event parsing
            model_name: HuggingFace model name. Options:
                - "ProsusAI/finbert" (financial domain, recommended)
                - "bert-base-uncased" (general purpose)
                - "yiyanghkust/finbert-tone" (financial sentiment)
        """
        self.task = task
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading {model_name} for {task} classification...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Set up labels and descriptions
        if task == "intent":
            self.labels = INTENT_LABELS
            self.descriptions = INTENT_DESCRIPTIONS
        elif task == "event_type":
            self.labels = EVENT_TYPE_LABELS
            self.descriptions = EVENT_TYPE_DESCRIPTIONS
        else:
            raise ValueError(f"Unknown task: {task}. Use 'intent' or 'event_type'.")

        # Pre-compute embeddings for all category descriptions
        self._category_embeddings = self._compute_category_embeddings()
        print(f"Ready. {len(self.labels)} categories, device={self.device}")

    def _get_embedding(self, text: str) -> torch.Tensor:
        """Get sentence embedding from BERT (mean pooling over tokens)."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Mean pooling: average all token embeddings (excluding padding)
            attention_mask = inputs["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state
            masked_embeddings = token_embeddings * attention_mask
            summed = masked_embeddings.sum(dim=1)
            counts = attention_mask.sum(dim=1)
            mean_pooled = summed / counts

        return mean_pooled.squeeze(0)

    def _compute_category_embeddings(self) -> dict:
        """Pre-compute embeddings for all category descriptions."""
        embeddings = {}
        for label in self.labels:
            desc = self.descriptions[label]
            embeddings[label] = self._get_embedding(desc)
        return embeddings

    def classify(self, text: str) -> dict:
        """
        Classify a text query into one of the predefined categories.

        Returns:
            {
                "label": "retirement",
                "confidence": 0.94,
                "all_scores": {"retirement": 0.94, "tax_strategy": 0.03, ...},
                "time_ms": 12.3
            }
        """
        start = time.time()

        # Get embedding for input text
        query_embedding = self._get_embedding(text)

        # Compute cosine similarity with each category
        scores = {}
        for label, cat_embedding in self._category_embeddings.items():
            similarity = F.cosine_similarity(
                query_embedding.unsqueeze(0),
                cat_embedding.unsqueeze(0),
            ).item()
            scores[label] = similarity

        # Convert similarities to probabilities via softmax
        # Scale by temperature to sharpen distribution
        score_tensor = (
            torch.tensor([scores[l] for l in self.labels]) * 5.0
        )  # temperature scaling
        probs = F.softmax(score_tensor, dim=0)

        prob_dict = {
            label: round(probs[i].item(), 4) for i, label in enumerate(self.labels)
        }
        best_label = max(prob_dict, key=prob_dict.get)
        best_conf = prob_dict[best_label]

        elapsed_ms = (time.time() - start) * 1000

        return {
            "label": best_label,
            "confidence": round(best_conf, 4),
            "all_scores": prob_dict,
            "time_ms": round(elapsed_ms, 1),
        }

    def classify_batch(self, texts: list) -> list:
        """Classify multiple texts efficiently."""
        return [self.classify(t) for t in texts]


# ═══════════════════════════════════════════════════════════════
# FINE-TUNED CLASSIFIER (for when you have training data)
# ═══════════════════════════════════════════════════════════════


class BERTFineTunedClassifier:
    """
    Fine-tuned BERT classifier using AutoModelForSequenceClassification.

    This is what you'd use AFTER fine-tuning on your labeled dataset.
    The fine-tuning script is in fine_tune_bert.py.

    Usage:
        clf = BERTFineTunedClassifier(
            model_path="./models/finbert-intent-classifier",
            labels=INTENT_LABELS
        )
        result = clf.classify("should I do roth or traditional 401k")
    """

    def __init__(self, model_path: str, labels: list):
        self.labels = labels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading fine-tuned model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=len(labels)
        ).to(self.device)
        self.model.eval()
        print(f"Ready. {len(labels)} classes, device={self.device}")

    def classify(self, text: str) -> dict:
        """Classify with fine-tuned model."""
        start = time.time()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze(0)

        prob_dict = {
            label: round(probs[i].item(), 4) for i, label in enumerate(self.labels)
        }
        best_label = max(prob_dict, key=prob_dict.get)
        elapsed_ms = (time.time() - start) * 1000

        return {
            "label": best_label,
            "confidence": round(prob_dict[best_label], 4),
            "all_scores": prob_dict,
            "time_ms": round(elapsed_ms, 1),
        }
