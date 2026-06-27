"""
Stock Enrichment Service
Provides financial metadata (sector, beta, market cap, classification) for stocks.

CURRENT: Uses a local lookup table with known stocks.
FUTURE: Swap to Yahoo Finance API, Financial Modeling Prep, or Alpha Vantage.

The interface stays the same either way — callers just call enrich(ticker)
and get back a dict of financial metadata.
"""

from typing import Optional


# ═══════════════════════════════════════════════════════════════
# STOCK METADATA DATABASE
# In production, this would be fetched from Yahoo Finance / FMP API.
# For now, this covers all stocks in our 5 mock portfolios.
#
# Fields:
#   sector      - GICS sector classification
#   industry    - More specific industry
#   beta        - 5-year monthly beta vs S&P 500 (>1 = more volatile)
#   market_cap  - Approximate market cap category
#   is_dividend - Pays regular dividends
#   is_leveraged- Is a leveraged/inverse ETF
#   asset_class - equity, etf, bond_etf, leveraged_etf, crypto_adjacent, cash
# ═══════════════════════════════════════════════════════════════

STOCK_DATABASE = {
    # ── Bond / Fixed Income ETFs ──────────────────────────────
    "BND": {
        "sector": "Fixed Income",
        "industry": "Total Bond Market",
        "beta": 0.05,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "bond_etf",
    },
    "AGG": {
        "sector": "Fixed Income",
        "industry": "Aggregate Bond",
        "beta": 0.04,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "bond_etf",
    },
    "TLT": {
        "sector": "Fixed Income",
        "industry": "Long-Term Treasury",
        "beta": 0.15,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "bond_etf",
    },
    "VCIT": {
        "sector": "Fixed Income",
        "industry": "Corporate Bond",
        "beta": 0.08,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "bond_etf",
    },
    # ── Broad Market / Index ETFs ─────────────────────────────
    "VOO": {
        "sector": "Broad Market",
        "industry": "S&P 500 Index",
        "beta": 1.0,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "etf",
    },
    "VTI": {
        "sector": "Broad Market",
        "industry": "Total Stock Market",
        "beta": 1.0,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "etf",
    },
    "VXUS": {
        "sector": "International",
        "industry": "Total International",
        "beta": 0.85,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "etf",
    },
    "SCHD": {
        "sector": "Broad Market",
        "industry": "Dividend Equity",
        "beta": 0.8,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "etf",
    },
    "VYM": {
        "sector": "Broad Market",
        "industry": "High Dividend Yield",
        "beta": 0.75,
        "market_cap": "etf",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "etf",
    },
    # ── Leveraged ETFs ────────────────────────────────────────
    "TQQQ": {
        "sector": "Leveraged",
        "industry": "3x Nasdaq 100",
        "beta": 3.0,
        "market_cap": "etf",
        "is_dividend": False,
        "is_leveraged": True,
        "asset_class": "leveraged_etf",
    },
    "SOXL": {
        "sector": "Leveraged",
        "industry": "3x Semiconductor",
        "beta": 3.5,
        "market_cap": "etf",
        "is_dividend": False,
        "is_leveraged": True,
        "asset_class": "leveraged_etf",
    },
    # ── Technology ────────────────────────────────────────────
    "AAPL": {
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "beta": 1.2,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "MSFT": {
        "sector": "Technology",
        "industry": "Software",
        "beta": 1.1,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "NVDA": {
        "sector": "Technology",
        "industry": "Semiconductors",
        "beta": 1.7,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "GOOGL": {
        "sector": "Technology",
        "industry": "Internet Services",
        "beta": 1.15,
        "market_cap": "mega",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "META": {
        "sector": "Technology",
        "industry": "Social Media",
        "beta": 1.3,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "AMD": {
        "sector": "Technology",
        "industry": "Semiconductors",
        "beta": 1.8,
        "market_cap": "large",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "PLTR": {
        "sector": "Technology",
        "industry": "Data Analytics",
        "beta": 2.2,
        "market_cap": "mid",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "CRWD": {
        "sector": "Technology",
        "industry": "Cybersecurity",
        "beta": 1.5,
        "market_cap": "large",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "SNOW": {
        "sector": "Technology",
        "industry": "Cloud Computing",
        "beta": 1.6,
        "market_cap": "large",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "SHOP": {
        "sector": "Technology",
        "industry": "E-Commerce Platform",
        "beta": 2.0,
        "market_cap": "large",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Consumer / E-Commerce ─────────────────────────────────
    "AMZN": {
        "sector": "Consumer Discretionary",
        "industry": "E-Commerce",
        "beta": 1.2,
        "market_cap": "mega",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "TSLA": {
        "sector": "Consumer Discretionary",
        "industry": "Electric Vehicles",
        "beta": 2.1,
        "market_cap": "mega",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "COST": {
        "sector": "Consumer Staples",
        "industry": "Retail",
        "beta": 0.7,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "KO": {
        "sector": "Consumer Staples",
        "industry": "Beverages",
        "beta": 0.55,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "PEP": {
        "sector": "Consumer Staples",
        "industry": "Beverages",
        "beta": 0.6,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "PG": {
        "sector": "Consumer Staples",
        "industry": "Household Products",
        "beta": 0.4,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Healthcare ────────────────────────────────────────────
    "JNJ": {
        "sector": "Healthcare",
        "industry": "Pharmaceuticals",
        "beta": 0.5,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "UNH": {
        "sector": "Healthcare",
        "industry": "Health Insurance",
        "beta": 0.8,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "PFE": {
        "sector": "Healthcare",
        "industry": "Pharmaceuticals",
        "beta": 0.7,
        "market_cap": "large",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "ABT": {
        "sector": "Healthcare",
        "industry": "Medical Devices",
        "beta": 0.75,
        "market_cap": "large",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "MRNA": {
        "sector": "Healthcare",
        "industry": "Biotechnology",
        "beta": 1.9,
        "market_cap": "mid",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "CRSP": {
        "sector": "Healthcare",
        "industry": "Gene Editing",
        "beta": 2.0,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Financials ────────────────────────────────────────────
    "BRK.B": {
        "sector": "Financials",
        "industry": "Conglomerate",
        "beta": 0.6,
        "market_cap": "mega",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "V": {
        "sector": "Financials",
        "industry": "Payment Processing",
        "beta": 0.9,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "JPM": {
        "sector": "Financials",
        "industry": "Banking",
        "beta": 1.1,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "SOFI": {
        "sector": "Financials",
        "industry": "Fintech",
        "beta": 2.3,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Energy ────────────────────────────────────────────────
    "XOM": {
        "sector": "Energy",
        "industry": "Oil & Gas",
        "beta": 0.9,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "CVX": {
        "sector": "Energy",
        "industry": "Oil & Gas",
        "beta": 1.0,
        "market_cap": "mega",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "OXY": {
        "sector": "Energy",
        "industry": "Oil & Gas",
        "beta": 1.5,
        "market_cap": "mid",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Utilities ─────────────────────────────────────────────
    "NEE": {
        "sector": "Utilities",
        "industry": "Renewable Energy",
        "beta": 0.65,
        "market_cap": "large",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "DUK": {
        "sector": "Utilities",
        "industry": "Electric Utility",
        "beta": 0.45,
        "market_cap": "large",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "SO": {
        "sector": "Utilities",
        "industry": "Electric Utility",
        "beta": 0.4,
        "market_cap": "large",
        "is_dividend": True,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    # ── Crypto-Adjacent ───────────────────────────────────────
    "COIN": {
        "sector": "Financials",
        "industry": "Crypto Exchange",
        "beta": 2.8,
        "market_cap": "large",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "crypto_adjacent",
    },
    "MARA": {
        "sector": "Technology",
        "industry": "Bitcoin Mining",
        "beta": 3.5,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "crypto_adjacent",
    },
    "MSTR": {
        "sector": "Technology",
        "industry": "Bitcoin Treasury",
        "beta": 3.2,
        "market_cap": "mid",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "crypto_adjacent",
    },
    # ── Meme / Speculative ────────────────────────────────────
    "GME": {
        "sector": "Consumer Discretionary",
        "industry": "Retail",
        "beta": 2.5,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "AMC": {
        "sector": "Communication Services",
        "industry": "Entertainment",
        "beta": 2.8,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "RIVN": {
        "sector": "Consumer Discretionary",
        "industry": "Electric Vehicles",
        "beta": 2.4,
        "market_cap": "small",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
    "DKNG": {
        "sector": "Consumer Discretionary",
        "industry": "Online Gambling",
        "beta": 2.0,
        "market_cap": "mid",
        "is_dividend": False,
        "is_leveraged": False,
        "asset_class": "equity",
    },
}


class StockEnrichmentService:
    """
    Enriches raw ticker symbols with financial metadata.

    Current implementation: local lookup table.
    Future: Replace _lookup() with API calls to Yahoo Finance, FMP, etc.

    The public interface (enrich, enrich_batch) stays the same either way.
    """

    def __init__(self):
        self.db = STOCK_DATABASE
        self._cache = {}  # Cache for API calls (future use)

    def enrich(self, ticker: str) -> dict:
        """
        Get financial metadata for a single ticker.

        Returns:
            dict with sector, industry, beta, market_cap, is_dividend,
            is_leveraged, asset_class. Returns defaults for unknown tickers.
        """
        if not ticker:
            return self._unknown_stock(ticker)

        ticker = ticker.upper().strip()

        # Check local database
        if ticker in self.db:
            data = self.db[ticker].copy()
            data["ticker"] = ticker
            data["enriched"] = True
            return data

        # Unknown stock — return conservative defaults
        return self._unknown_stock(ticker)

    def enrich_batch(self, tickers: list) -> dict:
        """
        Enrich multiple tickers at once.
        Returns: {ticker: enrichment_data, ...}

        In production with an API, this would be a single batch request
        instead of N individual calls.
        """
        return {ticker: self.enrich(ticker) for ticker in tickers}

    def _unknown_stock(self, ticker: str) -> dict:
        """Default metadata for stocks not in our database."""
        return {
            "ticker": ticker,
            "sector": "Unknown",
            "industry": "Unknown",
            "beta": 1.5,  # Assume above-average risk for unknowns
            "market_cap": "unknown",
            "is_dividend": False,
            "is_leveraged": False,
            "asset_class": "equity",
            "enriched": False,
        }

    def get_risk_classification(self, enrichment: dict) -> str:
        """
        Classify a single stock's risk level based on its enrichment data.

        Returns: "low", "medium", or "high"
        """
        beta = enrichment.get("beta", 1.5)
        asset_class = enrichment.get("asset_class", "equity")
        market_cap = enrichment.get("market_cap", "unknown")
        is_leveraged = enrichment.get("is_leveraged", False)

        # Leveraged ETFs are always high risk
        if is_leveraged:
            return "high"

        # Crypto-adjacent is always high risk
        if asset_class == "crypto_adjacent":
            return "high"

        # Bond ETFs are always low risk
        if asset_class == "bond_etf":
            return "low"

        # Cash is no risk
        if asset_class == "cash":
            return "low"

        # Broad market index ETFs are low-medium
        if asset_class == "etf":
            return "low" if beta <= 0.9 else "medium"

        # For equities, use beta + market cap
        if beta <= 0.7 and market_cap in ("mega", "large"):
            return "low"
        elif beta <= 1.3 and market_cap in ("mega", "large"):
            return "medium"
        elif beta > 1.8 or market_cap in ("small", "micro"):
            return "high"
        else:
            return "medium"
