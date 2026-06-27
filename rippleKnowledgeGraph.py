"""
Static Financial Knowledge Graph
═══════════════════════════════════════════════════════════════

A structured representation of financial entity relationships
used for systematic Ring 1 ripple effect discovery.

DESIGN PHILOSOPHY:
In the full AFRED system (PhD-level), this graph would be dynamically
constructed from SEC filings, earnings calls, and news using LLM-based
NER and relation extraction. For this capstone prototype, we build it
manually — but the STRUCTURE is identical to what the dynamic version
would produce. This means:

1. The RippleAgent code doesn't care how the graph was built
2. Swapping in a dynamic graph later requires zero agent changes
3. We can validate the agent architecture independently of graph construction

GRAPH STRUCTURE:
- Nodes: Companies with metadata (sector, revenue segments, market cap)
- Edges: Typed, directed relationships with strength and revenue exposure
- Query: Given a source entity + event type → return relevant connected entities

RELATIONSHIP TYPES:
- competitor:       Sells substitutable products in same market
- supplier:         Provides components, materials, or services TO the source
- customer:         Buys from or depends on the source's products
- tech_dependency:  Relies on same technology standard or platform
- complementary:    Products used alongside the source's products
- sector_peer:      Same sector, affected by same macro forces
- shared_resource:  Competes for same limited resources (fab capacity, talent)

SUPPORTED EVENT TYPES AND EDGE ACTIVATION:
- product_launch:    [competitor, supplier, complementary, customer]
- earnings_surprise: [competitor, sector_peer]
- regulatory_action: [sector_peer, competitor]
- supply_disruption: [customer, shared_resource, competitor]
- management_change: [competitor, supplier, customer]
- merger_acquisition:[competitor, supplier, customer, sector_peer]
- pricing_change:    [competitor, customer]
- tech_breakthrough: [competitor, tech_dependency, supplier]
- partnership:       [competitor, complementary, supplier]
- geopolitical:      [supplier, customer, sector_peer]
"""

from typing import Optional


# ═══════════════════════════════════════════════════════════════
# COMPANY NODES
# ═══════════════════════════════════════════════════════════════

COMPANIES = {
    # ── Technology: Consumer Electronics & Semiconductors ──────
    "AAPL": {
        "name": "Apple Inc.",
        "sector": "Technology",
        "sub_sector": "Consumer Electronics / Semiconductors",
        "revenue_segments": {
            "iPhone": 0.52,
            "Services": 0.22,
            "Mac": 0.10,
            "iPad": 0.08,
            "Wearables": 0.08,
        },
        "market_cap_tier": "mega",
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "sector": "Technology",
        "sub_sector": "Software / Cloud",
        "revenue_segments": {
            "Intelligent Cloud (Azure)": 0.43,
            "Productivity (Office/LinkedIn)": 0.33,
            "Personal Computing (Windows/Xbox)": 0.24,
        },
        "market_cap_tier": "mega",
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "sector": "Technology",
        "sub_sector": "Search / Cloud / Advertising",
        "revenue_segments": {
            "Google Advertising": 0.77,
            "Google Cloud": 0.11,
            "YouTube Ads": 0.10,
            "Other Bets": 0.02,
        },
        "market_cap_tier": "mega",
    },
    "AMZN": {
        "name": "Amazon.com Inc.",
        "sector": "Technology",
        "sub_sector": "E-Commerce / Cloud",
        "revenue_segments": {
            "Online Stores": 0.40,
            "AWS": 0.17,
            "Third-Party Seller": 0.24,
            "Advertising": 0.08,
            "Subscriptions": 0.07,
            "Physical Stores": 0.04,
        },
        "market_cap_tier": "mega",
    },
    "META": {
        "name": "Meta Platforms Inc.",
        "sector": "Technology",
        "sub_sector": "Social Media / Advertising",
        "revenue_segments": {
            "Family of Apps (FB/IG/WhatsApp)": 0.97,
            "Reality Labs": 0.03,
        },
        "market_cap_tier": "mega",
    },
    "NVDA": {
        "name": "NVIDIA Corporation",
        "sector": "Technology",
        "sub_sector": "Semiconductors / AI",
        "revenue_segments": {
            "Data Center (AI GPUs)": 0.83,
            "Gaming": 0.10,
            "Professional Visualization": 0.03,
            "Automotive": 0.03,
        },
        "market_cap_tier": "mega",
    },
    "AMD": {
        "name": "Advanced Micro Devices",
        "sector": "Technology",
        "sub_sector": "Semiconductors",
        "revenue_segments": {
            "Data Center": 0.50,
            "Client (PC)": 0.25,
            "Gaming": 0.13,
            "Embedded": 0.12,
        },
        "market_cap_tier": "large",
    },
    "INTC": {
        "name": "Intel Corporation",
        "sector": "Technology",
        "sub_sector": "Semiconductors / Foundry",
        "revenue_segments": {
            "Client Computing (PC)": 0.50,
            "Data Center & AI": 0.30,
            "Network & Edge": 0.10,
            "Foundry Services": 0.05,
            "Mobileye": 0.05,
        },
        "market_cap_tier": "large",
    },
    "TSM": {
        "name": "Taiwan Semiconductor (TSMC)",
        "sector": "Technology",
        "sub_sector": "Semiconductor Foundry",
        "revenue_segments": {
            "Advanced Process (5nm/3nm)": 0.60,
            "Mature Process": 0.30,
            "Packaging & Testing": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "AVGO": {
        "name": "Broadcom Inc.",
        "sector": "Technology",
        "sub_sector": "Semiconductors / Infrastructure Software",
        "revenue_segments": {
            "Semiconductor Solutions": 0.55,
            "Infrastructure Software (VMware)": 0.45,
        },
        "market_cap_tier": "mega",
    },
    "QCOM": {
        "name": "Qualcomm Inc.",
        "sector": "Technology",
        "sub_sector": "Semiconductors / Mobile",
        "revenue_segments": {
            "QCT (Chip Sales)": 0.80,
            "QTL (Licensing)": 0.20,
        },
        "market_cap_tier": "large",
    },
    "ARM": {
        "name": "ARM Holdings",
        "sector": "Technology",
        "sub_sector": "Semiconductor IP / Licensing",
        "revenue_segments": {
            "Royalties": 0.60,
            "Licensing": 0.40,
        },
        "market_cap_tier": "large",
    },
    "ASML": {
        "name": "ASML Holding",
        "sector": "Technology",
        "sub_sector": "Semiconductor Equipment",
        "revenue_segments": {
            "EUV Lithography Systems": 0.70,
            "DUV Systems": 0.15,
            "Installed Base Management": 0.15,
        },
        "market_cap_tier": "mega",
    },
    "CRM": {
        "name": "Salesforce Inc.",
        "sector": "Technology",
        "sub_sector": "Enterprise Software / CRM",
        "revenue_segments": {
            "Subscription & Support": 0.93,
            "Professional Services": 0.07,
        },
        "market_cap_tier": "large",
    },
    "ORCL": {
        "name": "Oracle Corporation",
        "sector": "Technology",
        "sub_sector": "Enterprise Software / Cloud / Database",
        "revenue_segments": {
            "Cloud Services": 0.45,
            "License Support": 0.30,
            "Cloud License & On-Premise": 0.15,
            "Hardware": 0.05,
            "Services": 0.05,
        },
        "market_cap_tier": "mega",
    },
    "CSCO": {
        "name": "Cisco Systems",
        "sector": "Technology",
        "sub_sector": "Networking / Infrastructure",
        "revenue_segments": {
            "Networking": 0.55,
            "Security": 0.10,
            "Collaboration": 0.10,
            "Observability": 0.05,
            "Services": 0.20,
        },
        "market_cap_tier": "large",
    },
    # ── Cloud Infrastructure ──────────────────────────────────
    "SNOW": {
        "name": "Snowflake Inc.",
        "sector": "Technology",
        "sub_sector": "Cloud Data Platform",
        "revenue_segments": {
            "Product Revenue": 0.94,
            "Professional Services": 0.06,
        },
        "market_cap_tier": "large",
    },
    # ── Electric Vehicles & Energy ────────────────────────────
    "TSLA": {
        "name": "Tesla Inc.",
        "sector": "Automotive / Energy",
        "sub_sector": "Electric Vehicles / Energy Storage",
        "revenue_segments": {
            "Automotive": 0.82,
            "Energy Generation & Storage": 0.10,
            "Services": 0.08,
        },
        "market_cap_tier": "mega",
    },
    "F": {
        "name": "Ford Motor Company",
        "sector": "Automotive",
        "sub_sector": "Traditional / Electric Vehicles",
        "revenue_segments": {
            "Ford Blue (ICE)": 0.60,
            "Ford Pro (Commercial)": 0.25,
            "Ford Model e (EV)": 0.15,
        },
        "market_cap_tier": "large",
    },
    "GM": {
        "name": "General Motors",
        "sector": "Automotive",
        "sub_sector": "Traditional / Electric Vehicles",
        "revenue_segments": {
            "GM North America": 0.75,
            "GM International": 0.15,
            "Cruise (AV)": 0.02,
            "GM Financial": 0.08,
        },
        "market_cap_tier": "large",
    },
    "RIVN": {
        "name": "Rivian Automotive",
        "sector": "Automotive",
        "sub_sector": "Electric Vehicles",
        "revenue_segments": {
            "Consumer Vehicles": 0.70,
            "Commercial Vehicles (Amazon vans)": 0.25,
            "Software & Services": 0.05,
        },
        "market_cap_tier": "mid",
    },
    "NIO": {
        "name": "NIO Inc.",
        "sector": "Automotive",
        "sub_sector": "Electric Vehicles (China)",
        "revenue_segments": {
            "Vehicle Sales": 0.88,
            "Services & Other": 0.12,
        },
        "market_cap_tier": "mid",
    },
    # ── Energy: Oil & Gas ─────────────────────────────────────
    "XOM": {
        "name": "Exxon Mobil",
        "sector": "Energy",
        "sub_sector": "Oil & Gas Major",
        "revenue_segments": {
            "Upstream (Exploration)": 0.55,
            "Downstream (Refining)": 0.35,
            "Chemical": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "CVX": {
        "name": "Chevron Corporation",
        "sector": "Energy",
        "sub_sector": "Oil & Gas Major",
        "revenue_segments": {
            "Upstream": 0.60,
            "Downstream": 0.40,
        },
        "market_cap_tier": "mega",
    },
    "OXY": {
        "name": "Occidental Petroleum",
        "sector": "Energy",
        "sub_sector": "Oil & Gas / Carbon Capture",
        "revenue_segments": {
            "Oil & Gas": 0.75,
            "OxyChem (Chemicals)": 0.20,
            "Midstream": 0.05,
        },
        "market_cap_tier": "large",
    },
    # ── Finance ───────────────────────────────────────────────
    "JPM": {
        "name": "JPMorgan Chase",
        "sector": "Finance",
        "sub_sector": "Banking / Investment Banking",
        "revenue_segments": {
            "Consumer & Community Banking": 0.40,
            "Corporate & Investment Bank": 0.35,
            "Asset & Wealth Management": 0.15,
            "Commercial Banking": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "GS": {
        "name": "Goldman Sachs",
        "sector": "Finance",
        "sub_sector": "Investment Banking",
        "revenue_segments": {
            "Global Banking & Markets": 0.65,
            "Asset & Wealth Management": 0.30,
            "Platform Solutions": 0.05,
        },
        "market_cap_tier": "large",
    },
    "MS": {
        "name": "Morgan Stanley",
        "sector": "Finance",
        "sub_sector": "Investment Banking / Wealth Management",
        "revenue_segments": {
            "Institutional Securities": 0.45,
            "Wealth Management": 0.45,
            "Investment Management": 0.10,
        },
        "market_cap_tier": "large",
    },
    "V": {
        "name": "Visa Inc.",
        "sector": "Finance",
        "sub_sector": "Payment Networks",
        "revenue_segments": {
            "Payment Volume Fees": 0.60,
            "Transaction Processing": 0.25,
            "International Fees": 0.15,
        },
        "market_cap_tier": "mega",
    },
    "MA": {
        "name": "Mastercard Inc.",
        "sector": "Finance",
        "sub_sector": "Payment Networks",
        "revenue_segments": {
            "Payment Network": 0.65,
            "Value-Added Services": 0.35,
        },
        "market_cap_tier": "mega",
    },
    # ── Healthcare & Pharma ───────────────────────────────────
    "JNJ": {
        "name": "Johnson & Johnson",
        "sector": "Healthcare",
        "sub_sector": "Pharma / MedTech",
        "revenue_segments": {
            "Innovative Medicine (Pharma)": 0.55,
            "MedTech": 0.45,
        },
        "market_cap_tier": "mega",
    },
    "PFE": {
        "name": "Pfizer Inc.",
        "sector": "Healthcare",
        "sub_sector": "Pharmaceuticals",
        "revenue_segments": {
            "Biopharma": 0.85,
            "COVID Products": 0.10,
            "Other": 0.05,
        },
        "market_cap_tier": "mega",
    },
    "UNH": {
        "name": "UnitedHealth Group",
        "sector": "Healthcare",
        "sub_sector": "Health Insurance / Services",
        "revenue_segments": {
            "UnitedHealthcare (Insurance)": 0.60,
            "Optum Health": 0.20,
            "Optum Rx (Pharmacy)": 0.15,
            "Optum Insight (Data)": 0.05,
        },
        "market_cap_tier": "mega",
    },
    "LLY": {
        "name": "Eli Lilly",
        "sector": "Healthcare",
        "sub_sector": "Pharmaceuticals",
        "revenue_segments": {
            "Mounjaro/Zepbound (GLP-1)": 0.40,
            "Oncology": 0.20,
            "Immunology": 0.15,
            "Neuroscience": 0.15,
            "Other": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "NVO": {
        "name": "Novo Nordisk",
        "sector": "Healthcare",
        "sub_sector": "Pharmaceuticals",
        "revenue_segments": {
            "GLP-1 (Ozempic/Wegovy)": 0.65,
            "Insulin": 0.25,
            "Other": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "ABBV": {
        "name": "AbbVie Inc.",
        "sector": "Healthcare",
        "sub_sector": "Pharmaceuticals",
        "revenue_segments": {
            "Immunology (Skyrizi/Rinvoq)": 0.40,
            "Oncology": 0.20,
            "Neuroscience (Botox)": 0.15,
            "Humira (declining)": 0.15,
            "Eye Care": 0.10,
        },
        "market_cap_tier": "mega",
    },
    # ── Retail & Consumer ─────────────────────────────────────
    "WMT": {
        "name": "Walmart Inc.",
        "sector": "Retail",
        "sub_sector": "Discount Retail / E-Commerce",
        "revenue_segments": {
            "Walmart US": 0.68,
            "Walmart International": 0.18,
            "Sam's Club": 0.12,
            "E-Commerce": 0.02,
        },
        "market_cap_tier": "mega",
    },
    "COST": {
        "name": "Costco Wholesale",
        "sector": "Retail",
        "sub_sector": "Warehouse Club",
        "revenue_segments": {
            "Net Sales": 0.98,
            "Membership Fees": 0.02,
        },
        "market_cap_tier": "mega",
    },
    "TGT": {
        "name": "Target Corporation",
        "sector": "Retail",
        "sub_sector": "General Merchandise",
        "revenue_segments": {
            "Stores": 0.82,
            "Digital": 0.18,
        },
        "market_cap_tier": "large",
    },
    # ── Cybersecurity ─────────────────────────────────────────
    "CRWD": {
        "name": "CrowdStrike Holdings",
        "sector": "Technology",
        "sub_sector": "Cybersecurity",
        "revenue_segments": {
            "Subscription": 0.95,
            "Professional Services": 0.05,
        },
        "market_cap_tier": "large",
    },
    "PANW": {
        "name": "Palo Alto Networks",
        "sector": "Technology",
        "sub_sector": "Cybersecurity",
        "revenue_segments": {
            "Subscription": 0.80,
            "Product": 0.10,
            "Support": 0.10,
        },
        "market_cap_tier": "large",
    },
    # ── Streaming & Entertainment ─────────────────────────────
    "NFLX": {
        "name": "Netflix Inc.",
        "sector": "Entertainment",
        "sub_sector": "Streaming",
        "revenue_segments": {
            "Subscription": 0.90,
            "Advertising": 0.10,
        },
        "market_cap_tier": "mega",
    },
    "DIS": {
        "name": "Walt Disney Company",
        "sector": "Entertainment",
        "sub_sector": "Media / Theme Parks / Streaming",
        "revenue_segments": {
            "Entertainment (Studios/Streaming)": 0.40,
            "Experiences (Parks/Resorts)": 0.35,
            "Sports (ESPN)": 0.15,
            "Other": 0.10,
        },
        "market_cap_tier": "mega",
    },
    # ── Battery & EV Supply Chain ─────────────────────────────
    "ALB": {
        "name": "Albemarle Corporation",
        "sector": "Materials",
        "sub_sector": "Lithium / Battery Materials",
        "revenue_segments": {
            "Energy Storage (Lithium)": 0.65,
            "Specialties": 0.20,
            "Ketjen (Catalysts)": 0.15,
        },
        "market_cap_tier": "mid",
    },
    "PANASONIC": {
        "name": "Panasonic Holdings (PCRFY)",
        "sector": "Technology",
        "sub_sector": "Electronics / Batteries",
        "revenue_segments": {
            "Energy (EV Batteries)": 0.25,
            "Automotive Systems": 0.20,
            "Connect (B2B Solutions)": 0.20,
            "Industry": 0.20,
            "Lifestyle (Consumer)": 0.15,
        },
        "market_cap_tier": "large",
    },
    # ── Social Media / Advertising ────────────────────────────
    "SNAP": {
        "name": "Snap Inc.",
        "sector": "Technology",
        "sub_sector": "Social Media / Advertising",
        "revenue_segments": {
            "Advertising": 0.99,
            "Other": 0.01,
        },
        "market_cap_tier": "mid",
    },
    "PINS": {
        "name": "Pinterest Inc.",
        "sector": "Technology",
        "sub_sector": "Social Media / Advertising",
        "revenue_segments": {
            "Advertising": 0.99,
            "Other": 0.01,
        },
        "market_cap_tier": "mid",
    },
}


# ═══════════════════════════════════════════════════════════════
# RELATIONSHIP EDGES
# Each edge is directional: source → target
# "source" is the company where the event originates
# "target" is the company that gets affected
# ═══════════════════════════════════════════════════════════════

RELATIONSHIPS = [
    # ══════════════════════════════════════════════════════════
    # APPLE ECOSYSTEM
    # ══════════════════════════════════════════════════════════
    # Suppliers TO Apple
    {
        "source": "AAPL",
        "target": "TSM",
        "relationship": "supplier",
        "strength": "critical",
        "context": "TSMC manufactures all Apple silicon (A-series, M-series chips) at leading-edge nodes",
        "revenue_exposure": 0.25,
    },
    {
        "source": "AAPL",
        "target": "QCOM",
        "relationship": "supplier",
        "strength": "moderate",
        "context": "Qualcomm supplies 5G modem chips for iPhones, though Apple developing in-house modems",
        "revenue_exposure": 0.15,
    },
    {
        "source": "AAPL",
        "target": "ARM",
        "relationship": "tech_dependency",
        "strength": "critical",
        "context": "All Apple silicon is based on ARM instruction set architecture, ARM receives royalties per chip",
        "revenue_exposure": 0.15,
    },
    # Apple competitors
    {
        "source": "AAPL",
        "target": "MSFT",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in laptops (Mac vs Surface), tablets, OS ecosystem, and increasingly AI",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AAPL",
        "target": "GOOGL",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in mobile OS (iOS vs Android), smart home, and digital services",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AAPL",
        "target": "INTC",
        "relationship": "competitor",
        "strength": "major",
        "context": "Apple silicon directly competes with Intel laptop/desktop chips; Apple's transition away from Intel",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AAPL",
        "target": "QCOM",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Apple developing in-house 5G modems to replace Qualcomm; direct competitive threat",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # NVIDIA ECOSYSTEM
    # ══════════════════════════════════════════════════════════
    {
        "source": "NVDA",
        "target": "AMD",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Primary competitor in data center GPUs (MI300 vs H100/B100) and gaming GPUs",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "INTC",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in data center accelerators (Gaudi vs CUDA GPUs)",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "TSM",
        "relationship": "supplier",
        "strength": "critical",
        "context": "TSMC manufactures all NVIDIA GPUs at leading-edge process nodes",
        "revenue_exposure": 0.15,
    },
    {
        "source": "NVDA",
        "target": "AVGO",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Broadcom competes via custom AI accelerators (TPU-like ASICs) for hyperscalers",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "MSFT",
        "relationship": "customer",
        "strength": "critical",
        "context": "Microsoft/Azure is one of NVIDIA's largest GPU customers for AI infrastructure",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "GOOGL",
        "relationship": "customer",
        "strength": "major",
        "context": "Google Cloud uses NVIDIA GPUs but also develops competing TPU chips",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "AMZN",
        "relationship": "customer",
        "strength": "major",
        "context": "AWS uses NVIDIA GPUs but also develops Trainium/Inferentia custom chips",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "META",
        "relationship": "customer",
        "strength": "major",
        "context": "Meta is one of the largest buyers of NVIDIA GPUs for AI training (Llama models)",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "ASML",
        "relationship": "supplier",
        "strength": "major",
        "context": "ASML EUV machines are essential for TSMC to manufacture NVIDIA's advanced chips",
        "revenue_exposure": 0.05,
    },
    {
        "source": "NVDA",
        "target": "ARM",
        "relationship": "tech_dependency",
        "strength": "moderate",
        "context": "NVIDIA Grace CPU uses ARM architecture; NVIDIA tried to acquire ARM in 2020-2022",
        "revenue_exposure": 0.05,
    },
    {
        "source": "NVDA",
        "target": "TSLA",
        "relationship": "customer",
        "strength": "moderate",
        "context": "Tesla uses NVIDIA GPUs for AI training (FSD development) but builds own inference chips",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # CLOUD WARS (MSFT/GOOGL/AMZN compete)
    # ══════════════════════════════════════════════════════════
    {
        "source": "MSFT",
        "target": "GOOGL",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in cloud (Azure vs GCP), AI (Copilot vs Gemini), search (Bing vs Google), ads",
        "revenue_exposure": 0.0,
    },
    {
        "source": "MSFT",
        "target": "AMZN",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in cloud (Azure vs AWS), enterprise AI services",
        "revenue_exposure": 0.0,
    },
    {
        "source": "MSFT",
        "target": "CRM",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in CRM (Dynamics 365 vs Salesforce), enterprise productivity",
        "revenue_exposure": 0.0,
    },
    {
        "source": "MSFT",
        "target": "ORCL",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in cloud database, enterprise software, and cloud infrastructure",
        "revenue_exposure": 0.0,
    },
    {
        "source": "MSFT",
        "target": "SNOW",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Azure Synapse competes with Snowflake for cloud data warehousing",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AMZN",
        "target": "GOOGL",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in cloud (AWS vs GCP) and digital advertising",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AMZN",
        "target": "WMT",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Primary competitors in retail, e-commerce, grocery delivery",
        "revenue_exposure": 0.0,
    },
    {
        "source": "AMZN",
        "target": "TGT",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in general merchandise retail and same-day delivery",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # SOCIAL MEDIA / ADVERTISING
    # ══════════════════════════════════════════════════════════
    {
        "source": "META",
        "target": "GOOGL",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete for digital advertising budgets; together control ~50% of digital ads",
        "revenue_exposure": 0.0,
    },
    {
        "source": "META",
        "target": "SNAP",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete for younger user attention; Instagram Stories copied Snapchat",
        "revenue_exposure": 0.0,
    },
    {
        "source": "META",
        "target": "PINS",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Compete for social media advertising spend, especially e-commerce",
        "revenue_exposure": 0.0,
    },
    {
        "source": "META",
        "target": "NFLX",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Compete for user attention/screen time; Reels vs streaming",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # SEMICONDUCTOR SUPPLY CHAIN
    # ══════════════════════════════════════════════════════════
    {
        "source": "TSM",
        "target": "ASML",
        "relationship": "supplier",
        "strength": "critical",
        "context": "ASML is sole supplier of EUV lithography machines essential for advanced chip manufacturing",
        "revenue_exposure": 0.30,
    },
    {
        "source": "TSM",
        "target": "AAPL",
        "relationship": "customer",
        "strength": "critical",
        "context": "Apple is TSMC's largest customer, accounting for ~25% of revenue",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSM",
        "target": "NVDA",
        "relationship": "customer",
        "strength": "critical",
        "context": "NVIDIA is TSMC's second-largest customer for advanced GPU manufacturing",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSM",
        "target": "AMD",
        "relationship": "customer",
        "strength": "major",
        "context": "AMD relies on TSMC for CPU and GPU manufacturing",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSM",
        "target": "QCOM",
        "relationship": "customer",
        "strength": "major",
        "context": "Qualcomm uses TSMC for Snapdragon chip manufacturing",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSM",
        "target": "INTC",
        "relationship": "competitor",
        "strength": "major",
        "context": "Intel Foundry Services competes directly with TSMC for chip manufacturing contracts",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSM",
        "target": "AVGO",
        "relationship": "customer",
        "strength": "moderate",
        "context": "Broadcom uses TSMC for various chip products",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # EV / AUTOMOTIVE ECOSYSTEM
    # ══════════════════════════════════════════════════════════
    {
        "source": "TSLA",
        "target": "F",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in US EV market; Ford Mustang Mach-E vs Model Y, F-150 Lightning vs Cybertruck",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSLA",
        "target": "GM",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in US EV market; Chevy Equinox EV, Cadillac Lyriq vs Tesla lineup",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSLA",
        "target": "RIVN",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Compete in electric trucks/SUVs and EV market share",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSLA",
        "target": "NIO",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Compete in premium EV market, especially in China",
        "revenue_exposure": 0.0,
    },
    {
        "source": "TSLA",
        "target": "PANASONIC",
        "relationship": "supplier",
        "strength": "major",
        "context": "Panasonic is major battery cell supplier for Tesla Gigafactories",
        "revenue_exposure": 0.20,
    },
    {
        "source": "TSLA",
        "target": "ALB",
        "relationship": "supplier",
        "strength": "moderate",
        "context": "Albemarle supplies lithium for Tesla's battery supply chain",
        "revenue_exposure": 0.05,
    },
    # ══════════════════════════════════════════════════════════
    # ENERGY SECTOR
    # ══════════════════════════════════════════════════════════
    {
        "source": "XOM",
        "target": "CVX",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Two largest US oil majors; compete in exploration, refining, and LNG",
        "revenue_exposure": 0.0,
    },
    {
        "source": "XOM",
        "target": "OXY",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in Permian Basin oil production",
        "revenue_exposure": 0.0,
    },
    {
        "source": "XOM",
        "target": "TSLA",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Structural competition: EV adoption reduces gasoline demand long-term",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # FINANCE SECTOR
    # ══════════════════════════════════════════════════════════
    {
        "source": "JPM",
        "target": "GS",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in investment banking, trading, asset management",
        "revenue_exposure": 0.0,
    },
    {
        "source": "JPM",
        "target": "MS",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in investment banking, wealth management, trading",
        "revenue_exposure": 0.0,
    },
    {
        "source": "V",
        "target": "MA",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Duopoly in global payment networks; compete on merchant acceptance and issuer partnerships",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # HEALTHCARE / PHARMA
    # ══════════════════════════════════════════════════════════
    {
        "source": "LLY",
        "target": "NVO",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Direct competitors in GLP-1 obesity/diabetes drugs (Mounjaro vs Ozempic, Zepbound vs Wegovy)",
        "revenue_exposure": 0.0,
    },
    {
        "source": "LLY",
        "target": "PFE",
        "relationship": "competitor",
        "strength": "moderate",
        "context": "Compete in pharmaceuticals broadly; Pfizer developing oral GLP-1",
        "revenue_exposure": 0.0,
    },
    {
        "source": "LLY",
        "target": "ABBV",
        "relationship": "sector_peer",
        "strength": "moderate",
        "context": "Both large-cap pharma companies; regulatory changes affect both",
        "revenue_exposure": 0.0,
    },
    {
        "source": "PFE",
        "target": "JNJ",
        "relationship": "sector_peer",
        "strength": "moderate",
        "context": "Both diversified pharma companies; compete in some therapeutic areas",
        "revenue_exposure": 0.0,
    },
    {
        "source": "UNH",
        "target": "JNJ",
        "relationship": "customer",
        "strength": "moderate",
        "context": "UnitedHealth covers drugs from JNJ; drug pricing affects insurer costs",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # RETAIL COMPETITION
    # ══════════════════════════════════════════════════════════
    {
        "source": "WMT",
        "target": "TGT",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in general merchandise, grocery, and same-day delivery",
        "revenue_exposure": 0.0,
    },
    {
        "source": "WMT",
        "target": "COST",
        "relationship": "competitor",
        "strength": "major",
        "context": "Compete in bulk grocery and general merchandise; Sam's Club vs Costco",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # STREAMING WARS
    # ══════════════════════════════════════════════════════════
    {
        "source": "NFLX",
        "target": "DIS",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Compete in streaming (Netflix vs Disney+), content spending, subscriber growth",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # CYBERSECURITY
    # ══════════════════════════════════════════════════════════
    {
        "source": "CRWD",
        "target": "PANW",
        "relationship": "competitor",
        "strength": "critical",
        "context": "Primary competitors in endpoint security and cloud security platforms",
        "revenue_exposure": 0.0,
    },
    # ══════════════════════════════════════════════════════════
    # CROSS-SECTOR: COMPLEMENTARY RELATIONSHIPS
    # ══════════════════════════════════════════════════════════
    {
        "source": "NVDA",
        "target": "SNOW",
        "relationship": "complementary",
        "strength": "moderate",
        "context": "More AI compute demand (NVIDIA GPUs) drives more data infrastructure spending (Snowflake)",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "CRM",
        "relationship": "complementary",
        "strength": "moderate",
        "context": "AI infrastructure enables AI-powered CRM features (Salesforce Einstein GPT)",
        "revenue_exposure": 0.0,
    },
    {
        "source": "NVDA",
        "target": "ORCL",
        "relationship": "complementary",
        "strength": "moderate",
        "context": "Oracle Cloud builds AI infrastructure on NVIDIA GPUs; NVIDIA demand helps Oracle cloud growth",
        "revenue_exposure": 0.0,
    },
]


# ═══════════════════════════════════════════════════════════════
# EVENT TYPE → ACTIVATED RELATIONSHIP TYPES
#
# Not every event activates every relationship edge.
# A product launch mainly affects competitors and suppliers.
# A supply disruption mainly affects customers.
# This mapping makes the graph traversal event-aware.
# ═══════════════════════════════════════════════════════════════

EVENT_EDGE_ACTIVATION = {
    "product_launch": [
        "competitor",
        "supplier",
        "complementary",
        "customer",
        "tech_dependency",
    ],
    "earnings_surprise": ["competitor", "sector_peer"],
    "regulatory_action": ["sector_peer", "competitor", "customer"],
    "supply_disruption": ["customer", "shared_resource", "competitor"],
    "management_change": ["competitor", "supplier", "customer"],
    "merger_acquisition": ["competitor", "supplier", "customer", "sector_peer"],
    "pricing_change": ["competitor", "customer"],
    "tech_breakthrough": ["competitor", "tech_dependency", "supplier", "complementary"],
    "partnership": ["competitor", "complementary", "supplier"],
    "geopolitical": ["supplier", "customer", "sector_peer"],
}


# ═══════════════════════════════════════════════════════════════
# KNOWLEDGE GRAPH CLASS
# ═══════════════════════════════════════════════════════════════


class FinancialKnowledgeGraph:
    """
    Queryable financial knowledge graph for Ring 1 ripple discovery.

    Provides:
    - Entity lookup by ticker
    - Relationship traversal filtered by event type
    - Bidirectional edge queries (A→B means B is also connected to A)
    """

    def __init__(self):
        self.companies = COMPANIES
        self.relationships = RELATIONSHIPS
        self.event_activation = EVENT_EDGE_ACTIVATION

        # Build adjacency index for fast lookup
        # Key: ticker → list of (target, edge_data) tuples
        self._adjacency = {}
        self._reverse_adjacency = {}  # For finding "who affects me"

        for edge in self.relationships:
            src = edge["source"]
            tgt = edge["target"]

            if src not in self._adjacency:
                self._adjacency[src] = []
            self._adjacency[src].append({"target": tgt, **edge})

            # Reverse: if Apple has a supplier edge to TSMC,
            # then TSMC events also affect Apple (as a customer)
            if tgt not in self._reverse_adjacency:
                self._reverse_adjacency[tgt] = []
            self._reverse_adjacency[tgt].append({"target": src, **edge})

    def get_company(self, ticker: str) -> Optional[dict]:
        """Look up company metadata by ticker."""
        return self.companies.get(ticker.upper())

    def find_ticker(self, company_name: str) -> Optional[str]:
        """Fuzzy match company name to ticker."""
        name_lower = company_name.lower()
        for ticker, data in self.companies.items():
            if name_lower in data["name"].lower() or name_lower == ticker.lower():
                return ticker
        return None

    def get_ring1_entities(self, source_ticker: str, event_type: str) -> list:
        """
        Core query: Given a source entity and event type,
        find all Ring 1 connected entities with relevant relationships.

        Returns list of dicts:
        [
            {
                "ticker": "TSM",
                "name": "Taiwan Semiconductor (TSMC)",
                "relationship": "supplier",
                "strength": "critical",
                "context": "TSMC manufactures...",
                "revenue_exposure": 0.25,
                "direction_from": "outgoing"  # source→target
            },
            ...
        ]
        """
        source_ticker = source_ticker.upper()
        activated_types = self.event_activation.get(event_type, [])

        if not activated_types:
            # Unknown event type — activate all relationship types
            activated_types = list(
                set(edge["relationship"] for edge in self.relationships)
            )

        results = []
        seen_tickers = set()

        # Forward edges: source → targets
        for edge in self._adjacency.get(source_ticker, []):
            if edge["relationship"] in activated_types:
                tgt = edge["target"]
                if tgt not in seen_tickers:
                    seen_tickers.add(tgt)
                    company = self.companies.get(tgt, {})
                    results.append(
                        {
                            "ticker": tgt,
                            "name": company.get("name", tgt),
                            "sector": company.get("sector", "Unknown"),
                            "relationship": edge["relationship"],
                            "strength": edge["strength"],
                            "context": edge["context"],
                            "revenue_exposure": edge.get("revenue_exposure", 0),
                            "direction_from": "outgoing",
                        }
                    )

        # Reverse edges: targets → source (someone who listed source as a related entity)
        for edge in self._reverse_adjacency.get(source_ticker, []):
            if edge["relationship"] in activated_types:
                tgt = edge["target"]
                if tgt not in seen_tickers:
                    seen_tickers.add(tgt)
                    company = self.companies.get(tgt, {})
                    # Flip the relationship context for reverse edges
                    reverse_rel = self._reverse_relationship(edge["relationship"])
                    results.append(
                        {
                            "ticker": tgt,
                            "name": company.get("name", tgt),
                            "sector": company.get("sector", "Unknown"),
                            "relationship": reverse_rel,
                            "strength": edge["strength"],
                            "context": edge["context"],
                            "revenue_exposure": edge.get("revenue_exposure", 0),
                            "direction_from": "incoming",
                        }
                    )

        # Remove self-references (source entity shouldn't appear in its own Ring 1)
        results = [r for r in results if r["ticker"] != source_ticker]

        # Sort by strength (critical > major > moderate > minor)
        strength_order = {"critical": 0, "major": 1, "moderate": 2, "minor": 3}
        results.sort(key=lambda x: strength_order.get(x["strength"], 4))

        return results

    def _reverse_relationship(self, rel_type: str) -> str:
        """When traversing edges in reverse, flip the relationship label."""
        reverse_map = {
            "supplier": "customer",
            "customer": "supplier",
            "competitor": "competitor",  # symmetric
            "tech_dependency": "tech_dependency",
            "complementary": "complementary",
            "sector_peer": "sector_peer",
            "shared_resource": "shared_resource",
        }
        return reverse_map.get(rel_type, rel_type)

    def get_stats(self) -> dict:
        """Return graph statistics."""
        sectors = set(c.get("sector") for c in self.companies.values())
        rel_types = set(e["relationship"] for e in self.relationships)
        return {
            "total_companies": len(self.companies),
            "total_relationships": len(self.relationships),
            "sectors": sorted(sectors),
            "relationship_types": sorted(rel_types),
            "avg_connections_per_company": round(
                len(self.relationships) * 2 / len(self.companies), 1
            ),
        }
