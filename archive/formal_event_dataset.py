"""
Formal Financial Event Classification - 500 Statements
═══════════════════════════════════════════════════════════════

500 formal financial news statements, 50 per event type category,
written in the style of Bloomberg, Reuters, SEC filings, and
earnings press releases.

PURPOSE:
Rigorous head-to-head comparison of FinBERT vs Llama 3.2 3B
on formal financial text classification. Tests the hypothesis
that BERT outperforms on formal text where its pre-training
distribution matches the input.

CATEGORIES (10, 50 each):
  1. product_launch
  2. earnings_surprise
  3. regulatory_action
  4. supply_disruption
  5. management_change
  6. merger_acquisition
  7. pricing_change
  8. tech_breakthrough
  9. partnership
  10. geopolitical
"""

FORMAL_EVENT_TESTS = [
    # ══════════════════════════════════════════════════════════
    # PRODUCT LAUNCH (50)
    # ══════════════════════════════════════════════════════════
    (
        "Apple Inc. unveils the iPhone 16 Pro with A18 chip and advanced AI capabilities at annual keynote event",
        "product_launch",
    ),
    (
        "Samsung Electronics launches Galaxy S25 Ultra featuring Qualcomm Snapdragon 8 Gen 4 processor",
        "product_launch",
    ),
    (
        "NVIDIA introduces the GeForce RTX 5090 graphics card with next-generation ray tracing performance",
        "product_launch",
    ),
    (
        "Tesla officially debuts the Model Q compact electric vehicle with a starting price of $25,000",
        "product_launch",
    ),
    (
        "Microsoft releases Windows 12 with deep Copilot AI integration across all system applications",
        "product_launch",
    ),
    (
        "Amazon unveils Alexa Ultra, a new AI-powered home assistant with generative AI capabilities",
        "product_launch",
    ),
    (
        "Google launches Pixel 10 smartphone with custom Tensor G5 chip and on-device AI features",
        "product_launch",
    ),
    (
        "AMD announces Ryzen 9000 series desktop processors built on 3nm architecture",
        "product_launch",
    ),
    (
        "Sony Interactive Entertainment reveals PlayStation 6 console with cloud-native gaming architecture",
        "product_launch",
    ),
    (
        "Boeing delivers first 777X wide-body aircraft to launch customer Emirates Airlines",
        "product_launch",
    ),
    (
        "Pfizer launches new RSV vaccine for adults over 60 following FDA approval last quarter",
        "product_launch",
    ),
    (
        "Meta Platforms introduces Quest 4 mixed reality headset with improved pass-through display",
        "product_launch",
    ),
    (
        "Intel unveils Arrow Lake server processors targeting data center AI workloads",
        "product_launch",
    ),
    (
        "Rivian begins deliveries of R2 midsize electric SUV from Normal, Illinois factory",
        "product_launch",
    ),
    (
        "Broadcom releases Tomahawk 6 ethernet switch chip for AI data center networking",
        "product_launch",
    ),
    (
        "Adobe launches Firefly 3.0 generative AI suite integrated across Creative Cloud applications",
        "product_launch",
    ),
    (
        "Johnson & Johnson introduces new surgical robot platform for minimally invasive procedures",
        "product_launch",
    ),
    (
        "Qualcomm announces Snapdragon X Elite processor for Windows laptop computers",
        "product_launch",
    ),
    (
        "Netflix launches live sports streaming tier with exclusive NFL Sunday Ticket rights",
        "product_launch",
    ),
    (
        "Moderna unveils next-generation mRNA cancer vaccine entering Phase 3 clinical trials",
        "product_launch",
    ),
    (
        "SpaceX introduces Starlink V3 satellite internet service with 500 Mbps consumer speeds",
        "product_launch",
    ),
    (
        "Cisco Systems launches new AI-optimized networking switches for enterprise data centers",
        "product_launch",
    ),
    (
        "Toyota Motor Corporation debuts the next-generation Camry with hybrid-only powertrain",
        "product_launch",
    ),
    (
        "Salesforce releases Einstein GPT 2.0 with autonomous AI agents for enterprise CRM workflows",
        "product_launch",
    ),
    (
        "ARM Holdings introduces Cortex-X6 CPU core design for next-generation mobile chipsets",
        "product_launch",
    ),
    (
        "Eli Lilly begins commercial launch of new oral GLP-1 weight loss medication orforglipron",
        "product_launch",
    ),
    (
        "Walt Disney Company opens new Avengers-themed attraction at Disneyland Resort",
        "product_launch",
    ),
    (
        "Oracle launches Autonomous Database 2.0 with AI-driven query optimization",
        "product_launch",
    ),
    (
        "Volkswagen Group introduces ID.2 affordable electric vehicle for European markets",
        "product_launch",
    ),
    (
        "CrowdStrike releases Falcon Next-Gen SIEM platform for unified security operations",
        "product_launch",
    ),
    (
        "General Motors begins production of Chevrolet Equinox EV at Spring Hill manufacturing plant",
        "product_launch",
    ),
    (
        "Palantir Technologies launches AIP 2.0 enterprise AI platform with enhanced ontology engine",
        "product_launch",
    ),
    (
        "ASML ships first High-NA EUV lithography system to Intel for sub-2nm chip production",
        "product_launch",
    ),
    (
        "Uber Technologies launches autonomous ride-hailing service in Phoenix metropolitan area",
        "product_launch",
    ),
    (
        "AbbVie introduces new immunology drug Skyrizi for ulcerative colitis treatment",
        "product_launch",
    ),
    (
        "Snowflake releases Cortex AI, enabling LLM inference directly within the data cloud platform",
        "product_launch",
    ),
    (
        "Ford Motor Company begins deliveries of all-electric Explorer SUV in North American markets",
        "product_launch",
    ),
    (
        "Palo Alto Networks launches Cortex XSIAM 3.0 AI-driven security operations platform",
        "product_launch",
    ),
    (
        "Alphabet subsidiary Waymo begins commercial robotaxi service in Los Angeles",
        "product_launch",
    ),
    (
        "TSMC begins volume production at its Arizona Fab 21 facility using 4nm process technology",
        "product_launch",
    ),
    (
        "Novo Nordisk launches next-generation obesity drug CagriSema with dual-receptor mechanism",
        "product_launch",
    ),
    (
        "Dell Technologies introduces PowerEdge XR series servers optimized for edge AI inference",
        "product_launch",
    ),
    (
        "Lockheed Martin delivers first F-35 Block 4 fighter jet with upgraded sensor capabilities",
        "product_launch",
    ),
    (
        "Shopify releases Commerce Components, enabling enterprise headless commerce architecture",
        "product_launch",
    ),
    (
        "NIO Inc. launches ET9 flagship electric sedan with full solid-state battery technology",
        "product_launch",
    ),
    (
        "Costco Wholesale introduces Kirkland Signature premium organic product line expansion",
        "product_launch",
    ),
    (
        "Mastercard launches AI-powered fraud detection system for real-time transaction screening",
        "product_launch",
    ),
    (
        "BYD Company unveils Blade Battery 2.0 with 800-mile range for premium electric vehicles",
        "product_launch",
    ),
    (
        "ServiceNow releases Vancouver platform update with generative AI workflow automation",
        "product_launch",
    ),
    (
        "Caterpillar introduces autonomous mining truck fleet system for open-pit operations",
        "product_launch",
    ),
    # ══════════════════════════════════════════════════════════
    # EARNINGS SURPRISE (50)
    # ══════════════════════════════════════════════════════════
    (
        "NVIDIA Corporation reports fiscal Q4 revenue of $22.1 billion, exceeding analyst consensus of $18.4 billion by 20%",
        "earnings_surprise",
    ),
    (
        "Apple Inc. posts quarterly revenue of $119.6 billion, surpassing Wall Street estimates of $117.9 billion",
        "earnings_surprise",
    ),
    (
        "Microsoft reports Azure cloud revenue growth of 38%, beating analyst expectations of 31% growth",
        "earnings_surprise",
    ),
    (
        "JPMorgan Chase delivers record Q4 net income of $12.1 billion, 15% above consensus estimates",
        "earnings_surprise",
    ),
    (
        "Tesla reports Q3 automotive margins of 18.7%, significantly below analyst expectations of 21.2%",
        "earnings_surprise",
    ),
    (
        "Amazon Web Services revenue grows 19% year-over-year to $24.2 billion, topping estimates of $23.1 billion",
        "earnings_surprise",
    ),
    (
        "Meta Platforms reports Q4 advertising revenue of $38.7 billion, 8% above Street consensus",
        "earnings_surprise",
    ),
    (
        "Alphabet reports Google Cloud revenue of $9.2 billion, beating estimates of $8.6 billion by 7%",
        "earnings_surprise",
    ),
    (
        "Netflix adds 13.1 million subscribers in Q4, far exceeding analyst estimates of 8.9 million",
        "earnings_surprise",
    ),
    (
        "Intel Corporation reports Q4 data center revenue decline of 32%, worse than expected 25% decline",
        "earnings_surprise",
    ),
    (
        "Goldman Sachs posts investment banking revenue of $2.1 billion, 50% above prior year quarter",
        "earnings_surprise",
    ),
    (
        "AMD reports data center GPU revenue of $3.5 billion, beating consensus estimates of $2.8 billion",
        "earnings_surprise",
    ),
    (
        "Walmart raises full-year guidance after reporting comparable store sales growth of 6.3%, above estimates of 4.8%",
        "earnings_surprise",
    ),
    (
        "Pfizer reports Q3 revenue of $13.2 billion, missing analyst estimates of $14.1 billion by 6.4%",
        "earnings_surprise",
    ),
    (
        "Visa Inc. reports cross-border transaction volume growth of 18%, exceeding estimates of 14%",
        "earnings_surprise",
    ),
    (
        "Eli Lilly reports Mounjaro revenue of $3.1 billion, crushing consensus estimates of $2.4 billion",
        "earnings_surprise",
    ),
    (
        "Boeing reports wider-than-expected Q4 loss of $1.2 billion amid continued 737 MAX production issues",
        "earnings_surprise",
    ),
    (
        "Costco reports comparable sales growth of 8.1%, significantly above analyst expectations of 5.4%",
        "earnings_surprise",
    ),
    (
        "Broadcom reports AI-related revenue of $3.7 billion, more than doubling year-over-year expectations",
        "earnings_surprise",
    ),
    (
        "Morgan Stanley wealth management revenue reaches record $6.6 billion, beating estimates by 9%",
        "earnings_surprise",
    ),
    (
        "Salesforce reports operating margin expansion to 33.4%, exceeding consensus of 31.2%",
        "earnings_surprise",
    ),
    (
        "UnitedHealth Group lowers full-year earnings guidance citing higher-than-expected medical costs",
        "earnings_surprise",
    ),
    (
        "Chevron reports upstream earnings of $6.1 billion, below analyst estimates of $6.8 billion",
        "earnings_surprise",
    ),
    (
        "Oracle cloud infrastructure revenue grows 52% year-over-year, significantly beating estimates of 40%",
        "earnings_surprise",
    ),
    (
        "Novo Nordisk reports Wegovy sales of $4.2 billion, 12% below analyst consensus of $4.8 billion",
        "earnings_surprise",
    ),
    (
        "Snap Inc. reports Q4 revenue of $1.56 billion, beating estimates but daily active users miss expectations",
        "earnings_surprise",
    ),
    (
        "Target Corporation reports comparable sales decline of 3.1%, worse than expected decline of 1.5%",
        "earnings_surprise",
    ),
    (
        "Qualcomm reports automotive chip revenue growth of 87%, far exceeding analyst models",
        "earnings_surprise",
    ),
    (
        "ExxonMobil reports Q4 earnings per share of $2.48, beating consensus of $2.21 by 12%",
        "earnings_surprise",
    ),
    (
        "CrowdStrike reports annual recurring revenue of $3.44 billion, topping estimates of $3.36 billion",
        "earnings_surprise",
    ),
    (
        "Palantir Technologies reports Q4 commercial revenue growth of 70%, crushing estimates of 45%",
        "earnings_surprise",
    ),
    (
        "Ford Motor Company reports Q4 adjusted EBIT of $1.8 billion, missing consensus of $2.3 billion",
        "earnings_surprise",
    ),
    (
        "Snowflake reports product revenue growth deceleration to 28%, below consensus of 33%",
        "earnings_surprise",
    ),
    (
        "AbbVie reports Skyrizi and Rinvoq combined sales of $4.1 billion, beating estimates of $3.7 billion",
        "earnings_surprise",
    ),
    (
        "Pinterest reports global ARPU of $2.30, exceeding analyst estimates of $2.08 by 10.6%",
        "earnings_surprise",
    ),
    (
        "Lockheed Martin reports backlog growth to $165 billion, above consensus estimates of $158 billion",
        "earnings_surprise",
    ),
    (
        "Uber Technologies reports Q4 gross bookings of $37.6 billion, beating estimates of $36.2 billion",
        "earnings_surprise",
    ),
    (
        "Rivian reports Q4 vehicle deliveries of 14,183, slightly below consensus of 14,500 units",
        "earnings_surprise",
    ),
    (
        "Cisco Systems reports product orders growth of 30%, significantly above analyst estimates of 15%",
        "earnings_surprise",
    ),
    (
        "Johnson & Johnson MedTech segment reports revenue of $8.3 billion, beating estimates by 4%",
        "earnings_surprise",
    ),
    (
        "Dell Technologies reports server and networking revenue of $7.6 billion, beating estimates by 22%",
        "earnings_surprise",
    ),
    (
        "General Motors reports Q4 adjusted earnings per share of $1.92, beating consensus of $1.64",
        "earnings_surprise",
    ),
    (
        "Shopify reports merchant solutions revenue growth of 29%, above consensus estimates of 24%",
        "earnings_surprise",
    ),
    (
        "Occidental Petroleum reports Q4 free cash flow of $2.1 billion, exceeding estimates of $1.7 billion",
        "earnings_surprise",
    ),
    (
        "ServiceNow reports subscription revenue of $2.7 billion, beating consensus by 3.5%",
        "earnings_surprise",
    ),
    (
        "Caterpillar reports Q4 profit per share of $5.28, beating analyst estimates of $4.81",
        "earnings_surprise",
    ),
    (
        "NIO reports Q4 vehicle deliveries of 50,045, missing consensus estimate of 53,000 units",
        "earnings_surprise",
    ),
    (
        "Albemarle Corporation reports lithium revenue decline of 55%, worse than expected 45% decline",
        "earnings_surprise",
    ),
    (
        "Palo Alto Networks reports next-gen security ARR of $3.8 billion, beating estimates of $3.6 billion",
        "earnings_surprise",
    ),
    (
        "Mastercard reports cross-border volume growth of 17%, above analyst expectations of 14%",
        "earnings_surprise",
    ),
    # ══════════════════════════════════════════════════════════
    # REGULATORY ACTION (50)
    # ══════════════════════════════════════════════════════════
    (
        "European Commission imposes €13.4 billion antitrust fine on Alphabet for Google Shopping monopoly abuse",
        "regulatory_action",
    ),
    (
        "U.S. Department of Justice files landmark antitrust lawsuit seeking to break up Google's search monopoly",
        "regulatory_action",
    ),
    (
        "Federal Trade Commission blocks Kroger-Albertsons $24.6 billion merger on antitrust grounds",
        "regulatory_action",
    ),
    (
        "SEC charges Terraform Labs and founder Do Kwon with securities fraud related to UST stablecoin collapse",
        "regulatory_action",
    ),
    (
        "European Union enacts Digital Markets Act requiring Apple to allow third-party app stores on iPhone",
        "regulatory_action",
    ),
    (
        "FDA issues complete response letter rejecting Biogen's ALS drug application citing insufficient data",
        "regulatory_action",
    ),
    (
        "China's State Administration for Market Regulation fines Alibaba $2.8 billion for anti-competitive practices",
        "regulatory_action",
    ),
    (
        "U.S. Federal Reserve imposes $186 million fine on Goldman Sachs for unsafe consumer lending practices",
        "regulatory_action",
    ),
    (
        "European Commission opens formal investigation into Microsoft's bundling of Teams with Office 365",
        "regulatory_action",
    ),
    (
        "CFPB issues new rule capping credit card late fees at $8, down from average of $32",
        "regulatory_action",
    ),
    (
        "Japan's Fair Trade Commission orders Google to cease preferential treatment of own services in search results",
        "regulatory_action",
    ),
    (
        "SEC finalizes new climate disclosure rules requiring public companies to report Scope 1 and 2 emissions",
        "regulatory_action",
    ),
    (
        "UK Competition and Markets Authority blocks Microsoft's $69 billion acquisition of Activision Blizzard",
        "regulatory_action",
    ),
    (
        "U.S. Treasury Department designates Tornado Cash as sanctioned entity under money laundering concerns",
        "regulatory_action",
    ),
    (
        "Indian government imposes 28% goods and services tax on online gaming platforms effective immediately",
        "regulatory_action",
    ),
    (
        "FAA grounds Boeing 737 MAX 9 fleet pending inspection of door plug bolts after Alaska Airlines incident",
        "regulatory_action",
    ),
    (
        "European Data Protection Board fines Meta €1.2 billion for illegal transfer of EU user data to United States",
        "regulatory_action",
    ),
    (
        "FTC sues Amazon alleging illegal monopoly maintenance in online marketplace and logistics",
        "regulatory_action",
    ),
    (
        "South Korea's financial regulator extends short-selling ban on KOSPI stocks through June 2025",
        "regulatory_action",
    ),
    (
        "U.S. Commerce Department adds SMIC and other Chinese chip firms to Entity List export restrictions",
        "regulatory_action",
    ),
    (
        "Australian Competition and Consumer Commission sues Google over misleading data collection disclosures",
        "regulatory_action",
    ),
    (
        "FDA grants breakthrough therapy designation to Moderna's personalized cancer vaccine mRNA-4157",
        "regulatory_action",
    ),
    (
        "European Commission approves EU AI Act imposing strict regulations on high-risk artificial intelligence systems",
        "regulatory_action",
    ),
    (
        "SEC charges Coinbase for operating as unregistered securities exchange, broker, and clearing agency",
        "regulatory_action",
    ),
    (
        "California Air Resources Board approves ban on new gasoline vehicle sales effective 2035",
        "regulatory_action",
    ),
    (
        "Bank of England imposes £87 million fine on Citigroup for failures in trading surveillance controls",
        "regulatory_action",
    ),
    (
        "U.S. EPA finalizes stricter emissions standards requiring 56% EV share of new car sales by 2032",
        "regulatory_action",
    ),
    (
        "Federal Reserve announces new capital requirements increasing big bank capital buffers by 16%",
        "regulatory_action",
    ),
    (
        "Brazil's antitrust authority CADE fines Apple $19 million for not including chargers with iPhone",
        "regulatory_action",
    ),
    (
        "Singapore Monetary Authority revokes Three Arrows Capital license for providing false information",
        "regulatory_action",
    ),
    (
        "EU Court of Justice upholds €4.34 billion fine against Google for Android antitrust violations",
        "regulatory_action",
    ),
    (
        "U.S. Congress passes bipartisan bill requiring ByteDance to divest TikTok within 270 days",
        "regulatory_action",
    ),
    (
        "Federal Aviation Administration orders United Airlines to submit safety improvement plan after incidents",
        "regulatory_action",
    ),
    (
        "SEC adopts final rules requiring cryptocurrency platforms to register as national securities exchanges",
        "regulatory_action",
    ),
    (
        "China's cyberspace administration launches security review of Didi Chuxing following IPO data concerns",
        "regulatory_action",
    ),
    (
        "European Commission mandates USB-C as universal charging standard for all electronic devices by 2024",
        "regulatory_action",
    ),
    (
        "FINRA fines Robinhood $70 million for systemic supervisory failures and harm to customers",
        "regulatory_action",
    ),
    (
        "U.S. Department of Labor finalizes new overtime rule raising salary threshold to $55,000",
        "regulatory_action",
    ),
    (
        "Australian government introduces mandatory code of conduct requiring Google and Meta to pay for news content",
        "regulatory_action",
    ),
    (
        "FDA rejects Illumina's acquisition of cancer test maker Grail on antitrust grounds",
        "regulatory_action",
    ),
    (
        "Swiss financial regulator FINMA opens enforcement proceedings against Credit Suisse management",
        "regulatory_action",
    ),
    (
        "South African Competition Commission blocks Walmart's planned expansion of Massmart operations",
        "regulatory_action",
    ),
    (
        "UK Ofcom fines BT Group £17.5 million for overcharging business broadband customers",
        "regulatory_action",
    ),
    (
        "European Medicines Agency recommends restricting use of Johnson & Johnson COVID vaccine due to blood clot risk",
        "regulatory_action",
    ),
    (
        "U.S. Patent and Trademark Office cancels key Qualcomm patent used in licensing disputes with Apple",
        "regulatory_action",
    ),
    (
        "German Federal Cartel Office designates Amazon as company of paramount significance for competition",
        "regulatory_action",
    ),
    (
        "Taiwan's Fair Trade Commission fines Qualcomm $773 million for anticompetitive licensing practices",
        "regulatory_action",
    ),
    (
        "SEC issues Wells notice to Uniswap Labs signaling potential enforcement action against DEX platform",
        "regulatory_action",
    ),
    (
        "Canadian Radio-television Commission orders Netflix to contribute 5% of Canadian revenue to local content fund",
        "regulatory_action",
    ),
    (
        "International Court of Justice rules that fossil fuel companies bear financial responsibility for climate damages",
        "regulatory_action",
    ),
    # ══════════════════════════════════════════════════════════
    # SUPPLY DISRUPTION (50)
    # ══════════════════════════════════════════════════════════
    (
        "TSMC halts production at Tainan facility following magnitude 7.2 earthquake in southern Taiwan",
        "supply_disruption",
    ),
    (
        "Samsung Electronics reports NAND flash memory production disruption due to contamination at Pyeongtaek fab",
        "supply_disruption",
    ),
    (
        "Suez Canal blockage by container ship grounds global shipping routes affecting $9.6 billion daily trade",
        "supply_disruption",
    ),
    (
        "Major fire at Renesas Electronics Naka factory disrupts global automotive chip supply for estimated 3 months",
        "supply_disruption",
    ),
    (
        "Port of Shanghai imposes lockdown restrictions causing severe container shipping delays across Asia-Pacific",
        "supply_disruption",
    ),
    (
        "Extreme winter storm forces shutdown of Texas petrochemical plants affecting 80% of US polymer production",
        "supply_disruption",
    ),
    (
        "Rio Tinto suspends iron ore operations in Western Australia Pilbara region due to Category 5 cyclone",
        "supply_disruption",
    ),
    (
        "Boeing suspends 737 MAX deliveries after FAA identifies new quality control defect in fuselage panels",
        "supply_disruption",
    ),
    (
        "Global helium shortage forces semiconductor manufacturers to ration critical etching gas supplies",
        "supply_disruption",
    ),
    (
        "Drought conditions reduce Panama Canal capacity to 24 daily transits from normal 36, delaying LNG shipments",
        "supply_disruption",
    ),
    (
        "CrowdStrike software update causes worldwide IT outage affecting 8.5 million Microsoft Windows devices",
        "supply_disruption",
    ),
    (
        "Ukraine conflict disrupts neon gas supply chain critical for semiconductor lithography processes",
        "supply_disruption",
    ),
    (
        "Foxconn Zhengzhou facility faces worker unrest reducing iPhone 14 Pro production by estimated 30%",
        "supply_disruption",
    ),
    (
        "Japan's Asahi Kasei factory explosion disrupts global supply of sound-dampening chips for smartphones",
        "supply_disruption",
    ),
    (
        "European natural gas supply crisis forces BASF to curtail chemical production at Ludwigshafen complex",
        "supply_disruption",
    ),
    (
        "Tropical cyclone forces closure of Australian lithium mines supplying 40% of global battery-grade output",
        "supply_disruption",
    ),
    (
        "Rail workers strike in Germany halts Deutsche Bahn freight services disrupting automotive parts supply",
        "supply_disruption",
    ),
    (
        "Contamination incident at AKM Semiconductor factory disrupts audio codec supply for consumer electronics",
        "supply_disruption",
    ),
    (
        "Power grid failure in central China forces temporary shutdown of multiple semiconductor fabrication plants",
        "supply_disruption",
    ),
    (
        "Cybersecurity attack on Colonial Pipeline shuts down 5,500 miles of fuel pipeline across US East Coast",
        "supply_disruption",
    ),
    (
        "Port of Los Angeles reports record container backlog with 100 ships waiting to unload amid labor disputes",
        "supply_disruption",
    ),
    (
        "Flooding in Thailand devastates Western Digital and Toshiba hard drive factories disrupting global HDD supply",
        "supply_disruption",
    ),
    (
        "Stellantis idles North American assembly plants due to shortage of semiconductor components from suppliers",
        "supply_disruption",
    ),
    (
        "Volcanic eruption in Iceland disrupts transatlantic air cargo routes affecting express shipping timelines",
        "supply_disruption",
    ),
    (
        "Strike at BHP Escondida copper mine in Chile threatens 5% of global copper supply",
        "supply_disruption",
    ),
    (
        "Ransomware attack on JBS meat processing plants forces shutdown of US and Australian beef operations",
        "supply_disruption",
    ),
    (
        "Severe flooding in Pakistan destroys cotton crop affecting 8% of global supply for textile manufacturers",
        "supply_disruption",
    ),
    (
        "Suspension of Russian titanium exports threatens Boeing and Airbus aircraft production schedules",
        "supply_disruption",
    ),
    (
        "Container shipping rates surge 300% as Red Sea attacks force vessels to reroute around Cape of Good Hope",
        "supply_disruption",
    ),
    (
        "Prolonged drought in Taiwan threatens semiconductor water supply at TSMC Hsinchu Science Park facilities",
        "supply_disruption",
    ),
    (
        "General Motors recalls 450,000 Bolt EVs due to battery fire risk forcing LG Chem to halt cell production",
        "supply_disruption",
    ),
    (
        "UK driver shortage causes fuel supply crisis with major petrol station chains rationing purchases",
        "supply_disruption",
    ),
    (
        "Intel delays volume production of 18A process node citing yield issues at Oregon fabrication facility",
        "supply_disruption",
    ),
    (
        "Magnitude 6.8 earthquake damages Murata Manufacturing capacitor factory disrupting smartphone component supply",
        "supply_disruption",
    ),
    (
        "Brazilian port worker strike at Santos disrupts soybean and iron ore exports for three weeks",
        "supply_disruption",
    ),
    (
        "Explosion at INEOS chemical plant in Belgium reduces European polypropylene supply by 15%",
        "supply_disruption",
    ),
    (
        "Pacific typhoon season forces multi-week closure of key shipping lanes between Asia and North America",
        "supply_disruption",
    ),
    (
        "Infineon Technologies reports extended lead times of 52 weeks for automotive power semiconductors",
        "supply_disruption",
    ),
    (
        "Indian pharmaceutical export restrictions on key API ingredients disrupt global generic drug supply chain",
        "supply_disruption",
    ),
    (
        "Tesla Gigafactory Berlin production halted after suspected arson at nearby power substation",
        "supply_disruption",
    ),
    (
        "Global shortage of high-purity quartz forces solar panel manufacturers to reduce production targets",
        "supply_disruption",
    ),
    (
        "Fire at major Sumitomo Electric cable factory disrupts wiring harness supply for Toyota and Honda",
        "supply_disruption",
    ),
    (
        "South African power utility Eskom implements Stage 6 load shedding affecting mining and manufacturing output",
        "supply_disruption",
    ),
    (
        "Contaminated baby formula from Abbott Laboratories triggers nationwide recall and supply shortage in US",
        "supply_disruption",
    ),
    (
        "Air traffic control system failure grounds all departures from UK airports for six hours disrupting cargo logistics",
        "supply_disruption",
    ),
    (
        "Prolonged strike at Chevron's Gorgon LNG facility in Australia threatens 7% of global LNG supply",
        "supply_disruption",
    ),
    (
        "Hyundai Motor suspends Ulsan factory operations due to parts supply shortage from tier-2 suppliers",
        "supply_disruption",
    ),
    (
        "Critical undersea cable break between Singapore and Japan disrupts data traffic affecting cloud providers",
        "supply_disruption",
    ),
    (
        "Micron Technology reports DRAM production yield issues at new Hiroshima fab delaying HBM chip shipments",
        "supply_disruption",
    ),
    (
        "Global CO2 shortage from fertilizer plant shutdowns disrupts food and beverage packaging operations",
        "supply_disruption",
    ),
    # ══════════════════════════════════════════════════════════
    # MANAGEMENT CHANGE (50)
    # ══════════════════════════════════════════════════════════
    (
        "Apple Inc. names Jeff Williams as CEO succeeding Tim Cook who transitions to executive chairman role",
        "management_change",
    ),
    (
        "Intel Corporation fires CEO Pat Gelsinger after board loses confidence in turnaround strategy",
        "management_change",
    ),
    (
        "Boeing appoints new CEO from outside the company as Dave Calhoun steps down amid safety crisis",
        "management_change",
    ),
    (
        "Nike CEO John Donahoe resigns amid declining sales; board names longtime executive Elliott Hill as successor",
        "management_change",
    ),
    (
        "Starbucks replaces CEO Laxman Narasimhan with Chipotle executive Brian Niccol effective immediately",
        "management_change",
    ),
    (
        "Disney board unanimously extends Bob Iger contract as CEO through 2028 while naming successor candidates",
        "management_change",
    ),
    (
        "Google DeepMind chief Demis Hassabis promoted to CTO of Alphabet reporting directly to Sundar Pichai",
        "management_change",
    ),
    (
        "Goldman Sachs announces departure of co-head of investment banking amid leadership restructuring",
        "management_change",
    ),
    (
        "Tesla board appoints new independent chair as Elon Musk reduces day-to-day management responsibilities",
        "management_change",
    ),
    (
        "Citigroup CEO Jane Fraser announces major reorganization eliminating two management layers",
        "management_change",
    ),
    (
        "Microsoft names Satya Nadella as Executive Chairman while promoting internal candidate to CEO role",
        "management_change",
    ),
    (
        "Amazon CFO Brian Olsavsky announces retirement after 22 years with the company",
        "management_change",
    ),
    (
        "Wells Fargo CEO Charlie Scharf steps down; board begins external search for successor",
        "management_change",
    ),
    (
        "UnitedHealth Group CEO Andrew Witty resigns for personal reasons; board names interim replacement",
        "management_change",
    ),
    (
        "Uber co-founder Travis Kalanick sells remaining $2.5 billion stake severing final ties with company",
        "management_change",
    ),
    (
        "JPMorgan Chase announces succession planning process as Jamie Dimon signals retirement within five years",
        "management_change",
    ),
    (
        "Netflix co-CEO Ted Sarandos assumes sole CEO role as Greg Peters transitions to president and COO",
        "management_change",
    ),
    (
        "Qualcomm president Cristiano Amon announces executive reorganization merging chip and licensing divisions",
        "management_change",
    ),
    (
        "Ford Motor Company replaces CFO amid concerns over electric vehicle division financial reporting",
        "management_change",
    ),
    (
        "Meta Platforms CTO Andrew Bosworth announces departure to pursue venture capital",
        "management_change",
    ),
    (
        "Berkshire Hathaway vice chairman Greg Abel assumes expanded operational control as Warren Buffett reduces role",
        "management_change",
    ),
    (
        "TSMC founder Morris Chang formally retires from all advisory roles with the company",
        "management_change",
    ),
    (
        "Salesforce co-CEO Bret Taylor resigns to launch AI startup leaving Marc Benioff as sole chief executive",
        "management_change",
    ),
    (
        "General Electric CEO Larry Culp announces retirement following successful three-way company split",
        "management_change",
    ),
    (
        "Pfizer board fires CEO Albert Bourla following string of failed acquisitions and pipeline setbacks",
        "management_change",
    ),
    (
        "Sam Altman briefly ousted as OpenAI CEO by board then reinstated after employee revolt and Microsoft pressure",
        "management_change",
    ),
    (
        "Stripe co-founders Patrick and John Collison announce new president to lead IPO preparation",
        "management_change",
    ),
    (
        "AMD CEO Lisa Su named to additional role of chair of the board of directors",
        "management_change",
    ),
    (
        "Chevron appoints new head of upstream operations as part of leadership refresh following Pioneer acquisition",
        "management_change",
    ),
    (
        "Target CEO Brian Cornell announces succession planning with retirement expected within 18 months",
        "management_change",
    ),
    (
        "Rivian CEO RJ Scaringe restructures leadership team consolidating engineering and manufacturing under single SVP",
        "management_change",
    ),
    (
        "NVIDIA Jensen Huang promotes three executives to EVP roles in clearest succession signal to date",
        "management_change",
    ),
    (
        "Twitter board fires CEO Parag Agrawal following Elon Musk's completion of $44 billion acquisition",
        "management_change",
    ),
    (
        "Sony Interactive Entertainment replaces PlayStation division head Jim Ryan with Hideaki Nishino and Hermen Hulst",
        "management_change",
    ),
    (
        "Activision Blizzard CEO Bobby Kotick departs following completion of Microsoft acquisition",
        "management_change",
    ),
    (
        "Moderna CEO Stephane Bancel announces sabbatical raising questions about succession planning",
        "management_change",
    ),
    (
        "Shell CEO Wael Sawan announces strategic pivot back to oil and gas reducing renewable energy leadership team",
        "management_change",
    ),
    (
        "Coinbase president and COO Emilie Choi departs amid broader executive restructuring",
        "management_change",
    ),
    (
        "AstraZeneca CEO Pascal Soriot extends contract through 2030 ending speculation about retirement",
        "management_change",
    ),
    (
        "Volkswagen Group CEO Oliver Blume fires software division CARIAD leadership amid development delays",
        "management_change",
    ),
    (
        "Kroger names new Chief Digital Officer to accelerate e-commerce transformation",
        "management_change",
    ),
    (
        "Delta Air Lines CEO Ed Bastian announces succession plan naming president Glen Hauenstein as next CEO",
        "management_change",
    ),
    (
        "Snowflake replaces CEO Frank Slootman with Sridhar Ramaswamy amid growth deceleration concerns",
        "management_change",
    ),
    (
        "Procter & Gamble appoints new Chief Supply Chain Officer amid logistics cost optimization push",
        "management_change",
    ),
    (
        "Epic Games founder Tim Sweeney fires 16% of workforce and restructures executive team",
        "management_change",
    ),
    (
        "Arm Holdings CEO Rene Haas outlines organizational restructuring separating chip design from licensing units",
        "management_change",
    ),
    (
        "Abbott Laboratories CEO Robert Ford announces retirement effective end of fiscal year",
        "management_change",
    ),
    (
        "Toyota Motor Corporation president Akio Toyoda steps down as CEO but remains chairman",
        "management_change",
    ),
    (
        "Goldman Sachs promotes Ashok Varadhan and Dan Dees as co-heads of banking and markets division",
        "management_change",
    ),
    (
        "Pinterest CEO Bill Ready resigns after less than two years amid strategic disagreements with board",
        "management_change",
    ),
    # ══════════════════════════════════════════════════════════
    # MERGER & ACQUISITION (50)
    # ══════════════════════════════════════════════════════════
    (
        "Microsoft completes $69 billion acquisition of Activision Blizzard after CMA approval",
        "merger_acquisition",
    ),
    (
        "Exxon Mobil announces $60 billion all-stock acquisition of Pioneer Natural Resources",
        "merger_acquisition",
    ),
    (
        "Broadcom closes $61 billion acquisition of VMware transforming into infrastructure software giant",
        "merger_acquisition",
    ),
    (
        "Chevron agrees to acquire Hess Corporation in $53 billion all-stock deal for Guyana oil assets",
        "merger_acquisition",
    ),
    (
        "Cisco Systems completes $28 billion acquisition of Splunk for cybersecurity and observability",
        "merger_acquisition",
    ),
    (
        "AbbVie to acquire ImmunoGen for $10.1 billion gaining antibody-drug conjugate cancer therapy Elahere",
        "merger_acquisition",
    ),
    (
        "Capital One announces $35.3 billion acquisition of Discover Financial Services creating payments giant",
        "merger_acquisition",
    ),
    (
        "Pfizer completes $43 billion acquisition of Seagen bolstering oncology pipeline with ADC technology",
        "merger_acquisition",
    ),
    (
        "Adobe terminates $20 billion acquisition of Figma after regulatory opposition from EU and UK authorities",
        "merger_acquisition",
    ),
    (
        "Nippon Steel proposes $14.9 billion acquisition of United States Steel Corporation pending CFIUS review",
        "merger_acquisition",
    ),
    (
        "Synopsys announces $35 billion acquisition of Ansys combining EDA tools with engineering simulation",
        "merger_acquisition",
    ),
    (
        "Johnson & Johnson spins off consumer health division as independent company named Kenvue",
        "merger_acquisition",
    ),
    (
        "Mars Inc. agrees to acquire Kellanova for $36 billion in largest food industry deal this decade",
        "merger_acquisition",
    ),
    (
        "General Electric completes three-way split into GE Aerospace, GE Vernova, and GE HealthCare",
        "merger_acquisition",
    ),
    (
        "Danaher Corporation spins off environmental and applied solutions segment as independent company",
        "merger_acquisition",
    ),
    (
        "Oracle acquires Cerner for $28.3 billion expanding into healthcare IT and electronic health records",
        "merger_acquisition",
    ),
    (
        "Hewlett Packard Enterprise agrees to acquire Juniper Networks for $14 billion in cash",
        "merger_acquisition",
    ),
    (
        "Linde plc agrees to acquire BOC Group rival in $8 billion industrial gas consolidation deal",
        "merger_acquisition",
    ),
    (
        "ConocoPhillips announces $22.5 billion acquisition of Marathon Oil expanding Permian Basin footprint",
        "merger_acquisition",
    ),
    (
        "Merck acquires Prometheus Biosciences for $10.8 billion gaining pipeline of autoimmune disease treatments",
        "merger_acquisition",
    ),
    (
        "Alphabet subsidiary Google agrees to acquire cybersecurity firm Wiz for $23 billion",
        "merger_acquisition",
    ),
    (
        "BlackRock completes $12.5 billion acquisition of Global Infrastructure Partners",
        "merger_acquisition",
    ),
    (
        "Amgen closes $28 billion acquisition of Horizon Therapeutics gaining rare disease portfolio",
        "merger_acquisition",
    ),
    (
        "Emerson Electric acquires National Instruments for $8.2 billion in test and measurement expansion",
        "merger_acquisition",
    ),
    (
        "Liberty Media completes merger with Formula One Group creating combined sports entertainment company",
        "merger_acquisition",
    ),
    (
        "Dassault Systemes acquires Medidata Solutions for $5.8 billion in life sciences software deal",
        "merger_acquisition",
    ),
    (
        "Palo Alto Networks acquires Talon Cyber Security for $625 million expanding enterprise browser security",
        "merger_acquisition",
    ),
    (
        "Roivant Sciences sells Telavant to Roche for $7.1 billion after successful IBD drug trial",
        "merger_acquisition",
    ),
    (
        "Silver Lake Partners takes Qualtrics private in $12.5 billion deal following SAP spinoff",
        "merger_acquisition",
    ),
    (
        "Novo Holdings agrees to acquire contract manufacturer Catalent for $16.5 billion",
        "merger_acquisition",
    ),
    (
        "Walt Disney Company divests India streaming operations through merger with Reliance Industries",
        "merger_acquisition",
    ),
    (
        "AMD completes $49 billion acquisition of Xilinx expanding into FPGA and adaptive computing",
        "merger_acquisition",
    ),
    (
        "Brookfield Asset Management acquires Origin Energy for $10.2 billion in Australian renewable energy bet",
        "merger_acquisition",
    ),
    (
        "Intercontinental Exchange completes $11.7 billion acquisition of Black Knight for mortgage technology",
        "merger_acquisition",
    ),
    (
        "Spirit Airlines and JetBlue Airways abandon $3.8 billion merger after federal judge blocks the deal",
        "merger_acquisition",
    ),
    (
        "Lululemon Athletica acquires home fitness company Mirror for $500 million in direct-to-consumer push",
        "merger_acquisition",
    ),
    (
        "Thoma Bravo takes Coupa Software private in $8 billion enterprise procurement technology deal",
        "merger_acquisition",
    ),
    (
        "Saudi Aramco acquires 10% stake in Chinese refiner Rongsheng Petrochemical for $3.6 billion",
        "merger_acquisition",
    ),
    (
        "TPG Inc. agrees to acquire majority stake in Creative Artists Agency at $7 billion enterprise valuation",
        "merger_acquisition",
    ),
    (
        "Renault Group and Nissan Motor restructure alliance with Renault reducing stake from 43% to 15%",
        "merger_acquisition",
    ),
    (
        "CVS Health completes $8 billion acquisition of primary care provider Oak Street Health",
        "merger_acquisition",
    ),
    (
        "Verizon Communications acquires Frontier Communications for $20 billion in fiber network expansion",
        "merger_acquisition",
    ),
    (
        "Ares Management acquires majority stake in infrastructure services firm from Blackstone for $3.5 billion",
        "merger_acquisition",
    ),
    (
        "Amazon acquires primary care provider One Medical for $3.9 billion expanding healthcare presence",
        "merger_acquisition",
    ),
    (
        "EQT AB agrees to acquire Baring Private Equity Asia for $7.5 billion creating pan-Asian PE platform",
        "merger_acquisition",
    ),
    (
        "Citigroup divests consumer banking operations in 14 international markets as part of strategic simplification",
        "merger_acquisition",
    ),
    (
        "SK Hynix completes $9 billion acquisition of Intel's NAND flash memory business",
        "merger_acquisition",
    ),
    (
        "Bain Capital acquires Evident Scientific from Olympus Corporation for $3.2 billion in life science instruments",
        "merger_acquisition",
    ),
    (
        "TotalEnergies acquires 50% stake in offshore wind developer Clearway Energy for $1.6 billion",
        "merger_acquisition",
    ),
    (
        "PayPal explores strategic alternatives for Honey rewards division including possible sale at $2 billion valuation",
        "merger_acquisition",
    ),
    # ══════════════════════════════════════════════════════════
    # PRICING CHANGE (50)
    # ══════════════════════════════════════════════════════════
    (
        "Tesla reduces Model Y prices by 15% across all markets in bid to boost demand amid rising competition",
        "pricing_change",
    ),
    (
        "Amazon Web Services announces 30% price reduction on core EC2 compute and S3 storage services",
        "pricing_change",
    ),
    (
        "Netflix raises standard plan subscription price by $2 to $17.99 per month in United States",
        "pricing_change",
    ),
    (
        "Apple increases App Store commission take to 30% for digital goods subscriptions over $1 million annual revenue",
        "pricing_change",
    ),
    (
        "Saudi Arabia announces unexpected 1 million barrel per day voluntary oil production cut effective immediately",
        "pricing_change",
    ),
    (
        "OPEC+ agrees to extend production cuts through 2025 removing 2.2 million barrels per day from global supply",
        "pricing_change",
    ),
    (
        "Eli Lilly cuts list price of Mounjaro weight loss drug by 50% to $500 per month for self-pay patients",
        "pricing_change",
    ),
    (
        "Disney increases Disney+ ad-free subscription price by 27% to $15.99 per month",
        "pricing_change",
    ),
    (
        "Microsoft raises Microsoft 365 enterprise subscription prices by 20% citing AI integration costs",
        "pricing_change",
    ),
    (
        "Intel slashes data center GPU prices by 40% in aggressive move to compete with NVIDIA for AI workloads",
        "pricing_change",
    ),
    (
        "Costco raises annual membership fees by $5 for first time in seven years to $65 for Gold Star members",
        "pricing_change",
    ),
    (
        "Google Cloud Platform announces sustained-use pricing discounts of up to 40% to challenge AWS dominance",
        "pricing_change",
    ),
    (
        "Novo Nordisk reduces Wegovy list price by 40% following political pressure on GLP-1 drug costs",
        "pricing_change",
    ),
    (
        "Uber implements surge pricing cap limiting peak-hour multiplier to 2x in major US metropolitan markets",
        "pricing_change",
    ),
    (
        "Samsung cuts Galaxy S24 Ultra pricing by $200 in direct competitive response to iPhone 16 Pro launch",
        "pricing_change",
    ),
    (
        "Adobe increases Creative Cloud subscription prices by 9% across all individual and team plans",
        "pricing_change",
    ),
    (
        "Amazon raises Prime membership annual fee by $20 to $159 citing increased shipping and content costs",
        "pricing_change",
    ),
    (
        "Ford Motor Company reduces Mustang Mach-E pricing by up to $8,100 to match Tesla price reductions",
        "pricing_change",
    ),
    (
        "Spotify raises premium subscription price by $1 to $11.99 per month in 53 markets globally",
        "pricing_change",
    ),
    (
        "TSMC increases advanced node wafer prices by 8% for 3nm and below effective next quarter",
        "pricing_change",
    ),
    (
        "Rivian raises R1T and R1S vehicle prices by 20% citing persistent supply chain cost inflation",
        "pricing_change",
    ),
    (
        "Meta introduces $14.99 monthly subscription fee for ad-free Instagram and Facebook in European Union",
        "pricing_change",
    ),
    (
        "General Motors cuts Chevrolet Blazer EV price by $6,250 following slow initial sales",
        "pricing_change",
    ),
    (
        "Oracle offers 50% discount on cloud infrastructure pricing for customers migrating from AWS",
        "pricing_change",
    ),
    (
        "United Airlines introduces basic economy fare class with 30% lower prices but no carry-on bag included",
        "pricing_change",
    ),
    (
        "Salesforce increases Data Cloud pricing by 35% reflecting AI-powered analytics feature additions",
        "pricing_change",
    ),
    (
        "BYD reduces Seal sedan pricing below $25,000 in China intensifying EV price war with Tesla",
        "pricing_change",
    ),
    (
        "Target Corporation implements broad price reductions on 5,000 everyday essential items",
        "pricing_change",
    ),
    (
        "Qualcomm raises licensing fees for 5G patents by 15% affecting major smartphone manufacturers",
        "pricing_change",
    ),
    (
        "Shopify reduces payment processing fees by 10 basis points for merchants on Plus plan",
        "pricing_change",
    ),
    (
        "NIO introduces battery rental subscription option reducing upfront vehicle purchase price by $10,000",
        "pricing_change",
    ),
    (
        "Warner Bros. Discovery raises Max ad-free plan price by $1 to $16.99 per month ahead of live sports launch",
        "pricing_change",
    ),
    (
        "Starbucks increases average beverage prices by 6% across US locations citing labor and commodity costs",
        "pricing_change",
    ),
    (
        "AMD undercuts NVIDIA by pricing MI300X AI accelerator 30% below comparable H100 configurations",
        "pricing_change",
    ),
    (
        "Walmart announces rollback pricing on 7,000 items as part of aggressive deflation marketing campaign",
        "pricing_change",
    ),
    (
        "Pfizer reduces list price of COVID-19 antiviral Paxlovid by 65% for uninsured patients",
        "pricing_change",
    ),
    (
        "Airbnb introduces 15% service fee cap for guests in response to backlash over hidden pricing",
        "pricing_change",
    ),
    (
        "DoorDash eliminates delivery fees for DashPass subscribers ordering from restaurants within 1 mile",
        "pricing_change",
    ),
    (
        "Boeing raises 737 MAX list prices by 5% reflecting strong order backlog and production constraints",
        "pricing_change",
    ),
    (
        "CVS Health reduces prices on over 1,500 store-brand health products by average of 25%",
        "pricing_change",
    ),
    (
        "Nvidia raises H200 AI GPU pricing by 12% amid persistent supply constraints and overwhelming demand",
        "pricing_change",
    ),
    (
        "Chevron lowers gasoline prices at company-owned stations by $0.15 per gallon in competitive markets",
        "pricing_change",
    ),
    (
        "CrowdStrike introduces consumption-based pricing model replacing traditional per-seat licensing",
        "pricing_change",
    ),
    (
        "Toyota raises MSRP on all RAV4 hybrid models by $1,500 due to continued strong demand",
        "pricing_change",
    ),
    (
        "Broadcom increases VMware subscription prices by 300% following acquisition triggering customer backlash",
        "pricing_change",
    ),
    (
        "Delta Air Lines implements dynamic award pricing eliminating fixed mileage redemption charts",
        "pricing_change",
    ),
    (
        "Albemarle reduces lithium contract prices by 20% as oversupply conditions persist in battery materials market",
        "pricing_change",
    ),
    (
        "McDonald's introduces $5 value meal nationwide in response to consumer pushback on menu price inflation",
        "pricing_change",
    ),
    (
        "ServiceNow raises per-user pricing by 8% for new enterprise contracts beginning next fiscal year",
        "pricing_change",
    ),
    (
        "Lucid Motors cuts Air sedan pricing by $13,000 following disappointing demand in premium EV segment",
        "pricing_change",
    ),
    # ══════════════════════════════════════════════════════════
    # TECH BREAKTHROUGH (50)
    # ══════════════════════════════════════════════════════════
    (
        "Google DeepMind achieves breakthrough in protein structure prediction with AlphaFold 3 covering all biomolecules",
        "tech_breakthrough",
    ),
    (
        "OpenAI demonstrates GPT-5 with PhD-level reasoning capabilities across mathematics and science domains",
        "tech_breakthrough",
    ),
    (
        "IBM announces 1,000+ qubit quantum processor Condor achieving quantum advantage on optimization problems",
        "tech_breakthrough",
    ),
    (
        "NVIDIA reveals Blackwell B200 GPU architecture with 20 petaflops of AI inference performance",
        "tech_breakthrough",
    ),
    (
        "MIT researchers develop solid-state battery achieving 10,000 charge cycles with zero degradation",
        "tech_breakthrough",
    ),
    (
        "Boston Dynamics demonstrates autonomous humanoid robot performing complex warehouse logistics tasks",
        "tech_breakthrough",
    ),
    (
        "Google Quantum AI achieves error-corrected quantum computation milestone using surface code protocol",
        "tech_breakthrough",
    ),
    (
        "Tesla FSD v13 achieves Level 4 autonomous driving certification from NHTSA in controlled environments",
        "tech_breakthrough",
    ),
    (
        "Meta AI releases Llama 4 open-source language model matching GPT-4 performance at fraction of compute cost",
        "tech_breakthrough",
    ),
    (
        "Samsung demonstrates 2nm GAA transistor technology achieving 40% power reduction versus 3nm node",
        "tech_breakthrough",
    ),
    (
        "Anthropic publishes research achieving interpretable neural network weights for safety-critical AI systems",
        "tech_breakthrough",
    ),
    (
        "CRISPR Therapeutics receives approval for first gene editing therapy treating sickle cell disease",
        "tech_breakthrough",
    ),
    (
        "Moderna demonstrates successful Phase 2 results for personalized mRNA cancer vaccine with 65% reduction in recurrence",
        "tech_breakthrough",
    ),
    (
        "Apple neural engine team achieves on-device large language model inference with 30B parameter model on iPhone",
        "tech_breakthrough",
    ),
    (
        "TSMC announces successful tape-out of 1.4nm process technology two years ahead of industry roadmap",
        "tech_breakthrough",
    ),
    (
        "SpaceX Starship completes first successful orbital flight and booster landing on launch tower",
        "tech_breakthrough",
    ),
    (
        "DeepMind develops AI system that discovers new mathematical theorems verified by human mathematicians",
        "tech_breakthrough",
    ),
    (
        "Researchers at Stanford achieve room-temperature superconductivity at 1 gigapascal pressure",
        "tech_breakthrough",
    ),
    (
        "Microsoft Research demonstrates AI model capable of writing verified bug-free code with formal proofs",
        "tech_breakthrough",
    ),
    (
        "Intel Labs announces photonic computing chip integrating optical interconnects with silicon transistors",
        "tech_breakthrough",
    ),
    (
        "BioNTech demonstrates individualized neoantigen therapy showing 40% improvement in pancreatic cancer survival",
        "tech_breakthrough",
    ),
    (
        "Toyota develops solid-state battery for EVs achieving 900-mile range with 10-minute charging time",
        "tech_breakthrough",
    ),
    (
        "Cerebras Systems launches wafer-scale AI training system achieving linear scaling to 1 million cores",
        "tech_breakthrough",
    ),
    (
        "Google Research team achieves breakthrough in nuclear fusion simulation using quantum computing",
        "tech_breakthrough",
    ),
    (
        "ARM develops new processor architecture achieving 2x performance per watt versus current generation",
        "tech_breakthrough",
    ),
    (
        "Novartis CAR-T cell therapy demonstrates complete remission in 80% of aggressive lymphoma patients",
        "tech_breakthrough",
    ),
    (
        "Amazon Robotics develops fully autonomous warehouse system requiring zero human intervention",
        "tech_breakthrough",
    ),
    (
        "ASML demonstrates next-generation High-NA EUV lithography achieving sub-8nm patterning resolution",
        "tech_breakthrough",
    ),
    (
        "Neuralink completes first successful human brain-computer interface implant enabling cursor control",
        "tech_breakthrough",
    ),
    (
        "Researchers achieve quantum internet prototype transmitting entangled photons over 1,000 kilometers",
        "tech_breakthrough",
    ),
    (
        "Waymo autonomous vehicles complete 1 billion miles of fully driverless operation with zero at-fault fatalities",
        "tech_breakthrough",
    ),
    (
        "DARPA-funded team demonstrates hypersonic scramjet engine sustaining Mach 7 flight for 300 seconds",
        "tech_breakthrough",
    ),
    (
        "Illumina sequences complete human genome in under 60 minutes using new chemistry platform",
        "tech_breakthrough",
    ),
    (
        "Graphcore develops next-generation IPU achieving 10x improvement in LLM training efficiency",
        "tech_breakthrough",
    ),
    (
        "Berkeley Lab researchers create new catalyst enabling direct air capture of CO2 at $100 per ton",
        "tech_breakthrough",
    ),
    (
        "Baidu demonstrates autonomous driving system operating without safety driver in dense urban Beijing traffic",
        "tech_breakthrough",
    ),
    (
        "Samsung achieves 3D NAND flash memory stacking beyond 300 layers with industry-leading density",
        "tech_breakthrough",
    ),
    (
        "Oxford Nanopore delivers real-time pathogen genomic sequencing in under 30 minutes for clinical diagnostics",
        "tech_breakthrough",
    ),
    (
        "Boston Metal demonstrates commercial-scale molten oxide electrolysis producing zero-emission steel",
        "tech_breakthrough",
    ),
    (
        "Qualcomm neuromorphic computing team develops chip mimicking human brain synaptic plasticity",
        "tech_breakthrough",
    ),
    (
        "Form Energy demonstrates 100-hour iron-air battery system enabling seasonal grid-scale energy storage",
        "tech_breakthrough",
    ),
    (
        "Alphabet subsidiary Isomorphic Labs identifies three novel drug candidates using AI molecular design",
        "tech_breakthrough",
    ),
    (
        "Honda and General Motors unveil jointly developed solid-state EV battery achieving 500 Wh/kg energy density",
        "tech_breakthrough",
    ),
    (
        "Intel demonstrates fully integrated silicon photonics transceiver operating at 1.6 terabits per second",
        "tech_breakthrough",
    ),
    (
        "Vertex Pharmaceuticals CRISPR gene therapy cures Type 1 diabetes in Phase 2 clinical trial",
        "tech_breakthrough",
    ),
    (
        "Commonwealth Fusion Systems achieves net energy gain from compact fusion reactor prototype",
        "tech_breakthrough",
    ),
    (
        "NVIDIA demonstrates digital twin technology simulating entire semiconductor fab for yield optimization",
        "tech_breakthrough",
    ),
    (
        "Recursion Pharmaceuticals AI platform discovers novel antibiotic effective against drug-resistant bacteria",
        "tech_breakthrough",
    ),
    (
        "Rivian develops 800V EV architecture enabling 300-mile range addition in 15 minutes of charging",
        "tech_breakthrough",
    ),
    (
        "Google Fiber achieves 100 Gbps residential internet service using next-generation passive optical networking",
        "tech_breakthrough",
    ),
    # ══════════════════════════════════════════════════════════
    # PARTNERSHIP (50)
    # ══════════════════════════════════════════════════════════
    (
        "Microsoft invests $10 billion in OpenAI securing exclusive cloud computing rights for GPT model training",
        "partnership",
    ),
    (
        "Apple and Goldman Sachs launch Apple Savings account offering 4.15% APY integrated with Apple Wallet",
        "partnership",
    ),
    (
        "NVIDIA partners with Mercedes-Benz to deploy DRIVE Orin platform across entire next-generation vehicle lineup",
        "partnership",
    ),
    (
        "Google Cloud signs $1 billion multi-year deal with Mayo Clinic for AI-powered healthcare analytics",
        "partnership",
    ),
    (
        "Amazon and Stellantis announce partnership to deploy custom electric delivery vans across logistics network",
        "partnership",
    ),
    (
        "Samsung and Google deepen partnership integrating Gemini AI across Galaxy smartphone ecosystem",
        "partnership",
    ),
    (
        "Pfizer and BioNTech extend mRNA vaccine collaboration through 2030 covering six infectious disease programs",
        "partnership",
    ),
    (
        "Oracle and NVIDIA announce expanded partnership for sovereign AI cloud infrastructure deployment",
        "partnership",
    ),
    (
        "Walmart partners with Salesforce to offer commerce technology to other retailers as white-label service",
        "partnership",
    ),
    (
        "Tesla licenses Full Self-Driving technology to Hyundai Motor Group for integration in Genesis vehicles",
        "partnership",
    ),
    (
        "Microsoft and Mistral AI sign partnership agreement for Azure cloud deployment of European language models",
        "partnership",
    ),
    (
        "Apple partners with Broadcom on custom 5G modem chip development for future iPhone models",
        "partnership",
    ),
    (
        "Amazon Web Services and Anthropic announce $4 billion partnership for Claude AI model deployment",
        "partnership",
    ),
    (
        "Ford and SK Innovation form BlueOvalSK joint venture investing $11.4 billion in EV battery plants",
        "partnership",
    ),
    (
        "Meta and Qualcomm sign multi-year agreement for custom Llama AI chips in Quest headsets",
        "partnership",
    ),
    (
        "JPMorgan Chase and Visa launch embedded finance platform enabling banking-as-a-service for fintechs",
        "partnership",
    ),
    (
        "Boeing and Lockheed Martin form joint venture for next-generation military satellite constellation",
        "partnership",
    ),
    (
        "Google and Samsung announce seven-year patent cross-licensing agreement covering mobile technologies",
        "partnership",
    ),
    (
        "Eli Lilly partners with Amazon Pharmacy for direct-to-consumer GLP-1 drug delivery service",
        "partnership",
    ),
    (
        "Spotify and Universal Music Group sign landmark revenue-sharing deal restructuring streaming economics",
        "partnership",
    ),
    (
        "Intel and Tower Semiconductor form strategic foundry partnership for specialty chip manufacturing",
        "partnership",
    ),
    (
        "Uber and Waymo expand autonomous ride-hailing partnership to additional US metropolitan markets",
        "partnership",
    ),
    (
        "TSMC and Sony Semiconductor establish joint venture for specialty chip fabrication in Kumamoto, Japan",
        "partnership",
    ),
    (
        "Mastercard and JPMorgan partner on blockchain-based cross-border B2B payment settlement platform",
        "partnership",
    ),
    (
        "Salesforce and IBM Watson integrate AI capabilities for enterprise customer service automation",
        "partnership",
    ),
    (
        "Chevron and Bunge form renewable fuels joint venture investing $2.5 billion in sustainable aviation fuel",
        "partnership",
    ),
    (
        "AMD and Samsung collaborate on custom Radeon GPU integration for next-generation Galaxy mobile devices",
        "partnership",
    ),
    (
        "Netflix partners with Microsoft for advertising technology powering its ad-supported streaming tier",
        "partnership",
    ),
    (
        "Johnson & Johnson and Legend Biotech expand CAR-T cell therapy manufacturing partnership globally",
        "partnership",
    ),
    (
        "Snowflake and NVIDIA partner to enable GPU-accelerated data processing within the Data Cloud platform",
        "partnership",
    ),
    (
        "BMW Group and Qualcomm sign long-term agreement for next-generation autonomous driving chip platform",
        "partnership",
    ),
    (
        "Adobe and NVIDIA develop joint AI content creation pipeline integrating Firefly with Omniverse",
        "partnership",
    ),
    (
        "Costco partners with Uber Eats for same-day delivery of warehouse club products in US markets",
        "partnership",
    ),
    (
        "Moderna and Merck expand personalized cancer vaccine collaboration following positive Phase 2 melanoma data",
        "partnership",
    ),
    (
        "Cisco and Splunk integrate security operations platforms following acquisition completion",
        "partnership",
    ),
    (
        "Toyota and Panasonic restructure Prime Planet Energy joint venture doubling EV battery production capacity",
        "partnership",
    ),
    (
        "CrowdStrike and AWS deepen strategic partnership for cloud-native security across government workloads",
        "partnership",
    ),
    (
        "Goldman Sachs and Apple explore expansion of financial products partnership beyond savings accounts",
        "partnership",
    ),
    (
        "Siemens and NVIDIA partner on industrial metaverse platform connecting Xcelerator with Omniverse",
        "partnership",
    ),
    (
        "Rivian and Volkswagen Group announce $5 billion joint venture for shared electric vehicle architecture",
        "partnership",
    ),
    (
        "Palantir and Oracle form partnership deploying AIP platform on Oracle Cloud Infrastructure",
        "partnership",
    ),
    (
        "AstraZeneca and Daiichi Sankyo expand antibody-drug conjugate partnership with $6 billion upfront payment",
        "partnership",
    ),
    (
        "Broadcom and Google Cloud announce strategic partnership for mainframe modernization services",
        "partnership",
    ),
    (
        "NIO and CATL sign long-term battery supply agreement securing cell capacity through 2030",
        "partnership",
    ),
    (
        "Palo Alto Networks and Google Cloud integrate Cortex XSIAM with Chronicle security analytics",
        "partnership",
    ),
    (
        "General Motors and Samsung SDI announce $3 billion joint venture for US EV battery cell production",
        "partnership",
    ),
    (
        "ServiceNow and Accenture expand alliance for AI-powered enterprise workflow transformation",
        "partnership",
    ),
    (
        "Shell and ExxonMobil form joint venture for carbon capture and storage in Gulf Coast industrial corridor",
        "partnership",
    ),
    (
        "Pinterest partners with Amazon for third-party advertising technology enabling shoppable product pins",
        "partnership",
    ),
    (
        "ARM and NVIDIA extend architecture licensing agreement enabling custom Neoverse CPU development",
        "partnership",
    ),
    # ══════════════════════════════════════════════════════════
    # GEOPOLITICAL (50)
    # ══════════════════════════════════════════════════════════
    (
        "United States imposes comprehensive export controls blocking NVIDIA and AMD AI chip sales to China",
        "geopolitical",
    ),
    (
        "China retaliates against US chip restrictions with export ban on gallium and germanium rare earth minerals",
        "geopolitical",
    ),
    (
        "European Union imposes 45% tariff on Chinese electric vehicle imports following anti-subsidy investigation",
        "geopolitical",
    ),
    (
        "Russia halts natural gas pipeline flows to Europe through Nord Stream 1 amid escalating Ukraine conflict",
        "geopolitical",
    ),
    (
        "Taiwan Strait tensions escalate as China conducts military exercises near TSMC fabrication facilities",
        "geopolitical",
    ),
    (
        "US Treasury sanctions Russian central bank freezing $300 billion in foreign exchange reserves",
        "geopolitical",
    ),
    (
        "Japan and Netherlands agree to restrict semiconductor equipment exports to China aligning with US policy",
        "geopolitical",
    ),
    (
        "India bans 59 Chinese mobile applications including TikTok and WeChat citing national security concerns",
        "geopolitical",
    ),
    (
        "OPEC+ members led by Saudi Arabia announce surprise production cut of 1.16 million barrels per day",
        "geopolitical",
    ),
    (
        "US-China trade war escalates with 25% tariffs imposed on $200 billion of Chinese goods",
        "geopolitical",
    ),
    (
        "Ukraine grain export corridor agreement collapses sending wheat futures to 6-month highs",
        "geopolitical",
    ),
    (
        "European Commission proposes ban on Russian oil imports phased over six months",
        "geopolitical",
    ),
    (
        "US Commerce Department adds Huawei to Entity List cutting off access to American technology suppliers",
        "geopolitical",
    ),
    (
        "China imposes anti-foreign sanctions law retaliating against Western restrictions on technology transfers",
        "geopolitical",
    ),
    (
        "Houthi rebel attacks on Red Sea shipping force major carriers to suspend transit through Suez Canal",
        "geopolitical",
    ),
    (
        "US executive order restricts American investment in Chinese AI, quantum computing, and semiconductor companies",
        "geopolitical",
    ),
    (
        "European energy crisis deepens as Russia reduces gas deliveries through Ukraine transit pipeline by 40%",
        "geopolitical",
    ),
    (
        "South Korea and Japan normalize trade relations ending three-year dispute over semiconductor materials export controls",
        "geopolitical",
    ),
    (
        "US CHIPS Act allocates $52.7 billion in subsidies for domestic semiconductor manufacturing",
        "geopolitical",
    ),
    (
        "China launches anti-dumping investigation into Australian wine imports escalating bilateral trade tensions",
        "geopolitical",
    ),
    (
        "Israel-Hamas conflict disrupts submarine cable infrastructure in eastern Mediterranean affecting data traffic",
        "geopolitical",
    ),
    (
        "European Union reaches agreement on Carbon Border Adjustment Mechanism taxing imported goods by carbon content",
        "geopolitical",
    ),
    (
        "US designates Chinese biotech companies as entities of concern restricting pharmaceutical supply chain ties",
        "geopolitical",
    ),
    (
        "India emerges as alternative iPhone manufacturing hub as Apple accelerates supply chain shift from China",
        "geopolitical",
    ),
    (
        "Russia nationalizes Danone and Carlsberg operations seizing $1.5 billion in foreign corporate assets",
        "geopolitical",
    ),
    (
        "G7 nations agree to $60 price cap on Russian seaborne crude oil exports",
        "geopolitical",
    ),
    (
        "China restricts graphite exports critical for EV battery anodes requiring new export licensing regime",
        "geopolitical",
    ),
    (
        "US-EU Trade and Technology Council reaches agreement on AI governance standards for cross-border commerce",
        "geopolitical",
    ),
    (
        "Turkey blocks Sweden's NATO membership bid creating uncertainty for European defense procurement",
        "geopolitical",
    ),
    (
        "Philippines and China maritime confrontation in South China Sea threatens shipping lanes carrying $3 trillion in trade",
        "geopolitical",
    ),
    (
        "US imposes secondary sanctions on entities facilitating Russian oil sales above G7 price cap",
        "geopolitical",
    ),
    (
        "European Commission launches probe into Chinese subsidies for wind turbine manufacturers entering EU market",
        "geopolitical",
    ),
    (
        "Argentina's new government abolishes currency controls and devalues peso by 54% in economic shock therapy",
        "geopolitical",
    ),
    (
        "Canada imposes 100% tariff on Chinese-made electric vehicles following US and EU trade actions",
        "geopolitical",
    ),
    (
        "Myanmar military government seizes $240 million in assets from foreign mining operations",
        "geopolitical",
    ),
    (
        "US-India trade agreement reduces tariffs on $10 billion of bilateral technology and agricultural goods",
        "geopolitical",
    ),
    (
        "Congo conflict escalates near cobalt mining regions threatening 70% of global cobalt supply",
        "geopolitical",
    ),
    (
        "Australia cancels French submarine contract in favor of AUKUS nuclear submarine deal creating diplomatic rift",
        "geopolitical",
    ),
    (
        "Panama Canal Authority implements water conservation surcharges of $300,000 per transit for large vessels",
        "geopolitical",
    ),
    (
        "Saudi Arabia threatens to abandon petrodollar agreement considering yuan-denominated oil sales to China",
        "geopolitical",
    ),
    (
        "US Department of Commerce restricts export of EUV lithography tools and advanced packaging equipment to China",
        "geopolitical",
    ),
    (
        "European Central Bank warns of financial stability risks from geopolitical fragmentation of global trade",
        "geopolitical",
    ),
    (
        "Indonesia bans nickel ore exports to force domestic processing creating supply constraints for battery makers",
        "geopolitical",
    ),
    (
        "US and allies impose coordinated sanctions on Iranian drone and missile component suppliers",
        "geopolitical",
    ),
    (
        "Mexico's near-shoring boom accelerates as companies relocate manufacturing from China to avoid US tariffs",
        "geopolitical",
    ),
    (
        "Taiwan passes emergency semiconductor security act restricting TSMC engineers from working for Chinese firms",
        "geopolitical",
    ),
    (
        "Brexit trade friction causes 25% decline in UK-EU goods trade volume since implementation",
        "geopolitical",
    ),
    (
        "Ethiopia's Tigray conflict disrupts rare earth mining operations critical for permanent magnet supply chain",
        "geopolitical",
    ),
    (
        "Japan intervenes in currency markets selling $30 billion to defend yen after slide to 160 per dollar",
        "geopolitical",
    ),
    (
        "US bipartisan legislation proposes revoking China's Permanent Normal Trade Relations status",
        "geopolitical",
    ),
]

# Quick validation
assert (
    len(FORMAL_EVENT_TESTS) == 500
), f"Expected 500 tests, got {len(FORMAL_EVENT_TESTS)}"
_counts = {}
for _, label in FORMAL_EVENT_TESTS:
    _counts[label] = _counts.get(label, 0) + 1
for label, count in sorted(_counts.items()):
    assert count == 50, f"Expected 50 for {label}, got {count}"
