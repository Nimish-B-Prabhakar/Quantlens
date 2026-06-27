"""
Held-Out Formal Financial Event Dataset — 500 NEW Statements
═══════════════════════════════════════════════════════════════

500 COMPLETELY NEW formal financial event statements for evaluating
fine-tuned FinBERT generalization. These statements use:

- Different companies (many not in training set)
- Different phrasing and sentence structures
- Different specific scenarios and details
- Same 10 categories, 50 per category

This is the TRUE test — if fine-tuned FinBERT performs well here,
the fine-tuning genuinely generalized rather than memorizing.
"""

HOLDOUT_EVENT_TESTS = [
    # ══════════════════════════════════════════════════════════
    # PRODUCT LAUNCH (50) — New companies, new products
    # ══════════════════════════════════════════════════════════
    (
        "Xiaomi Corporation rolls out the Xiaomi 15 Ultra smartphone featuring proprietary Surge S3 processor",
        "product_launch",
    ),
    (
        "Rolls-Royce Holdings debuts UltraFan next-generation jet engine for wide-body aircraft",
        "product_launch",
    ),
    (
        "Spotify Technology launches AI DJ feature globally with real-time personalized music curation",
        "product_launch",
    ),
    (
        "Roblox Corporation introduces Roblox Connect, a 3D social networking platform for virtual meetings",
        "product_launch",
    ),
    (
        "Dyson Ltd unveils solid-state electric vehicle prototype at Tokyo Motor Show",
        "product_launch",
    ),
    (
        "Snap Inc. releases Spectacles AR glasses with full holographic display capabilities",
        "product_launch",
    ),
    (
        "Block Inc. debuts Square Terminal Pro with integrated AI-powered inventory management",
        "product_launch",
    ),
    (
        "Zoom Video Communications launches Zoom Spaces, an AI meeting assistant with autonomous note-taking",
        "product_launch",
    ),
    (
        "Honeywell International introduces quantum computing system with 65 trapped-ion qubits",
        "product_launch",
    ),
    (
        "Airbus delivers first A321XLR ultra-long-range single-aisle aircraft to JetBlue Airways",
        "product_launch",
    ),
    (
        "MongoDB Inc. releases Atlas Vector Search for native AI application development",
        "product_launch",
    ),
    (
        "Lucid Motors begins deliveries of Gravity luxury electric SUV at manufacturing facility in Arizona",
        "product_launch",
    ),
    (
        "Databricks launches Mosaic AI platform enabling enterprise customers to build custom foundation models",
        "product_launch",
    ),
    (
        "Garmin Ltd introduces Fenix 9 solar-powered smartwatch with blood glucose monitoring",
        "product_launch",
    ),
    (
        "Volvo Cars unveils EX30 compact electric crossover with starting price under $35,000",
        "product_launch",
    ),
    (
        "Unity Technologies releases Unity 7 game engine with native generative AI asset creation tools",
        "product_launch",
    ),
    (
        "Medtronic plc launches Hugo robotic surgical system for neurosurgery procedures",
        "product_launch",
    ),
    (
        "Rivian delivers first commercial electric van fleet to FedEx under delivery partnership",
        "product_launch",
    ),
    (
        "Datadog Inc. introduces Bits AI assistant for automated infrastructure monitoring and troubleshooting",
        "product_launch",
    ),
    (
        "Hyundai Motor Group debuts IONIQ 9 three-row electric SUV on E-GMP platform",
        "product_launch",
    ),
    (
        "Twilio Inc. releases CustomerAI platform combining real-time data with predictive engagement",
        "product_launch",
    ),
    (
        "Porsche AG launches Macan Electric as first fully battery-powered Porsche SUV",
        "product_launch",
    ),
    (
        "Cloudflare Inc. debuts Workers AI allowing developers to run inference at network edge",
        "product_launch",
    ),
    (
        "Deere & Company introduces fully autonomous tractor for row-crop farming operations",
        "product_launch",
    ),
    (
        "Okta Inc. launches Identity Threat Protection with continuous risk assessment capabilities",
        "product_launch",
    ),
    (
        "Stellantis begins production of Ram 1500 REV all-electric pickup truck at Sterling Heights plant",
        "product_launch",
    ),
    (
        "HashiCorp releases Terraform Cloud with AI-powered infrastructure provisioning recommendations",
        "product_launch",
    ),
    (
        "Suzuki Motor Corporation reveals first electric motorcycle with solid-state battery at EICMA show",
        "product_launch",
    ),
    (
        "Atlassian Corporation launches Rovo AI knowledge assistant integrated across Jira and Confluence",
        "product_launch",
    ),
    (
        "Kia Corporation begins deliveries of EV9 flagship electric SUV to North American customers",
        "product_launch",
    ),
    (
        "Elastic NV introduces Elasticsearch Relevance Engine for AI-powered enterprise search",
        "product_launch",
    ),
    (
        "Siemens Energy unveils next-generation offshore wind turbine with 20MW capacity rating",
        "product_launch",
    ),
    (
        "Confluent Inc. releases Flink-native stream processing fully integrated with Apache Kafka",
        "product_launch",
    ),
    (
        "Mazda Motor Corporation debuts first battery electric SUV for global markets",
        "product_launch",
    ),
    (
        "PagerDuty Inc. launches AIOps platform with automated root cause analysis and remediation",
        "product_launch",
    ),
    (
        "Rolls-Royce debuts small modular nuclear reactor design approved by UK regulatory authority",
        "product_launch",
    ),
    (
        "Zscaler Inc. introduces Zero Trust SASE platform with integrated data loss prevention",
        "product_launch",
    ),
    (
        "Subaru Corporation reveals next-generation Solterra EV co-developed with Toyota",
        "product_launch",
    ),
    (
        "Nutanix Inc. launches GPT-in-a-Box enabling enterprises to deploy private LLM instances",
        "product_launch",
    ),
    (
        "Textron Aviation delivers first Cessna SkyCourier turboprop cargo aircraft to FedEx",
        "product_launch",
    ),
    (
        "Fortinet releases FortiGate 7000 series next-generation firewall for hyperscale data centers",
        "product_launch",
    ),
    (
        "Rivian unveils R3 compact crossover EV targeting the sub-$30,000 market segment",
        "product_launch",
    ),
    (
        "Splunk releases Observability Cloud 2.0 with AI-driven anomaly detection",
        "product_launch",
    ),
    (
        "Geely Automobile launches Zeekr 007 electric sedan with 800V silicon carbide architecture",
        "product_launch",
    ),
    (
        "Akamai Technologies introduces Guardicore microsegmentation platform for zero-trust networking",
        "product_launch",
    ),
    (
        "Leonardo SpA delivers first AW609 tiltrotor aircraft to launch operator Bristow Group",
        "product_launch",
    ),
    (
        "HubSpot Inc. launches Breeze AI across marketing, sales, and service hubs",
        "product_launch",
    ),
    (
        "Great Wall Motors debuts Tank 700 hybrid luxury off-road SUV for international markets",
        "product_launch",
    ),
    (
        "Veeva Systems releases Vault CRM with embedded AI for pharmaceutical sales teams",
        "product_launch",
    ),
    (
        "General Atomics unveils MQ-Next autonomous combat drone for US Air Force program",
        "product_launch",
    ),
    # ══════════════════════════════════════════════════════════
    # EARNINGS SURPRISE (50) — New companies, different metrics
    # ══════════════════════════════════════════════════════════
    (
        "Spotify Technology reports premium subscriber count of 246 million, exceeding analyst forecasts of 235 million",
        "earnings_surprise",
    ),
    (
        "Airbnb delivers Q4 gross booking value of $17.8 billion, surpassing consensus estimates of $16.5 billion",
        "earnings_surprise",
    ),
    (
        "Block Inc. posts adjusted EBITDA of $695 million, 25% above Wall Street projections",
        "earnings_surprise",
    ),
    (
        "Zoom Video Communications reports enterprise customer growth of 12%, reversing analyst expectations of decline",
        "earnings_surprise",
    ),
    (
        "DoorDash turns first-ever annual profit with Q4 adjusted EBITDA of $351 million, crushing estimates of $180 million",
        "earnings_surprise",
    ),
    (
        "Trade Desk reports Q4 revenue of $606 million, beating consensus of $571 million by 6.1%",
        "earnings_surprise",
    ),
    (
        "Roblox Corporation reports daily active users of 78 million, significantly above estimates of 72 million",
        "earnings_surprise",
    ),
    (
        "Datadog reports annual recurring revenue growth of 27%, above analyst consensus of 22%",
        "earnings_surprise",
    ),
    (
        "Robinhood Markets posts record quarterly revenue of $682 million, 40% above Street estimates",
        "earnings_surprise",
    ),
    (
        "Twilio Inc. reports non-GAAP operating income of $210 million, far exceeding estimates of $155 million",
        "earnings_surprise",
    ),
    (
        "Coupang Inc. delivers adjusted EBITDA of $385 million, double the consensus estimate of $192 million",
        "earnings_surprise",
    ),
    (
        "Roku Inc. reports platform revenue of $984 million, beating estimates of $932 million",
        "earnings_surprise",
    ),
    (
        "Cloudflare reports revenue growth acceleration to 32%, above analyst models projecting 28%",
        "earnings_surprise",
    ),
    (
        "Lucid Group reports Q4 deliveries of 3,200 vehicles, missing consensus of 4,100 units by 22%",
        "earnings_surprise",
    ),
    (
        "Atlassian Corporation reports cloud revenue growth of 31%, exceeding expectations of 26%",
        "earnings_surprise",
    ),
    (
        "Dropbox Inc. posts free cash flow margin of 38%, significantly above analyst estimates of 32%",
        "earnings_surprise",
    ),
    (
        "Etsy reports gross merchandise sales decline of 8%, worse than expected 4% decline",
        "earnings_surprise",
    ),
    (
        "MongoDB reports Atlas revenue growth of 35%, beating Street expectations of 29%",
        "earnings_surprise",
    ),
    (
        "Peloton Interactive reports connected fitness subscribers of 6.7 million, above estimates of 6.4 million",
        "earnings_surprise",
    ),
    (
        "Elastic NV reports cloud revenue growth of 29%, exceeding analyst consensus of 24%",
        "earnings_surprise",
    ),
    (
        "Affirm Holdings reports revenue of $591 million, beating consensus of $545 million by 8.4%",
        "earnings_surprise",
    ),
    (
        "Zillow Group reports premier agent revenue growth of 18%, above analyst estimates of 12%",
        "earnings_surprise",
    ),
    (
        "HubSpot reports Q4 subscription revenue of $618 million, exceeding estimates of $598 million",
        "earnings_surprise",
    ),
    (
        "Snap Inc. reports daily active users of 414 million, beating consensus of 406 million",
        "earnings_surprise",
    ),
    (
        "Confluent reports Q4 cloud revenue growth of 45%, above consensus estimate of 38%",
        "earnings_surprise",
    ),
    (
        "Lyft reports record adjusted EBITDA margin of 4.1%, exceeding analyst expectations of 2.8%",
        "earnings_surprise",
    ),
    (
        "Unity Technologies reports create solutions revenue decline of 15%, worse than forecast 8% decline",
        "earnings_surprise",
    ),
    (
        "Okta reports remaining performance obligations of $3.5 billion, above consensus of $3.2 billion",
        "earnings_surprise",
    ),
    (
        "AppLovin Corporation reports software platform revenue of $835 million, 35% above estimates",
        "earnings_surprise",
    ),
    (
        "Chewy Inc. reports net sales per active customer of $565, exceeding consensus of $538",
        "earnings_surprise",
    ),
    (
        "Fortinet reports product revenue growth of 22%, beating analyst estimates of 16%",
        "earnings_surprise",
    ),
    (
        "Fiverr International reports active buyers of 4.3 million, below consensus of 4.5 million",
        "earnings_surprise",
    ),
    (
        "Bill Holdings reports core revenue growth of 22%, above Street estimates of 17%",
        "earnings_surprise",
    ),
    (
        "SentinelOne reports annual recurring revenue of $662 million, beating estimates of $645 million",
        "earnings_surprise",
    ),
    (
        "Wayfair reports active customer count increase for first time in 8 quarters, surprising analysts",
        "earnings_surprise",
    ),
    (
        "Nutanix reports annual contract value billings of $920 million, exceeding consensus of $885 million",
        "earnings_surprise",
    ),
    (
        "Toast Inc. reports gross payment volume of $34 billion, above analyst estimates of $31 billion",
        "earnings_surprise",
    ),
    (
        "Fastly reports revenue of $138 million, slightly missing consensus estimate of $140 million",
        "earnings_surprise",
    ),
    (
        "Zscaler reports calculated billings of $620 million, beating consensus of $591 million",
        "earnings_surprise",
    ),
    (
        "Instacart reports adjusted EBITDA of $200 million in first post-IPO quarter, above estimates of $160 million",
        "earnings_surprise",
    ),
    (
        "Duolingo reports daily active users of 31 million, significantly beating consensus of 27 million",
        "earnings_surprise",
    ),
    (
        "PagerDuty reports paid customer count exceeding 15,200, above analyst estimates of 14,800",
        "earnings_surprise",
    ),
    (
        "Bumble reports paying users of 2.5 million, below consensus of 2.7 million",
        "earnings_surprise",
    ),
    (
        "HashiCorp reports remaining performance obligations growth of 40%, beating consensus of 32%",
        "earnings_surprise",
    ),
    (
        "Monday.com reports net dollar retention rate of 115%, above analyst expectations of 110%",
        "earnings_surprise",
    ),
    (
        "Veeva Systems reports subscription revenue of $570 million, exceeding consensus of $555 million",
        "earnings_surprise",
    ),
    (
        "Marqeta reports total processing volume of $63 billion, beating estimates of $58 billion",
        "earnings_surprise",
    ),
    (
        "Asana reports revenue growth of 18%, slightly above consensus of 16%",
        "earnings_surprise",
    ),
    (
        "GitLab reports DevSecOps platform revenue of $172 million, beating consensus of $163 million",
        "earnings_surprise",
    ),
    (
        "Lemonade Inc. reports in-force premium of $820 million, above analyst estimates of $790 million",
        "earnings_surprise",
    ),
    # ══════════════════════════════════════════════════════════
    # REGULATORY ACTION (50) — Different regulators, different actions
    # ══════════════════════════════════════════════════════════
    (
        "Brazilian securities regulator CVM suspends trading of Americanas SA shares pending fraud investigation",
        "regulatory_action",
    ),
    (
        "Hong Kong Monetary Authority fines HSBC $58 million for anti-money laundering compliance failures",
        "regulatory_action",
    ),
    (
        "U.S. Federal Energy Regulatory Commission blocks Sempra Energy natural gas export terminal permit",
        "regulatory_action",
    ),
    (
        "Italian antitrust authority fines Amazon €1.13 billion for abuse of dominant market position in logistics",
        "regulatory_action",
    ),
    (
        "Transport Canada grounds de Havilland Dash 8 fleet pending inspection of landing gear assemblies",
        "regulatory_action",
    ),
    (
        "European Banking Authority mandates stress testing for all banks with crypto asset exposure exceeding €100 million",
        "regulatory_action",
    ),
    (
        "New Zealand Commerce Commission blocks merger of supermarket chains Foodstuffs and Woolworths NZ",
        "regulatory_action",
    ),
    (
        "U.S. Nuclear Regulatory Commission denies license renewal for Entergy nuclear power station citing safety deficiencies",
        "regulatory_action",
    ),
    (
        "French data protection authority CNIL fines Criteo €40 million for targeted advertising consent violations",
        "regulatory_action",
    ),
    (
        "Mexican telecommunications regulator IFT orders America Movil to reduce interconnection rates by 30%",
        "regulatory_action",
    ),
    (
        "Swiss Competition Commission opens probe into UBS market practices following Credit Suisse acquisition",
        "regulatory_action",
    ),
    (
        "U.S. Consumer Product Safety Commission orders Peloton to recall 2.2 million exercise bikes",
        "regulatory_action",
    ),
    (
        "Korean Fair Trade Commission fines LG Electronics $340 million for colluding on washing machine prices",
        "regulatory_action",
    ),
    (
        "European Aviation Safety Agency mandates software update for all Pratt & Whitney geared turbofan engines",
        "regulatory_action",
    ),
    (
        "Philippine central bank imposes sanctions on Globe Telecom for insufficient fraud prevention measures",
        "regulatory_action",
    ),
    (
        "U.S. Fish and Wildlife Service blocks Freeport-McMoRan copper mine expansion citing endangered species",
        "regulatory_action",
    ),
    (
        "Dutch Authority for Financial Markets fines ING Group €30 million for inadequate transaction monitoring",
        "regulatory_action",
    ),
    (
        "Thai FDA bans Johnson & Johnson talc products from domestic market pending asbestos contamination review",
        "regulatory_action",
    ),
    (
        "Argentina's National Securities Commission halts IPO of Mercado Libre subsidiary citing disclosure deficiencies",
        "regulatory_action",
    ),
    (
        "UK Information Commissioner fines TikTok £12.7 million for misusing children's data without parental consent",
        "regulatory_action",
    ),
    (
        "Peruvian Ministry of Energy revokes Glencore mining concession after environmental damage assessment",
        "regulatory_action",
    ),
    (
        "Norwegian Financial Supervisory Authority orders DNB Bank to increase capital reserves by 15%",
        "regulatory_action",
    ),
    (
        "Canadian Competition Bureau challenges Rogers-Shaw Communications merger conditions as insufficient",
        "regulatory_action",
    ),
    (
        "Turkish Banking Regulation and Supervision Agency imposes restrictions on Garanti BBVA foreign currency lending",
        "regulatory_action",
    ),
    (
        "U.S. Office of the Comptroller of the Currency issues cease and desist order against Citibank for risk management failures",
        "regulatory_action",
    ),
    (
        "Colombian telecommunications authority orders Claro to divest mobile spectrum holdings in three regions",
        "regulatory_action",
    ),
    (
        "Malaysian Securities Commission charges Serba Dinamik executives with securities fraud",
        "regulatory_action",
    ),
    (
        "Greek energy regulator mandates Public Power Corporation to reduce electricity tariffs by 8% effective immediately",
        "regulatory_action",
    ),
    (
        "Israeli Antitrust Authority blocks Strauss Group acquisition of Tnuva dairy operations on competition grounds",
        "regulatory_action",
    ),
    (
        "Vietnamese Ministry of Information orders Meta to establish local data storage within 12 months",
        "regulatory_action",
    ),
    (
        "Czech National Bank places insurance subsidiary of Vienna Insurance Group under enhanced supervision",
        "regulatory_action",
    ),
    (
        "South African Reserve Bank imposes remedial action on Standard Bank for foreign exchange trading irregularities",
        "regulatory_action",
    ),
    (
        "Danish Medicines Agency suspends AstraZeneca blood clotting treatment pending safety review of adverse events",
        "regulatory_action",
    ),
    (
        "U.S. Department of Transportation fines Southwest Airlines $140 million for 2022 holiday meltdown failures",
        "regulatory_action",
    ),
    (
        "Polish antitrust authority UOKiK fines Allegro marketplace €25 million for preferencing own product listings",
        "regulatory_action",
    ),
    (
        "Bahrain Central Bank revokes license of Crypto.com exchange for regulatory non-compliance",
        "regulatory_action",
    ),
    (
        "Japanese Ministry of Economy orders Toshiba to strengthen corporate governance following accounting scandals",
        "regulatory_action",
    ),
    (
        "Egyptian Competition Authority blocks Emaar Misr acquisition of rival Palm Hills Developments",
        "regulatory_action",
    ),
    (
        "New South Wales Environmental Protection Authority prosecutes Santos Ltd for groundwater contamination",
        "regulatory_action",
    ),
    (
        "Chilean antitrust tribunal orders LATAM Airlines to divest 20% of domestic route slots",
        "regulatory_action",
    ),
    (
        "European Securities and Markets Authority investigates Wirecard auditor EY for professional negligence",
        "regulatory_action",
    ),
    (
        "Kenyan Communications Authority orders Safaricom to open M-Pesa platform to competitor access",
        "regulatory_action",
    ),
    (
        "Romanian National Bank orders BRD-Societe Generale to suspend dividend payments pending capital review",
        "regulatory_action",
    ),
    (
        "U.S. Mine Safety and Health Administration shuts down Foresight Energy coal operations after safety violations",
        "regulatory_action",
    ),
    (
        "Irish Competition and Consumer Protection Commission blocks Kerry Group acquisition of Ornua dairy cooperative",
        "regulatory_action",
    ),
    (
        "Singaporean Monetary Authority mandates all banks implement real-time fraud detection by end of fiscal year",
        "regulatory_action",
    ),
    (
        "Bangladesh Securities and Exchange Commission halts Grameenphone secondary offering citing pricing irregularities",
        "regulatory_action",
    ),
    (
        "Finnish Financial Supervisory Authority fines Nordea Bank €35 million for deficiencies in sanctions screening",
        "regulatory_action",
    ),
    (
        "UAE Securities and Commodities Authority suspends trading of Emaar Properties shares pending material disclosure",
        "regulatory_action",
    ),
    (
        "Portuguese competition authority fines Jerónimo Martins €35 million for supplier contract abuses",
        "regulatory_action",
    ),
    # ══════════════════════════════════════════════════════════
    # SUPPLY DISRUPTION (50) — Different causes, different industries
    # ══════════════════════════════════════════════════════════
    (
        "Severe hailstorm destroys 70% of solar panel inventory at Canadian Solar warehouse in Texas",
        "supply_disruption",
    ),
    (
        "Workers at SK Hynix Icheon DRAM facility walk off job over wage disputes halting HBM3 production",
        "supply_disruption",
    ),
    (
        "Maersk diverts 45 container ships from Strait of Hormuz following increased military tensions",
        "supply_disruption",
    ),
    (
        "Tornado damages Archer Daniels Midland grain processing facility in Decatur, Illinois disrupting corn ethanol supply",
        "supply_disruption",
    ),
    (
        "Software bug in Ericsson 5G base stations causes nationwide cellular outage in Australia lasting 14 hours",
        "supply_disruption",
    ),
    (
        "Wildfire forces evacuation and shutdown of Freeport-McMoRan Morenci copper mine in Arizona",
        "supply_disruption",
    ),
    (
        "Chemical spill at Dow Inc. Midland facility shuts down polyethylene production for estimated six weeks",
        "supply_disruption",
    ),
    (
        "Tropical storm floods Micron Technology Manassas Virginia fab causing estimated $400 million in damage",
        "supply_disruption",
    ),
    (
        "Labor strike at Nippon Steel Kimitsu works halts steel production supplying Japanese automakers",
        "supply_disruption",
    ),
    (
        "Power transformer explosion at Dangote Refinery in Nigeria delays first gasoline output by three months",
        "supply_disruption",
    ),
    (
        "Ice storm shuts down Wacker Chemie polysilicon plant in Tennessee reducing global solar-grade supply by 8%",
        "supply_disruption",
    ),
    (
        "Earthquake of magnitude 6.5 damages Hynix Cheongju NAND flash factory disrupting SSD supply chain",
        "supply_disruption",
    ),
    (
        "Port of Rotterdam halts operations for five days after crane collapse blocks primary shipping channel",
        "supply_disruption",
    ),
    (
        "Contaminated raw materials force Lonza Group to suspend biologics drug manufacturing in Switzerland",
        "supply_disruption",
    ),
    (
        "Pipeline rupture halts crude oil deliveries from Permian Basin affecting 500,000 barrels per day of capacity",
        "supply_disruption",
    ),
    (
        "Ransomware attack cripples Maersk booking systems stranding 10,000 containers at ports worldwide",
        "supply_disruption",
    ),
    (
        "Monsoon flooding in Bangladesh devastates garment factories supplying H&M and Zara for 8 weeks",
        "supply_disruption",
    ),
    (
        "Equipment malfunction at Air Liquide nitrogen plant disrupts semiconductor-grade gas supply in Europe",
        "supply_disruption",
    ),
    (
        "Massive landslide blocks rail access to BHP iron ore port facility in Western Australia",
        "supply_disruption",
    ),
    (
        "Fire at Solvay specialty chemicals plant in Belgium halts production of aerospace-grade composites",
        "supply_disruption",
    ),
    (
        "Union strike at FedEx sorting hub in Memphis disrupts 2 million packages daily for US overnight delivery",
        "supply_disruption",
    ),
    (
        "Volcanic ash cloud from Icelandic eruption forces closure of North Atlantic flight corridors for 72 hours",
        "supply_disruption",
    ),
    (
        "Dam failure floods Vale iron ore mining complex in Minas Gerais halting 10% of Brazilian output",
        "supply_disruption",
    ),
    (
        "Heat wave forces French nuclear power plants to reduce output by 30% due to cooling water temperature limits",
        "supply_disruption",
    ),
    (
        "Cyberattack on GPS navigation systems disrupts UPS delivery network across eastern United States",
        "supply_disruption",
    ),
    (
        "Explosion at Yara International ammonia plant in Norway reduces European fertilizer supply by 12%",
        "supply_disruption",
    ),
    (
        "Bridge collapse on Mississippi River near St. Louis blocks barge traffic carrying grain exports",
        "supply_disruption",
    ),
    (
        "Recall of defective Panasonic battery cells forces Tesla to halt Model 3 production for two weeks",
        "supply_disruption",
    ),
    (
        "Severe drought reduces hydroelectric output in Colombia causing rolling industrial power rationing",
        "supply_disruption",
    ),
    (
        "Workers at Glencore Cerrejon coal mine in Colombia begin indefinite strike over safety conditions",
        "supply_disruption",
    ),
    (
        "Data center cooling failure at Equinix Frankfurt facility causes outages for major European cloud customers",
        "supply_disruption",
    ),
    (
        "Frost damage destroys 40% of Brazilian arabica coffee crop sending futures to 10-year high",
        "supply_disruption",
    ),
    (
        "Gas leak forces emergency shutdown of LyondellBasell Houston petrochemical complex for three months",
        "supply_disruption",
    ),
    (
        "Earthquake damages Kobe Steel aluminum smelter in Japan disrupting supply to aerospace manufacturers",
        "supply_disruption",
    ),
    (
        "Rail blockade by Canadian indigenous communities halts potash shipments from Saskatchewan mines",
        "supply_disruption",
    ),
    (
        "Firmware defect in Bosch automotive ECU modules forces recall affecting 3 million vehicles across five brands",
        "supply_disruption",
    ),
    (
        "Tsunami warning triggers precautionary shutdown of Toyota and Subaru coastal assembly plants in Japan",
        "supply_disruption",
    ),
    (
        "Locust swarm devastates wheat harvest in East Africa reducing regional grain supply by 25%",
        "supply_disruption",
    ),
    (
        "Explosion at lithium processing facility in Chile temporarily removes 5% of global battery-grade lithium carbonate",
        "supply_disruption",
    ),
    (
        "Flooding at Samsung Display Asan factory disrupts OLED panel supply for smartphone manufacturers",
        "supply_disruption",
    ),
    (
        "Container ship collision in Singapore Strait blocks primary Asian shipping lane for 48 hours",
        "supply_disruption",
    ),
    (
        "Workers at Glencore zinc smelter in Australia strike over contract terms halting 8% of global refined zinc output",
        "supply_disruption",
    ),
    (
        "Power plant failure in South Texas causes cascading blackouts forcing closure of petrochemical facilities",
        "supply_disruption",
    ),
    (
        "Fungal blight destroys 30% of Indonesian palm oil harvest disrupting global edible oil supply",
        "supply_disruption",
    ),
    (
        "Software glitch in ASML extreme ultraviolet machines causes 2-week production delay at Samsung foundry",
        "supply_disruption",
    ),
    (
        "Drought conditions force water rationing at Foxconn Chennai iPhone assembly plant reducing output by 40%",
        "supply_disruption",
    ),
    (
        "Crane failure at Hyundai Heavy Industries shipyard delays delivery of six LNG tankers by nine months",
        "supply_disruption",
    ),
    (
        "Underground mine collapse at Codelco El Teniente copper operation in Chile traps equipment for weeks",
        "supply_disruption",
    ),
    (
        "Hurricane destroys 60% of Gulf Coast polyethylene production capacity affecting packaging supply globally",
        "supply_disruption",
    ),
    (
        "Fire at Denso Corporation ignition coil factory in Japan halts component supply to Honda and Toyota",
        "supply_disruption",
    ),
    # ══════════════════════════════════════════════════════════
    # MANAGEMENT CHANGE (50) — Different companies, different roles
    # ══════════════════════════════════════════════════════════
    (
        "Spotify co-founder Daniel Ek steps back from CEO role to focus on AI research initiative",
        "management_change",
    ),
    (
        "Airbnb co-founder Brian Chesky names Chief Product Officer as heir apparent in formal succession plan",
        "management_change",
    ),
    (
        "Unilever board dismisses CEO Alan Jope following failed bid for GlaxoSmithKline consumer unit",
        "management_change",
    ),
    (
        "DoorDash co-founder Tony Xu promotes COO Prabir Adarkar to co-CEO role",
        "management_change",
    ),
    (
        "LVMH patriarch Bernard Arnault names daughter Delphine as head of Dior succeeding longtime executive",
        "management_change",
    ),
    (
        "Barclays fires investment banking division head amid internal investigation into client dealings",
        "management_change",
    ),
    (
        "Roku founder Anthony Wood transitions from CEO to executive chairman promoting CFO as successor",
        "management_change",
    ),
    (
        "Tata Group chairman Natarajan Chandrasekaran announces retirement after two transformative terms",
        "management_change",
    ),
    (
        "Square co-founder Jack Dorsey departs Block Inc. board of directors entirely",
        "management_change",
    ),
    (
        "Alibaba Group names new CEO as Eddie Wu replaces Daniel Zhang following corporate restructuring",
        "management_change",
    ),
    (
        "BP board ousts CEO Bernard Looney over undisclosed personal relationships with colleagues",
        "management_change",
    ),
    (
        "WeWork fires CEO David Tolley as company files for Chapter 11 bankruptcy protection",
        "management_change",
    ),
    (
        "Huawei founder Ren Zhengfei names rotating chairman Xu Zhijun as permanent CEO",
        "management_change",
    ),
    (
        "Match Group CEO Bernard Kim resigns after failing to reverse Tinder subscriber declines",
        "management_change",
    ),
    (
        "Robinhood co-founder Vlad Tenev promotes Head of Product to president in leadership restructuring",
        "management_change",
    ),
    (
        "BHP Group CEO Mike Henry extends contract through 2030 ending speculation about departure",
        "management_change",
    ),
    (
        "Instacart CEO Fidji Simo announces departure six months after company IPO",
        "management_change",
    ),
    (
        "Lululemon Athletica board names internal candidate as CEO replacing Calvin McDonald",
        "management_change",
    ),
    (
        "Sony Group CEO Kenichiro Yoshida hands operational control to newly created COO position",
        "management_change",
    ),
    (
        "Peloton Interactive fires fourth CEO in three years amid continued subscriber losses",
        "management_change",
    ),
    (
        "Reliance Industries heir Akash Ambani formally takes over as chairman from father Mukesh",
        "management_change",
    ),
    (
        "Anheuser-Busch InBev CEO Michel Doukeris faces board pressure to resign following Bud Light controversy",
        "management_change",
    ),
    (
        "Beyond Meat CEO Ethan Brown terminated by board after company fails to reach profitability targets",
        "management_change",
    ),
    (
        "Singapore Airlines CEO Goh Choon Phong announces retirement after 15 years of leadership",
        "management_change",
    ),
    (
        "Coinbase president and COO Emilie Choi departs company to pursue CEO role at private AI startup",
        "management_change",
    ),
    (
        "Rakuten Group CEO Hiroshi Mikitani consolidates power by eliminating co-CEO structure",
        "management_change",
    ),
    (
        "Diageo board appoints first external CEO in two decades to lead spirits conglomerate",
        "management_change",
    ),
    (
        "GitLab co-founder Sid Sijbrandij steps down as CEO citing health reasons names CRO as successor",
        "management_change",
    ),
    (
        "Samsung Electronics vice chairman Jay Y. Lee formally assumes chairmanship of the conglomerate",
        "management_change",
    ),
    (
        "Canva co-founders promote longtime engineering VP to CTO role in leadership refresh",
        "management_change",
    ),
    (
        "Nissan Motor CEO Makoto Uchida resigns under pressure following alliance restructuring with Renault",
        "management_change",
    ),
    (
        "Palantir co-founder Joe Lonsdale departs board of directors to focus on venture investments",
        "management_change",
    ),
    (
        "Nestlé CEO Mark Schneider faces board review after organic growth falls below industry average",
        "management_change",
    ),
    (
        "Lyft co-founder Logan Green steps down from board after earlier transition from CEO role",
        "management_change",
    ),
    (
        "Wipro Ltd appoints new CEO from rival Infosys in surprise external hire",
        "management_change",
    ),
    (
        "Boeing promotes internal engineering executive to newly created Chief Safety Officer position",
        "management_change",
    ),
    (
        "Burberry Group fires CEO Jonathan Akeroyd after luxury sales decline sharply in Asia",
        "management_change",
    ),
    (
        "Ryanair CEO Michael O'Leary announces phased retirement over next three years naming deputy as successor",
        "management_change",
    ),
    (
        "Lucid Motors CEO Peter Rawlinson steps down amid production scaling challenges",
        "management_change",
    ),
    (
        "Zoom founder Eric Yuan transitions to executive chairman promoting president to CEO",
        "management_change",
    ),
    (
        "Credit Agricole names new head of corporate and investment banking from Deutsche Bank",
        "management_change",
    ),
    (
        "SoftBank Group CEO Masayoshi Son names former Goldman Sachs executive as Vision Fund successor",
        "management_change",
    ),
    (
        "Etsy CEO Josh Silverman announces departure after eight years leading marketplace transformation",
        "management_change",
    ),
    (
        "ThyssenKrupp board fires steel division chief following delayed hydrogen strategy milestones",
        "management_change",
    ),
    (
        "Grab Holdings co-founder Anthony Tan promotes CFO to co-CEO role as company scales profitability",
        "management_change",
    ),
    (
        "Under Armour founder Kevin Plank returns as CEO replacing Stephanie Linnartz after 10 months",
        "management_change",
    ),
    (
        "Baidu CEO Robin Li promotes AI Cloud division head to company president",
        "management_change",
    ),
    (
        "Snap Inc. co-founder Evan Spiegel restructures leadership eliminating Chief Business Officer role",
        "management_change",
    ),
    (
        "Flutter Entertainment appoints new FanDuel CEO to lead US sports betting division",
        "management_change",
    ),
    (
        "JD.com founder Richard Liu returns to active management after two-year hiatus",
        "management_change",
    ),
    # ══════════════════════════════════════════════════════════
    # MERGER & ACQUISITION (50) — Different deals
    # ══════════════════════════════════════════════════════════
    (
        "Danaher Corporation acquires Abcam plc for $5.7 billion expanding life science research reagents portfolio",
        "merger_acquisition",
    ),
    (
        "Brookfield Infrastructure agrees to acquire Triton International container leasing for $13.3 billion",
        "merger_acquisition",
    ),
    (
        "Emerson Electric divests climate technologies division to Blackstone in $14 billion carve-out",
        "merger_acquisition",
    ),
    (
        "Roper Technologies acquires Frontline Education for $3.7 billion in K-12 software market",
        "merger_acquisition",
    ),
    (
        "Advent International takes Anthology private in $4.4 billion higher education technology deal",
        "merger_acquisition",
    ),
    (
        "Fortive Corporation spins off precision technologies segment as independent publicly traded company",
        "merger_acquisition",
    ),
    (
        "GTCR acquires majority stake in Worldpay from FIS at $18.5 billion enterprise valuation",
        "merger_acquisition",
    ),
    (
        "Vistra Corp announces $7.4 billion acquisition of Energy Harbor expanding nuclear power portfolio",
        "merger_acquisition",
    ),
    (
        "Vista Equity Partners takes Duck Creek Technologies private in $2.6 billion insurance software deal",
        "merger_acquisition",
    ),
    (
        "Hess Midstream acquires Targa Resources gathering assets in Bakken shale for $1.8 billion",
        "merger_acquisition",
    ),
    (
        "Aptiv plc completes $4.3 billion acquisition of Wind River Systems for automotive software",
        "merger_acquisition",
    ),
    (
        "Warburg Pincus acquires Bausch + Lomb eye care business from Bausch Health for $8.7 billion",
        "merger_acquisition",
    ),
    (
        "Marvell Technology sells Inphi fiber optic division to II-VI Incorporated for $2.9 billion",
        "merger_acquisition",
    ),
    (
        "KKR acquires Cotiviti healthcare analytics from Veritas Capital in $14.5 billion leveraged buyout",
        "merger_acquisition",
    ),
    (
        "Equinix acquires MainOne data centers in West Africa for $320 million expanding emerging market footprint",
        "merger_acquisition",
    ),
    (
        "Air Products and Chemicals acquires Autothermal reforming technology from Topsoe for $1.2 billion",
        "merger_acquisition",
    ),
    (
        "Evercore agrees to acquire Greenhill & Co. advisory boutique for $550 million in all-stock deal",
        "merger_acquisition",
    ),
    (
        "Parker Hannifin completes $8.8 billion acquisition of Meggitt expanding aerospace components business",
        "merger_acquisition",
    ),
    (
        "Veritas Capital acquires Cotiviti healthcare analytics platform from Advent International for $9 billion",
        "merger_acquisition",
    ),
    (
        "Teck Resources spins off steelmaking coal division to focus on copper and zinc mining",
        "merger_acquisition",
    ),
    (
        "Apollo Global Management takes Arconic Corporation private in $5.2 billion aluminum manufacturing deal",
        "merger_acquisition",
    ),
    (
        "Northrop Grumman divests IT services division to Peraton for $3.4 billion",
        "merger_acquisition",
    ),
    (
        "SLB acquires ChampionX oilfield chemicals business for $7.8 billion in all-stock transaction",
        "merger_acquisition",
    ),
    (
        "Thoma Bravo takes ForgeRock private in $2.3 billion identity management software deal",
        "merger_acquisition",
    ),
    (
        "Xylem Inc. completes $7.5 billion acquisition of Evoqua Water Technologies",
        "merger_acquisition",
    ),
    (
        "Cintas Corporation acquires UniFirst Corporation in $4.1 billion uniform rental industry consolidation",
        "merger_acquisition",
    ),
    (
        "Carlyle Group acquires ManTech International for $4.2 billion in defense technology deal",
        "merger_acquisition",
    ),
    (
        "Suzano SA acquires Fibria Celulose creating world's largest eucalyptus pulp producer at $14.5 billion",
        "merger_acquisition",
    ),
    (
        "Aon plc abandons $30 billion merger with Willis Towers Watson after DOJ antitrust lawsuit",
        "merger_acquisition",
    ),
    (
        "Bain Capital takes Varsity Brands private in $4.75 billion school spirit and cheerleading deal",
        "merger_acquisition",
    ),
    (
        "Jacobs Solutions spins off CMS division merging it with Amentum in $7 billion government services deal",
        "merger_acquisition",
    ),
    (
        "RTX Corporation divests Forcepoint cybersecurity unit to TPG for $2.5 billion",
        "merger_acquisition",
    ),
    (
        "Canadian Pacific completes $31 billion acquisition of Kansas City Southern creating first US-Mexico-Canada railroad",
        "merger_acquisition",
    ),
    (
        "Honeywell acquires Carrier Global security division for $5.6 billion expanding building technologies",
        "merger_acquisition",
    ),
    (
        "Sycamore Partners acquires Kohl's department store chain for $8 billion in take-private deal",
        "merger_acquisition",
    ),
    (
        "Mitsubishi UFJ Financial Group acquires U.S. Bancorp western regional banking operations for $2.1 billion",
        "merger_acquisition",
    ),
    (
        "Assa Abloy divests residential security division to Spectrum Brands for $4.3 billion to satisfy regulators",
        "merger_acquisition",
    ),
    (
        "General Dynamics acquires CSRA government IT services in $9.7 billion defense technology consolidation",
        "merger_acquisition",
    ),
    (
        "Permira acquires Informatica in $6.5 billion take-private data management deal",
        "merger_acquisition",
    ),
    (
        "BorgWarner acquires Delphi Technologies in $3.3 billion automotive electrification components deal",
        "merger_acquisition",
    ),
    (
        "ICE subsidiary NYSE acquires Ellie Mae mortgage technology for $11 billion from Thoma Bravo",
        "merger_acquisition",
    ),
    (
        "Waste Management acquires Advanced Disposal Services for $4.6 billion in waste collection consolidation",
        "merger_acquisition",
    ),
    (
        "Verisk Analytics sells Wood Mackenzie energy research division to private equity consortium for $3.1 billion",
        "merger_acquisition",
    ),
    (
        "Becton Dickinson spins off diabetes care business Embecta as independent publicly traded company",
        "merger_acquisition",
    ),
    (
        "Siemens Healthineers acquires Varian Medical Systems for $16.4 billion in oncology technology deal",
        "merger_acquisition",
    ),
    (
        "Elliott Management takes Hub International private in $7.5 billion insurance brokerage deal",
        "merger_acquisition",
    ),
    (
        "Teledyne Technologies acquires FLIR Systems in $8 billion defense imaging and sensing consolidation",
        "merger_acquisition",
    ),
    (
        "PTC Inc. acquires ServiceMax field service management for $1.5 billion from Silver Lake",
        "merger_acquisition",
    ),
    (
        "Fresenius Medical Care divests vascular access business to Medline Industries for $3.2 billion",
        "merger_acquisition",
    ),
    (
        "Brookfield Renewable acquires Scout Clean Energy wind and solar portfolio for $2.8 billion",
        "merger_acquisition",
    ),
    # ══════════════════════════════════════════════════════════
    # PRICING CHANGE (50) — Different industries, new scenarios
    # ══════════════════════════════════════════════════════════
    (
        "Spotify raises family plan pricing by $3 to $19.99 per month across 50 markets globally",
        "pricing_change",
    ),
    (
        "Singapore Airlines reduces business class fares by 20% on Southeast Asian routes amid competition",
        "pricing_change",
    ),
    (
        "Peloton slashes Bike+ price by $500 to $1,995 in strategy shift toward hardware accessibility",
        "pricing_change",
    ),
    (
        "UPS raises ground shipping rates by average of 5.9% effective January for all commercial customers",
        "pricing_change",
    ),
    (
        "Hulu increases ad-supported plan price by $2 to $9.99 per month for US subscribers",
        "pricing_change",
    ),
    (
        "CATL reduces lithium iron phosphate battery cell prices by 25% to win contracts from BYD and Tesla",
        "pricing_change",
    ),
    (
        "Lululemon raises average legging price by $10 to $128 citing premium fabric costs",
        "pricing_change",
    ),
    (
        "AstraZeneca cuts Farxiga diabetes drug price by 40% ahead of Medicare negotiation deadline",
        "pricing_change",
    ),
    (
        "DirecTV raises monthly subscription by $7 to $89.99 as part of post-AT&T pricing strategy",
        "pricing_change",
    ),
    (
        "ChargePoint reduces commercial EV charging rates by 15% to compete with Tesla Supercharger network",
        "pricing_change",
    ),
    (
        "Chipotle Mexican Grill raises average menu prices by 8% citing labor and avocado cost inflation",
        "pricing_change",
    ),
    (
        "Snowflake introduces consumption-based pricing tier with 30% discount for committed annual spend",
        "pricing_change",
    ),
    (
        "Anheuser-Busch InBev reduces Bud Light pricing by 12% in key US markets to recover market share",
        "pricing_change",
    ),
    (
        "Hertz slashes electric vehicle rental rates by 35% after demand shortfall for EV fleet",
        "pricing_change",
    ),
    (
        "X (formerly Twitter) raises premium subscription to $16 per month from $8 for verified accounts",
        "pricing_change",
    ),
    (
        "Stellantis cuts Jeep Grand Cherokee pricing by $4,000 amid inventory buildup at dealerships",
        "pricing_change",
    ),
    (
        "Ryanair offers 20% fare reduction on 500 European routes during winter demand trough",
        "pricing_change",
    ),
    (
        "Novo Nordisk raises Ozempic list price by 3.5% in latest semi-annual pricing adjustment",
        "pricing_change",
    ),
    (
        "YouTube Premium raises monthly price by $2 to $15.99 for individual subscribers globally",
        "pricing_change",
    ),
    (
        "De Beers Group cuts rough diamond prices by 15% following weakening demand in Chinese jewelry market",
        "pricing_change",
    ),
    (
        "Kroger implements price reductions on 3,000 store brand items to counter Walmart competitive pressure",
        "pricing_change",
    ),
    (
        "Databricks reduces serverless compute pricing by 40% challenging Snowflake on cost efficiency",
        "pricing_change",
    ),
    (
        "Nike reduces direct-to-consumer pricing by 25% on clearance inventory amid channel strategy reset",
        "pricing_change",
    ),
    (
        "FedEx raises fuel surcharge rate by 150 basis points for ground and express shipments",
        "pricing_change",
    ),
    (
        "Zillow raises Zillow Premier Agent advertising rates by 18% in competitive housing markets",
        "pricing_change",
    ),
    (
        "Norwegian Cruise Line raises average ticket prices by 12% reflecting strong luxury travel demand",
        "pricing_change",
    ),
    (
        "Carvana reduces used vehicle markups by $800 per unit to accelerate inventory turnover",
        "pricing_change",
    ),
    (
        "Atlassian raises Cloud Premium pricing by 15% for all customers with more than 100 seats",
        "pricing_change",
    ),
    (
        "Tyson Foods announces 6% price increase on chicken products citing elevated feed grain costs",
        "pricing_change",
    ),
    (
        "Rivian offers $5,000 price reduction on R1T truck through end-of-year promotional event",
        "pricing_change",
    ),
    (
        "Match Group reduces Tinder Plus subscription to $9.99 from $14.99 to attract younger subscribers",
        "pricing_change",
    ),
    (
        "Shell increases UK forecourt diesel margins by 3 pence per liter above wholesale cost",
        "pricing_change",
    ),
    (
        "Datadog introduces new commitment tier with 20% discount for three-year enterprise agreements",
        "pricing_change",
    ),
    (
        "Keurig Dr Pepper raises K-Cup coffee pod prices by 8% citing premium arabica bean costs",
        "pricing_change",
    ),
    (
        "Puma AG cuts footwear prices by 15% in North American market to compete with Nike clearance sales",
        "pricing_change",
    ),
    (
        "Microsoft raises Xbox Game Pass Ultimate subscription by $3 to $19.99 per month",
        "pricing_change",
    ),
    (
        "Constellation Brands raises Modelo beer prices by 4% following record demand in US Hispanic market",
        "pricing_change",
    ),
    (
        "Cloudflare introduces free tier for Workers AI eliminating per-inference pricing for small developers",
        "pricing_change",
    ),
    (
        "General Mills increases Cheerios pricing by 7% after absorbing transportation cost inflation for two quarters",
        "pricing_change",
    ),
    (
        "Lyft reduces ride prices by 12% in 10 major markets undercutting Uber surge pricing",
        "pricing_change",
    ),
    (
        "Booking.com raises merchant commission rates by 200 basis points for non-preferred hotel partners",
        "pricing_change",
    ),
    (
        "Tata Motors raises Jaguar Land Rover pricing by average of £2,500 across all models",
        "pricing_change",
    ),
    (
        "SolarEdge Technologies cuts inverter prices by 20% responding to oversupply in European solar market",
        "pricing_change",
    ),
    (
        "Etsy raises seller transaction fee from 6.5% to 7.5% to fund advertising and payment improvements",
        "pricing_change",
    ),
    (
        "American Airlines eliminates change fees on all domestic fare classes in permanent policy shift",
        "pricing_change",
    ),
    (
        "Philip Morris International raises IQOS heated tobacco device pricing by 10% in Japan",
        "pricing_change",
    ),
    (
        "Epic Games reduces Unreal Engine royalty rate from 5% to 3.5% for games earning over $1 million",
        "pricing_change",
    ),
    (
        "Nestlé implements 5.5% average price increase across packaged food brands in European markets",
        "pricing_change",
    ),
    (
        "Volkswagen cuts ID.4 electric SUV pricing by €5,000 in Germany to match Chinese competitor pricing",
        "pricing_change",
    ),
    (
        "Toast Inc. raises payment processing fee by 15 basis points for restaurant clients",
        "pricing_change",
    ),
    # ══════════════════════════════════════════════════════════
    # TECH BREAKTHROUGH (50) — Different research, new discoveries
    # ══════════════════════════════════════════════════════════
    (
        "Researchers at Caltech achieve stable nuclear fusion reaction sustaining plasma for 300 seconds",
        "tech_breakthrough",
    ),
    (
        "ETH Zurich develops biodegradable microchip that dissolves in soil within 60 days after use",
        "tech_breakthrough",
    ),
    (
        "Chinese Academy of Sciences creates quantum processor with 1,180 qubits achieving quantum supremacy milestone",
        "tech_breakthrough",
    ),
    (
        "Max Planck Institute develops room-temperature quantum memory maintaining coherence for 100 milliseconds",
        "tech_breakthrough",
    ),
    (
        "Johns Hopkins researchers demonstrate CRISPR technique repairing hereditary blindness in human clinical trial",
        "tech_breakthrough",
    ),
    (
        "Tokyo University engineers create artificial photosynthesis system converting CO2 to fuel at 22% efficiency",
        "tech_breakthrough",
    ),
    (
        "Tsinghua University AI lab develops language model achieving 95% accuracy on graduate-level medical exams",
        "tech_breakthrough",
    ),
    (
        "Stanford researchers create flexible solar cell achieving 25% efficiency on curved surfaces",
        "tech_breakthrough",
    ),
    (
        "Oxford researchers develop universal flu vaccine showing 90% protection across all influenza strains",
        "tech_breakthrough",
    ),
    (
        "KAIST develops neuromorphic chip processing visual data 1,000 times more efficiently than conventional GPU",
        "tech_breakthrough",
    ),
    (
        "MIT engineers achieve wireless power transfer at 98% efficiency over 10-meter distance",
        "tech_breakthrough",
    ),
    (
        "Riken Institute creates AI system predicting earthquake locations with 85% accuracy 48 hours in advance",
        "tech_breakthrough",
    ),
    (
        "Cambridge researchers demonstrate carbon nanotube transistor operating at 1 terahertz frequency",
        "tech_breakthrough",
    ),
    (
        "Weizmann Institute develops DNA-based computer solving complex optimization problems in living cells",
        "tech_breakthrough",
    ),
    (
        "EPFL engineers create self-healing concrete using bacteria that activates upon crack formation",
        "tech_breakthrough",
    ),
    (
        "Seoul National University develops brain organoid that spontaneously generates electrical activity resembling consciousness",
        "tech_breakthrough",
    ),
    (
        "Caltech JPL demonstrates laser communication system transmitting data from Mars at 100 Mbps",
        "tech_breakthrough",
    ),
    (
        "UC Berkeley engineers achieve direct lithium extraction from seawater at commercially viable costs",
        "tech_breakthrough",
    ),
    (
        "National Renewable Energy Laboratory creates perovskite-silicon tandem solar cell achieving 33.9% efficiency",
        "tech_breakthrough",
    ),
    (
        "Imperial College London develops nanoscale robot capable of performing surgery on individual cells",
        "tech_breakthrough",
    ),
    (
        "CERN announces discovery of new subatomic particle confirming predictions of supersymmetry theory",
        "tech_breakthrough",
    ),
    (
        "Fraunhofer Institute creates 3D-printed organ scaffold enabling lab-grown human kidney transplant",
        "tech_breakthrough",
    ),
    (
        "Australian National University develops quantum radar detecting stealth aircraft at 200 kilometer range",
        "tech_breakthrough",
    ),
    (
        "Shanghai Jiao Tong University AI system designs novel antibiotics effective against drug-resistant TB",
        "tech_breakthrough",
    ),
    (
        "Georgia Tech researchers achieve room-temperature superconducting wire carrying industrial current loads",
        "tech_breakthrough",
    ),
    (
        "Kyoto University develops cultured meat production method reducing cost to $5 per kilogram",
        "tech_breakthrough",
    ),
    (
        "Los Alamos National Laboratory demonstrates portable nuclear fusion device generating 50 kilowatts",
        "tech_breakthrough",
    ),
    (
        "Hebrew University researchers create programmable matter that self-assembles into arbitrary 3D structures",
        "tech_breakthrough",
    ),
    (
        "Carnegie Mellon develops humanoid robot learning complex tasks from single video demonstration",
        "tech_breakthrough",
    ),
    (
        "NTT Research achieves photonic quantum computing with 10,000 entangled optical modes",
        "tech_breakthrough",
    ),
    (
        "University of Michigan engineers create lithium-sulfur battery achieving 600 Wh/kg energy density",
        "tech_breakthrough",
    ),
    (
        "Max Planck researchers develop molecular machine converting atmospheric nitrogen to ammonia at room temperature",
        "tech_breakthrough",
    ),
    (
        "Chinese researchers achieve satellite-to-ground quantum key distribution spanning 4,600 kilometers",
        "tech_breakthrough",
    ),
    (
        "Technical University of Munich develops AI system reading ancient undeciphered Minoan Linear A script",
        "tech_breakthrough",
    ),
    (
        "Oak Ridge National Laboratory creates metamaterial rendering objects invisible to radar across full spectrum",
        "tech_breakthrough",
    ),
    (
        "Swiss Federal Institute develops artificial muscle fiber 100 times stronger than human tissue",
        "tech_breakthrough",
    ),
    (
        "University of Tokyo researchers achieve controlled teleportation of quantum information between distant atoms",
        "tech_breakthrough",
    ),
    (
        "Scripps Research Institute discovers enzyme capable of breaking down all forms of PFAS forever chemicals",
        "tech_breakthrough",
    ),
    (
        "Beijing Institute of Technology demonstrates solid-state lidar with 2-kilometer range at $50 production cost",
        "tech_breakthrough",
    ),
    (
        "Lawrence Livermore achieves ignition with net energy gain exceeding 3x in fusion experiment",
        "tech_breakthrough",
    ),
    (
        "University of Oxford develops AI diagnostic tool detecting pancreatic cancer 18 months before clinical symptoms",
        "tech_breakthrough",
    ),
    (
        "DARPA-funded project creates biological computer using human neurons solving problems faster than silicon",
        "tech_breakthrough",
    ),
    (
        "Karlsruhe Institute develops direct air capture membrane filtering CO2 at industrial scale with 95% efficiency",
        "tech_breakthrough",
    ),
    (
        "IIT Bombay researchers create quantum dot solar concentrator achieving 50% efficiency for building windows",
        "tech_breakthrough",
    ),
    (
        "Princeton Plasma Physics Laboratory sustains fusion plasma at 200 million degrees for 1,000 seconds",
        "tech_breakthrough",
    ),
    (
        "ETH Zurich develops general-purpose quantum error correction achieving fault tolerance below threshold",
        "tech_breakthrough",
    ),
    (
        "University of Washington creates synthetic biology platform designing novel proteins for targeted cancer therapy",
        "tech_breakthrough",
    ),
    (
        "Chinese Academy of Sciences develops space-based solar power demonstrator beaming energy to Earth",
        "tech_breakthrough",
    ),
    (
        "KAUST researchers create desalination membrane producing freshwater at half the energy cost of reverse osmosis",
        "tech_breakthrough",
    ),
    (
        "Sandia National Laboratories achieves exascale computing milestone solving climate models in real-time",
        "tech_breakthrough",
    ),
    # ══════════════════════════════════════════════════════════
    # PARTNERSHIP (50) — Different alliances
    # ══════════════════════════════════════════════════════════
    (
        "Spotify and FC Barcelona sign 10-year naming rights deal for Camp Nou stadium valued at €400 million",
        "partnership",
    ),
    (
        "Airbus and Rolls-Royce form joint venture for hydrogen-powered aircraft engine development",
        "partnership",
    ),
    (
        "DoorDash and Albertsons announce exclusive grocery delivery partnership across 2,000 US stores",
        "partnership",
    ),
    (
        "Block Inc. and Afterpay integrate buy-now-pay-later into Cash App through strategic product partnership",
        "partnership",
    ),
    (
        "Hyundai Motor and Boston Dynamics establish robotics joint venture for warehouse automation solutions",
        "partnership",
    ),
    (
        "Tata Group and Airbus sign agreement to manufacture C295 military transport aircraft in India",
        "partnership",
    ),
    (
        "Roblox and Sony Music sign multi-year deal bringing entire artist catalog to virtual concert platform",
        "partnership",
    ),
    (
        "Grab Holdings and Singtel form digital banking joint venture for Southeast Asian consumer lending",
        "partnership",
    ),
    (
        "Stellantis and Samsung SDI expand battery cell joint venture with second US factory investment",
        "partnership",
    ),
    (
        "Cloudflare and CrowdStrike announce integration partnership for unified edge-to-endpoint security",
        "partnership",
    ),
    (
        "Lululemon and Peloton establish exclusive co-branded athletic apparel line",
        "partnership",
    ),
    (
        "Barclays and Stripe form payment processing partnership for UK and European merchant services",
        "partnership",
    ),
    (
        "Volvo Cars and Luminar Technologies sign production agreement for lidar integration across all models",
        "partnership",
    ),
    (
        "Alibaba Cloud and McLaren Racing extend Formula 1 technology partnership for race strategy optimization",
        "partnership",
    ),
    (
        "Bayer and Ginkgo Bioworks sign $2 billion collaboration for engineered nitrogen-fixing crop microbes",
        "partnership",
    ),
    (
        "Databricks and Anthropic partner to integrate Claude AI models natively within Lakehouse platform",
        "partnership",
    ),
    (
        "Emirates and Etihad Airways form codeshare alliance connecting Abu Dhabi and Dubai hub networks",
        "partnership",
    ),
    (
        "Roku and Shopify integrate shoppable ads enabling direct purchase from streaming TV content",
        "partnership",
    ),
    (
        "Rolls-Royce and Fortescue Metals sign agreement for ammonia-fueled marine engine development",
        "partnership",
    ),
    (
        "MongoDB and Google Cloud expand partnership for managed database services across all GCP regions",
        "partnership",
    ),
    (
        "Anheuser-Busch and BYD sign fleet electrification agreement converting 5,000 delivery trucks",
        "partnership",
    ),
    (
        "Elastic and Amazon Web Services deepen partnership integrating Elasticsearch natively with AWS services",
        "partnership",
    ),
    (
        "Maersk and Mediterranean Shipping Company dissolve 2M vessel-sharing alliance after 10 years",
        "partnership",
    ),
    (
        "Unity Technologies and Mercedes-Benz partner on real-time 3D digital cockpit rendering platform",
        "partnership",
    ),
    (
        "Novartis and Microsoft form 5-year AI drug discovery partnership leveraging Azure quantum computing",
        "partnership",
    ),
    (
        "Okta and Zscaler announce integrated zero-trust architecture partnership for enterprise security",
        "partnership",
    ),
    (
        "Denso Corporation and Qualcomm collaborate on next-generation automotive cockpit semiconductor platform",
        "partnership",
    ),
    (
        "Shopify and YouTube expand commerce integration enabling product sales during live streams",
        "partnership",
    ),
    (
        "Total Energies and Adani Green sign joint venture for 25GW renewable energy development in India",
        "partnership",
    ),
    (
        "Twilio and OpenAI partner to embed GPT-powered conversational AI across communications platform",
        "partnership",
    ),
    (
        "Suzuki Motor and SkyDrive sign agreement for joint development of flying car for Japanese market",
        "partnership",
    ),
    (
        "Fortinet and Siemens partner on operational technology cybersecurity for industrial manufacturing",
        "partnership",
    ),
    (
        "Nissan and Renault finalize restructured alliance with joint EV platform development agreement",
        "partnership",
    ),
    (
        "HubSpot and Canva integrate design tools natively within marketing content creation workflows",
        "partnership",
    ),
    (
        "Vale SA and H2 Green Steel sign long-term iron ore supply agreement for fossil-free steelmaking",
        "partnership",
    ),
    (
        "Confluent and Databricks announce interoperability partnership for real-time data streaming into lakehouses",
        "partnership",
    ),
    (
        "Mahindra Group and Volkswagen sign platform-sharing agreement for affordable electric vehicles in India",
        "partnership",
    ),
    (
        "SentinelOne and Wiz form cloud security partnership integrating runtime protection with posture management",
        "partnership",
    ),
    (
        "Tata Consultancy and Google Cloud extend partnership for enterprise AI transformation across banking sector",
        "partnership",
    ),
    (
        "Embraer and BAE Systems sign co-development agreement for next-generation light attack aircraft",
        "partnership",
    ),
    (
        "Atlassian and Slack deepen integration partnership enabling Jira project management within Slack channels",
        "partnership",
    ),
    (
        "Santos Ltd and Asian Renewable Energy Hub form joint venture for green hydrogen export from Australia",
        "partnership",
    ),
    (
        "PagerDuty and ServiceNow expand bi-directional integration for enterprise incident management",
        "partnership",
    ),
    (
        "Infosys and Deutsche Bank extend multi-billion dollar IT services partnership for digital transformation",
        "partnership",
    ),
    (
        "Caterpillar and Newmont Mining sign autonomous haul truck deployment agreement for Nevada gold operations",
        "partnership",
    ),
    (
        "Zoom and Anthropic integrate Claude AI assistant for meeting summarization and action item tracking",
        "partnership",
    ),
    (
        "Petrobras and Equinor sign agreement for joint deepwater oil exploration in Santos Basin offshore Brazil",
        "partnership",
    ),
    (
        "Nutanix and Red Hat form hybrid cloud partnership for OpenShift deployment on hyperconverged infrastructure",
        "partnership",
    ),
    (
        "LATAM Airlines and Delta Air Lines launch joint venture covering all routes between US and South America",
        "partnership",
    ),
    (
        "Veeva and Salesforce resolve litigation with new data migration partnership agreement for life sciences",
        "partnership",
    ),
    # ══════════════════════════════════════════════════════════
    # GEOPOLITICAL (50) — Different conflicts, different policies
    # ══════════════════════════════════════════════════════════
    (
        "Thailand and Cambodia maritime border dispute escalates threatening offshore gas development projects",
        "geopolitical",
    ),
    (
        "Bolivia nationalizes lithium mining operations expelling foreign companies from Uyuni salt flats",
        "geopolitical",
    ),
    (
        "US Treasury places Venezuelan state oil company PDVSA back on sanctions list after election dispute",
        "geopolitical",
    ),
    (
        "Morocco and Algeria sever diplomatic relations disrupting gas pipeline flows to Spain and Portugal",
        "geopolitical",
    ),
    (
        "South Africa introduces local content requirements mandating 60% domestic sourcing for renewable energy projects",
        "geopolitical",
    ),
    (
        "North Korea conducts nuclear test triggering emergency UN Security Council session and expanded sanctions",
        "geopolitical",
    ),
    (
        "Ecuador declares force majeure on oil exports after nationwide indigenous protests block pipeline access",
        "geopolitical",
    ),
    (
        "EU imposes carbon tariff on steel imports from Turkey and India under expanded CBAM mechanism",
        "geopolitical",
    ),
    (
        "Pakistan and India border skirmish disrupts cross-border trade in Kashmir region",
        "geopolitical",
    ),
    (
        "Chile's government proposes constitutional amendment nationalizing all copper and lithium mining assets",
        "geopolitical",
    ),
    (
        "US imposes 200% anti-dumping tariff on Chinese steel pipe imports following trade commission ruling",
        "geopolitical",
    ),
    (
        "Israel and Saudi Arabia announce diplomatic normalization deal reshaping Middle East trade corridors",
        "geopolitical",
    ),
    (
        "Peru declares state of emergency in mining regions as anti-extraction protests blockade copper shipments",
        "geopolitical",
    ),
    (
        "European Parliament votes to ban all Russian liquefied natural gas imports effective 2027",
        "geopolitical",
    ),
    (
        "Philippines revokes Chinese telecom Dito license over national security concerns",
        "geopolitical",
    ),
    (
        "Brazil and Argentina announce bilateral currency swap agreement reducing dollar dependency in trade",
        "geopolitical",
    ),
    (
        "UK imposes emergency tariffs on Chinese electric vehicle battery imports citing national security",
        "geopolitical",
    ),
    (
        "Kurdish militant attacks damage Iraq-Turkey crude oil pipeline halting 450,000 barrels daily of exports",
        "geopolitical",
    ),
    (
        "India restricts laptop imports from China requiring government licenses for all IT hardware",
        "geopolitical",
    ),
    (
        "Poland deploys military to Belarus border amid migrant crisis straining EU eastern frontier",
        "geopolitical",
    ),
    (
        "Mexico passes decree requiring 51% state ownership of all lithium extraction operations",
        "geopolitical",
    ),
    (
        "Greek and Turkish naval vessels clash near disputed Aegean Sea gas exploration zones",
        "geopolitical",
    ),
    (
        "Vietnam imposes retaliatory tariffs on US agricultural products after WTO ruling on fisheries subsidy",
        "geopolitical",
    ),
    (
        "Russia and China announce joint development of alternative to SWIFT payment network",
        "geopolitical",
    ),
    (
        "Colombia suspends coal exports to Israel citing humanitarian concerns over Gaza conflict",
        "geopolitical",
    ),
    (
        "South Korean government intervenes to prevent hostile takeover of semiconductor firm by Chinese-linked entity",
        "geopolitical",
    ),
    (
        "Guyana-Venezuela territorial dispute over Essequibo region threatens Exxon offshore oil operations",
        "geopolitical",
    ),
    (
        "European Commission launches anti-subsidy investigation into Chinese battery manufacturers operating in Hungary",
        "geopolitical",
    ),
    (
        "Malaysia imposes export ban on rare earth minerals pending development of domestic processing capacity",
        "geopolitical",
    ),
    (
        "US-Taiwan trade agreement grants semiconductor equipment exports special fast-track approval status",
        "geopolitical",
    ),
    (
        "Nigeria and Chad border closure disrupts overland trade routes affecting West African commodity flows",
        "geopolitical",
    ),
    (
        "Japan introduces foreign investment screening for semiconductor and quantum computing companies",
        "geopolitical",
    ),
    (
        "Myanmar junta seizes assets of Thai energy company PTT following border dispute escalation",
        "geopolitical",
    ),
    (
        "Costa Rica and Nicaragua dispute over San Juan River navigation rights threatens canal development plans",
        "geopolitical",
    ),
    (
        "Australia bans Chinese company from purchasing Northern Territory rare earth mine on security grounds",
        "geopolitical",
    ),
    (
        "BRICS nations formally launch alternative commodity pricing exchange denominated in local currencies",
        "geopolitical",
    ),
    (
        "US restricts export of advanced biotechnology tools to Chinese military-linked research institutions",
        "geopolitical",
    ),
    (
        "Sri Lanka defaults on Chinese debt-for-port agreement triggering renegotiation of Hambantota port lease",
        "geopolitical",
    ),
    (
        "Ghana and Ivory Coast cocoa cartel imposes $400 per ton living income differential on global chocolate buyers",
        "geopolitical",
    ),
    (
        "Taiwan Semiconductor Security Act expanded to restrict chip engineers from working in mainland China permanently",
        "geopolitical",
    ),
    (
        "Somali piracy resurgence in Indian Ocean forces shipping insurers to reinstate war risk premiums",
        "geopolitical",
    ),
    (
        "Kazakhstan nationalizes uranium mining concessions from Russian Rosatom subsidiary",
        "geopolitical",
    ),
    (
        "EU fast-tracks Ukraine grain import restrictions after Eastern European farmer protests",
        "geopolitical",
    ),
    (
        "Venezuela and Guyana tensions escalate as Venezuelan navy intercepts Exxon survey vessel offshore",
        "geopolitical",
    ),
    (
        "US Senate passes bill requiring federal pension fund divestment from all Chinese military-linked companies",
        "geopolitical",
    ),
    (
        "Congo government suspends cobalt exports for 90 days to force renegotiation of Chinese mining contracts",
        "geopolitical",
    ),
    (
        "Norway sovereign wealth fund divests from all companies producing cluster munitions and nuclear weapons",
        "geopolitical",
    ),
    (
        "Greenland independence referendum triggers dispute with Denmark over rare earth mineral rights",
        "geopolitical",
    ),
    (
        "Ethiopia-Egypt tensions rise over Nile water rights as Grand Renaissance Dam reaches full capacity",
        "geopolitical",
    ),
    (
        "ASEAN nations impose collective tariff on non-recycled plastic imports from developed countries",
        "geopolitical",
    ),
]

# Validate
assert len(HOLDOUT_EVENT_TESTS) == 500, f"Expected 500, got {len(HOLDOUT_EVENT_TESTS)}"
_counts = {}
for _, label in HOLDOUT_EVENT_TESTS:
    _counts[label] = _counts.get(label, 0) + 1
for label, count in sorted(_counts.items()):
    assert count == 50, f"Expected 50 for {label}, got {count}"
