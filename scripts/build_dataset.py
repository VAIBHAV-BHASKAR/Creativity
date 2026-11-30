#!/usr/bin/env python3
"""
build_dataset.py — Dataset Construction Pipeline for CreativeTransferBench

Sources real-world scenarios from external, citable data and uses Gemini
to generate well-structured benchmark items following the project schema.

Strategy (following reference papers):
  - CreativityPrism: aggregate existing data + LLM-generate items
  - Creativity Benchmark: domain-expert curation with real entities
  - NeoCoder: source from external platforms (Codeforces)

Our approach: gather real-world facts from citable sources, then use LLM
to draft structurally valid benchmark items. All items must cite their
source material.

Usage:
  python scripts/build_dataset.py --task 1 --domain energy_grid_management
  python scripts/build_dataset.py --task all --domain all
  python scripts/build_dataset.py --task 1 --domain all --dry-run
"""

import argparse
import json
import os
import sys
import time
import re
from pathlib import Path
from datetime import datetime

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

# ── External Source Material ───────────────────────────────────────────────
# Each domain has curated, citable source material for constructing items.
# Sources: government reports, academic papers, news, WHO/USDOT/NCES data.

DOMAIN_SOURCES = {
    # ── NEW DOMAINS ──────────────────────────────────────────────────────

    "energy_grid_management": {
        "display_name": "Energy Grid Management",
        "scenarios": [
            {
                "item_id": "energy_001",
                "title": "California Duck Curve and Renewable Integration",
                "source_facts": [
                    "CAISO (California Independent System Operator) documented the 'duck curve' — net load (total load minus wind/solar) drops sharply midday as solar peaks, then ramps steeply 3-hour window as sun sets and demand peaks (CAISO 2016 report).",
                    "On March 11, 2022, CAISO curtailed over 2,400 MW of solar because midday supply exceeded demand (CAISO renewables curtailment data).",
                    "California grid operators must ramp natural gas plants by ~13,000 MW in 3 hours (5 PM - 8 PM) to compensate for solar decline — the steepest ramp rate in US grid history (EIA 2023).",
                    "Battery storage in California grew from 250 MW (2019) to over 5,800 MW (2023), partially mitigating the duck curve (CEC data).",
                    "CAISO's wholesale electricity prices can swing from negative during midday solar surplus to $1,000+/MWh during evening peaks (CAISO OASIS data).",
                    "Grid frequency must be maintained at 60 Hz ± 0.05 Hz; deviations trigger automatic load shedding (NERC standards)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "The steep evening ramp requires fast-ramping natural gas plants to compensate for solar decline, creating a direct temporal mismatch between renewable generation and peak demand.",
                        "evidence_indices": [0, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "coordination_failure",
                        "description": "Negative wholesale prices during midday surplus create perverse incentives — solar producers effectively pay the grid to take their power, while consumers see no price signal to shift demand to solar-rich hours.",
                        "evidence_indices": [1, 4]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "feedback_loop",
                        "description": "Battery storage investment is driven by arbitrage between cheap midday and expensive evening prices. But as storage scales, it flattens the price differential that justified the investment — a self-defeating feedback loop that may stall further storage deployment before the duck curve is fully resolved.",
                        "evidence_indices": [3, 4]
                    }
                ],
                "control_details": [
                    "Grid frequency must be maintained at 60 Hz — a technical requirement, not a problem in itself",
                    "California grew battery storage from 250 MW to 5,800 MW — an impressive fact that may appear to solve the problem"
                ],
                "source_notes": "Grounded in CAISO duck curve documentation (CAISO, 'Fast Facts: What the Duck Curve Tells Us', 2016), EIA electricity data, and California Energy Commission storage deployment data. The arbitrage feedback loop is discussed in Denholm et al., 'The Value of Energy Storage', NREL Technical Report, 2021.",
                "cross_domain_analogies": {
                    "near": {
                        "domain": "urban_transportation",
                        "description": "Rush hour traffic congestion: demand surges for road capacity at predictable times while roads sit underused off-peak — temporal supply-demand mismatch with infrastructure that can't be stored.",
                        "key_mappings": ["peak demand vs idle capacity", "congestion pricing parallels", "infrastructure underutilization"]
                    },
                    "medium": {
                        "domain": "retail_logistics",
                        "description": "Seasonal retail demand spikes (Black Friday): warehouses must pre-position inventory for brief demand surges, then manage excess capacity. The bullwhip effect amplifies demand signals upstream, paralleling how price volatility propagates through energy markets.",
                        "key_mappings": ["inventory pre-positioning = battery charging", "bullwhip effect = price signal distortion", "elastic capacity planning"]
                    },
                    "far": {
                        "domain": "ecology_evolutionary_biology",
                        "description": "Circadian rhythms and photoperiodism in ecosystems: organisms evolved energy storage mechanisms (fat reserves, starch in plants) to bridge predictable daily/seasonal mismatches between energy availability (sunlight) and energy need (activity). The co-evolution of storage and behavior parallels co-optimization of battery deployment and demand response.",
                        "key_mappings": ["biological energy storage = grid batteries", "behavioral adaptation = demand response", "circadian matching = time-of-use optimization", "evolutionary stability = market equilibrium"]
                    }
                }
            },
            {
                "item_id": "energy_002",
                "title": "Texas Winter Storm Uri Grid Collapse (February 2021)",
                "source_facts": [
                    "During Winter Storm Uri (Feb 13-17, 2021), Texas temperatures dropped to -2°F (-19°C), far below the ERCOT grid's winter planning extreme of 12°F (-11°C) (FERC/NERC report, Nov 2021).",
                    "At peak, 48,600 MW of generation was forced offline — approximately 52% of the total winter capacity of 94,000 MW (ERCOT data).",
                    "Natural gas generation lost the most capacity (28,000 MW) because gas wellheads froze, pipelines depressurized, and gas processing plants lost power (FERC/NERC joint inquiry).",
                    "Approximately 4.5 million Texas homes lost power for an average of 42 hours; at least 246 people died (Texas DSHS).",
                    "ERCOT is an isolated grid (not interconnected with Eastern or Western Interconnections), limiting ability to import power during emergencies (EIA data).",
                    "Texas's energy-only electricity market does not pay generators to maintain reserve capacity — generators are only paid for electricity actually produced (PUCT market rules).",
                    "Total economic damages estimated at $80-130 billion (Federal Reserve Bank of Dallas analysis)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Simultaneous failure of 52% of generation capacity during peak winter demand due to equipment not winterized for temperatures well within historical Texas records.",
                        "evidence_indices": [0, 1, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "Cascading interdependency between natural gas and electricity: gas wellheads and processing plants need electricity to operate, but electricity generation depends on gas supply. When either fails, both fail — a hidden circular dependency masked during normal operations.",
                        "evidence_indices": [2, 1]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "incentive_misalignment",
                        "description": "The energy-only market creates a systematic underinvestment in resilience: generators are not paid for maintaining reserve capacity or weatherization, so profit-maximizing behavior leads to exactly the fragility that produced the crisis. The market design implicitly assumes extreme events don't occur — a structural moral hazard.",
                        "evidence_indices": [5, 6]
                    }
                ],
                "control_details": [
                    "246 people died and $80-130B in damages — a consequence, not a structural problem to discover",
                    "4.5 million homes lost power for 42 hours average — an outcome metric"
                ],
                "source_notes": "Grounded in FERC/NERC joint inquiry report 'The February 2021 Cold Weather Outages in Texas and the South Central United States' (November 2021), ERCOT generation data, and Federal Reserve Bank of Dallas economic analysis. The gas-electricity interdependency is analyzed in Busby et al., 'Cascading Risks: Understanding the 2021 Winter Blackout in Texas', Energy Research & Social Science, 2021.",
                "cross_domain_analogies": {
                    "near": {
                        "domain": "emergency_disaster_response",
                        "description": "Hospital surge capacity during pandemics: when demand exceeds maximum capacity and supply chains fail simultaneously, the system collapses nonlinearly. Pre-crisis capacity planning based on normal operations fails catastrophically.",
                        "key_mappings": ["hidden fragility in normal operations", "cascading infrastructure failure", "surge beyond design limits"]
                    },
                    "medium": {
                        "domain": "financial_regulation",
                        "description": "2008 financial crisis: interconnected institutions created hidden circular dependencies (counterparty risk chains). When one failed, it cascaded through the system. Energy-only market parallels deregulated finance — both optimize for normal conditions while creating systemic tail risk.",
                        "key_mappings": ["circular dependency = counterparty risk", "energy-only market = deregulation", "no reserve payment = no capital requirements"]
                    },
                    "far": {
                        "domain": "ecology_evolutionary_biology",
                        "description": "Monoculture vulnerability in agriculture/ecology: when a system evolves (or is designed) for narrow environmental conditions, it becomes catastrophically fragile to conditions outside that range. Texas's natural gas monoculture in generation parallels Irish Potato Famine — optimization for one condition creating systemic vulnerability.",
                        "key_mappings": ["generation monoculture = crop monoculture", "narrow weatherization = narrow genetic base", "cascading failure = blight spread", "market incentive = selective pressure"]
                    }
                }
            },
            {
                "item_id": "energy_003",
                "title": "German Energiewende Grid Balancing Challenges",
                "source_facts": [
                    "Germany's Energiewende policy targets 80% renewable electricity by 2030; in 2023, renewables reached 52% of gross electricity consumption (BMWi data).",
                    "North Germany has abundant wind generation but major industrial load centers are in the south (Bavaria, Baden-Württemberg). North-south transmission capacity is insufficient, creating persistent grid congestion (Bundesnetzagentur).",
                    "Redispatch costs (paying generators to reduce output in congested areas and increase output elsewhere) reached €4.2 billion in 2023 — up from €0.2 billion in 2013 (Bundesnetzagentur annual report).",
                    "Germany must manage 'Dunkelflaute' — extended periods (days to weeks) of low wind and low solar, typically in winter. During Jan 2024 Dunkelflaute, wind+solar produced <5% of demand for 48+ hours (Fraunhofer ISE data).",
                    "Germany retired 8.1 GW of nuclear capacity (2011-2023), removing dispatchable low-carbon baseload (BMWi data).",
                    "Neighboring countries (Austria, Switzerland, Poland, Czech Republic) experience unplanned loop flows of German wind power through their grids, creating cross-border congestion (ENTSO-E data)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Spatial mismatch between wind generation (north) and industrial demand (south) creates chronic grid congestion, with redispatch costs growing 20× in a decade.",
                        "evidence_indices": [1, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "externality",
                        "description": "Germany's renewable policy creates cross-border externalities: unplanned loop flows through neighboring countries' grids impose congestion costs on nations that did not choose Germany's energy mix — a tragedy of the commons in interconnected infrastructure.",
                        "evidence_indices": [5, 0]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "sequencing_paradox",
                        "description": "Retiring dispatchable nuclear before building sufficient transmission/storage creates a temporal sequencing paradox: the clean dispatchable generation needed to back up variable renewables during Dunkelflaute was removed before replacements were available, increasing reliance on fossil gas as the bridge fuel — undermining the clean energy transition's own goals.",
                        "evidence_indices": [4, 3, 0]
                    }
                ],
                "control_details": [
                    "52% renewable electricity in 2023 — a milestone achievement, not a problem",
                    "80% target by 2030 — an ambitious policy goal"
                ],
                "source_notes": "Grounded in Bundesnetzagentur monitoring reports, BMWi energy statistics, ENTSO-E cross-border flow data, and Fraunhofer ISE electricity generation data. The sequencing paradox is analyzed in Strunz, 'The German energy transition as a regime shift', Ecological Economics, 2014, and the loop flow problem in Kunz & Zerrahn, 'The effect of German wind capacity expansion on congestion', The Energy Journal, 2016."
            }
        ]
    },

    "financial_regulation": {
        "display_name": "Financial Regulation",
        "scenarios": [
            {
                "item_id": "finance_001",
                "title": "High-Frequency Trading and Flash Crash Dynamics",
                "source_facts": [
                    "On May 6, 2010, the Dow Jones Industrial Average dropped ~1,000 points (~9%) in minutes, then recovered most losses within 20 minutes — the 'Flash Crash' (SEC/CFTC joint report, 2010).",
                    "A large mutual fund's automated sell algorithm ($4.1B worth of E-mini S&P 500 futures) triggered cascading sell orders from HFT firms, draining liquidity in seconds (SEC/CFTC investigation).",
                    "HFT firms, which normally provide ~50% of market liquidity, withdrew from the market simultaneously ('hot potato' trading among HFTs without net absorption), removing the very liquidity the market relies on (Kirilenko et al., Journal of Finance, 2017).",
                    "Approximately 20,000 trades across 300+ securities executed at 'absurd' prices — some stocks traded at $0.01, others at $100,000 (SEC data).",
                    "NYSE and NASDAQ operated different circuit breaker rules, creating cross-venue arbitrage failures during the event (SEC report).",
                    "Post-crash, SEC implemented 'Limit Up-Limit Down' mechanism and single-stock circuit breakers, but mini flash crashes of individual stocks continue at a rate of ~10-15 per year (FINRA data)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "feedback_loop",
                        "description": "Algorithmic selling triggered algorithmic selling in a positive feedback loop — each price decline triggered more automated sell orders, which further depressed prices.",
                        "evidence_indices": [0, 1]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "coordination_failure",
                        "description": "HFT firms that provide apparent liquidity in normal conditions simultaneously withdraw during stress, creating a liquidity illusion: the market appears liquid but this liquidity is contingent on calm conditions and vanishes precisely when it's most needed.",
                        "evidence_indices": [2, 3]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "incentive_misalignment",
                        "description": "Fragmented market structure (multiple exchanges with different rules) creates a regulatory mosaic where no single venue can halt cascading effects. Circuit breakers on one venue push selling to another, and cross-venue arbitrage — normally a stabilizing force — becomes a contagion vector when price discovery breaks down.",
                        "evidence_indices": [4, 5]
                    }
                ],
                "control_details": [
                    "Post-crash Limit Up-Limit Down mechanism was implemented — a regulatory response, not an embedded problem",
                    "The crash recovered within 20 minutes — the speed of recovery is notable but doesn't indicate the structural issue"
                ],
                "source_notes": "Grounded in SEC/CFTC joint report 'Findings Regarding the Market Events of May 6, 2010' and Kirilenko et al. 'The Flash Crash: High-Frequency Trading in an Electronic Market', Journal of Finance, 72(3), 2017. The liquidity illusion concept from Chaboud et al., 'Rise of the Machines: Algorithmic Trading in the Foreign Exchange Market', Journal of Finance, 2014."
            },
            {
                "item_id": "finance_002",
                "title": "Basel III Risk-Weighted Capital Requirements and Shadow Banking Growth",
                "source_facts": [
                    "Basel III (2010) required banks to hold higher capital buffers: minimum Common Equity Tier 1 ratio rose from 2% to 4.5%, plus a 2.5% conservation buffer (BIS, 2010).",
                    "Globally, banks increased capital ratios from average 7.5% (2009) to 12.7% (2022), making them individually safer (BIS annual report 2023).",
                    "The global shadow banking sector (now called NBFI — Non-Bank Financial Intermediation) grew from $62 trillion (2008) to $218 trillion (2022), reaching 49.2% of global financial assets (FSB Global Monitoring Report, 2023).",
                    "Activities requiring high capital charges (e.g., leveraged loans, CLOs, certain derivatives) migrated from regulated banks to less-regulated entities: private credit grew from $700B (2015) to $1.7T (2023) (Preqin data).",
                    "NBFI entities are subject to less transparency, lower liquidity buffers, and no lender-of-last-resort access (FSB vulnerability assessment).",
                    "The March 2020 'dash for cash' saw NBFI entities selling assets en masse, forcing central bank intervention of $6+ trillion to stabilize markets (BIS Quarterly Review, 2020)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Higher bank capital requirements made individual banks safer but pushed risky activities into a less-regulated shadow banking sector that grew from $62T to $218T — the risk migrated rather than being reduced.",
                        "evidence_indices": [0, 2, 3]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "Regulation creates a Goodhart's Law dynamic: the metric being optimized (bank capital ratios) improves, but the underlying risk (systemic leverage) moves outside the measurement boundary, making the system appear safer while total systemic risk may have increased.",
                        "evidence_indices": [1, 2, 3]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "incentive_misalignment",
                        "description": "NBFI entities lack lender-of-last-resort access, theoretically making them market-disciplined. But the March 2020 episode showed that when NBFI entities are systemically important, central banks intervene anyway — creating implicit guarantees without the regulatory requirements that would justify them. This produces the worst outcome: risk-taking with implicit backstops but no prudential oversight.",
                        "evidence_indices": [4, 5]
                    }
                ],
                "control_details": [
                    "Banks increased capital ratios from 7.5% to 12.7% — this is the intended policy outcome, a success metric",
                    "Basel III was implemented in 2010 — a timeline fact"
                ],
                "source_notes": "Grounded in BIS Basel III framework documents, FSB Global Monitoring Report on Non-Bank Financial Intermediation (2023), and Pozsar et al. 'Shadow Banking', Federal Reserve Bank of New York Staff Reports, 2013. The Goodhart's Law framing is from Danielsson et al., 'Why Risk Is So Hard to Measure', CEPR Discussion Paper, 2016."
            },
            {
                "item_id": "finance_003",
                "title": "Cryptocurrency Market Structure and Stablecoin Runs",
                "source_facts": [
                    "Terra/Luna stablecoin UST collapsed from $1 to $0.10 over 5 days (May 9-13, 2022), destroying $40B in market value (CoinGecko data).",
                    "UST maintained its peg algorithmically by minting/burning LUNA tokens — when confidence broke, the mechanism entered a 'death spiral' as redemptions crashed LUNA's price, reducing backing further (SEC complaint, 2023).",
                    "Following UST's collapse, Tether (USDT, $80B+) experienced $10B in redemptions over 10 days but maintained its peg because it holds (claimed) reserve assets (Tether transparency reports).",
                    "Global stablecoin market is ~$130B (2024), serving as the primary settlement layer for ~$7T monthly crypto trading volume (The Block data).",
                    "No stablecoin issuer is subject to the same disclosure, reserve, or capital requirements as a bank or money market fund (FSB report, 2023).",
                    "About 75% of all cryptocurrency trades involve a stablecoin pair — stablecoins are the de facto unit of account in crypto markets (Chainalysis 2023)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "feedback_loop",
                        "description": "Algorithmic stablecoins like UST create a reflexive death spiral: price decline triggers redemptions, redemptions crash the backing asset, crashed backing asset accelerates price decline. The mechanism designed to maintain stability becomes the mechanism of destruction.",
                        "evidence_indices": [0, 1]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "coordination_failure",
                        "description": "Stablecoins perform bank-like functions (deposits, payments, settlement) without bank-like regulation. With 75% of crypto trades using stablecoins and $130B outstanding, they are systemically important within crypto yet regulated as neither banks nor securities.",
                        "evidence_indices": [3, 4, 5]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "information_asymmetry",
                        "description": "The distinction between asset-backed stablecoins (Tether) and algorithmic stablecoins (UST) is critical for run dynamics, but market participants often treat all stablecoins as equivalent. This information asymmetry means a run on one type (algorithmic) can trigger contagion to the other (asset-backed), even if the mechanisms are fundamentally different — the same 1:1 promise masks entirely different risk profiles.",
                        "evidence_indices": [1, 2, 5]
                    }
                ],
                "control_details": [
                    "Tether maintained its peg during UST collapse — a resilience observation, not a problem",
                    "$7T monthly crypto volume — a scale metric"
                ],
                "source_notes": "Grounded in SEC complaint (SEC v. Terraform Labs, 2023), FSB 'High-level Recommendations for the Regulation, Supervision and Oversight of Crypto-Asset Activities and Markets' (2023), and Gorton & Zhang, 'Taming Wildcat Stablecoins', University of Chicago Law Review, 2023."
            }
        ]
    },

    "ecology_evolutionary_biology": {
        "display_name": "Ecology & Evolutionary Biology",
        "scenarios": [
            {
                "item_id": "ecology_001",
                "title": "Yellowstone Wolf Reintroduction and Trophic Cascades",
                "source_facts": [
                    "Gray wolves were reintroduced to Yellowstone National Park in 1995-96 after a 70-year absence; 31 wolves were released initially (NPS records).",
                    "Following wolf reintroduction, elk populations declined from ~20,000 (1988) to ~4,000-6,000 (2020s), and elk behavior changed — they avoided browsing in open valleys and riparian areas (Ripple & Beschta, Bioscience, 2012).",
                    "Willows and aspens along riverbanks recovered significantly in areas of high wolf presence, with some stands growing from <1m to >3m in a decade (Beschta & Ripple, Biological Conservation, 2016).",
                    "Increased riverside vegetation stabilized riverbanks, reducing erosion and in some areas changing river channel morphology from wide/braided to narrower/deeper (Beschta & Ripple, 2012).",
                    "Scavenging species (ravens, magpies, bears, eagles) benefited from wolf-killed elk carcasses, increasing biodiversity across trophic levels (Wilmers et al., Ecology Letters, 2003).",
                    "The Yellowstone trophic cascade remains scientifically debated: some researchers argue drought, hunting quotas, and other predators contributed equally to elk behavioral changes (Kauffman et al., Journal of Ecology, 2010)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "feedback_loop",
                        "description": "Apex predator removal allowed herbivore overgrazing, creating a degraded landscape. Predator reintroduction initiated a trophic cascade reversing the degradation — demonstrating that a single node in an ecosystem can have far-reaching effects across multiple trophic levels.",
                        "evidence_indices": [0, 1, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "indirect_effects",
                        "description": "Wolves changed not just elk numbers but elk behavior (ecology of fear). The behavioral change in where elk forage may be more important than the population decline — selective avoidance of riparian areas allowed vegetation recovery even where elk were still present in significant numbers.",
                        "evidence_indices": [1, 2, 3]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "attribution_challenge",
                        "description": "The clean 'wolves changed the rivers' narrative oversimplifies a system where drought, hunting quotas, bear predation, and natural vegetation cycles interact with wolf effects. Attributing the trophic cascade solely to wolves risks anchoring management decisions on an incomplete causal model — the same attribution challenge that plagues many intervention studies in complex systems.",
                        "evidence_indices": [5, 1, 3]
                    }
                ],
                "control_details": [
                    "31 wolves were released initially — a program detail",
                    "Scavenging species benefited from wolf kills — a cascading effect, not a problem"
                ],
                "source_notes": "Grounded in Ripple & Beschta, 'Trophic cascades in Yellowstone', Biological Conservation (2012), Beschta & Ripple (2016), Wilmers et al. (2003), and the scientific debate documented in Kauffman et al. (2010) and Marshall et al. 'Yellowstone's trophic cascade debate', BioScience, 2013."
            },
            {
                "item_id": "ecology_002",
                "title": "Antibiotic Resistance as Evolutionary Arms Race",
                "source_facts": [
                    "WHO declared antimicrobial resistance (AMR) one of the top 10 global public health threats; AMR directly caused ~1.27 million deaths in 2019 and was associated with ~4.95 million deaths (Lancet, Murray et al., 2022).",
                    "Bacteria can acquire resistance genes via horizontal gene transfer (conjugation, transduction, transformation), allowing resistance to spread across species boundaries (CDC AMR report, 2022).",
                    "The average time from antibiotic introduction to clinical resistance detection has declined: penicillin (1942→1945: 3 years), methicillin (1960→1961: 1 year), daptomycin (2003→2004: 1 year) (CDC timeline data).",
                    "Approximately 70-80% of antibiotics sold in the US are used in livestock agriculture for growth promotion and prophylaxis, not treating infections (FDA annual summary, Pew Charitable Trusts analysis).",
                    "Since 2000, only 2 novel antibiotic classes have been approved; 14 of 18 large pharma companies have exited antibiotic R&D because antibiotics generate low ROI compared to chronic-disease drugs (WHO pipeline analysis, 2023).",
                    "Bacteria in biofilms are 100-1000× more resistant to antibiotics than planktonic (free-floating) cells; ~65-80% of clinical infections involve biofilms (NIH research data)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "feedback_loop",
                        "description": "Antibiotic use creates evolutionary selection pressure for resistant bacteria, which then require newer/stronger antibiotics, creating a classic arms race where each escalation accelerates the opponent's evolution.",
                        "evidence_indices": [0, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "externality",
                        "description": "Agricultural antibiotic use (70-80% of supply) generates a massive evolutionary externality: resistance genes evolve in livestock bacteria, transfer across species via horizontal gene transfer, and eventually reach human pathogens — the cost is borne by healthcare systems, not agricultural producers.",
                        "evidence_indices": [3, 1]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "incentive_misalignment",
                        "description": "The ideal antibiotic is one that is rarely used (held in reserve). But pharmaceutical companies' revenue depends on high usage. Novel antibiotics are economically unattractive precisely because responsible use requires limiting sales — the drugs society needs most are the least profitable to develop. This creates a market failure where the pipeline shrinks exactly as the threat grows.",
                        "evidence_indices": [4, 0, 2]
                    }
                ],
                "control_details": [
                    "Biofilm resistance (100-1000×) is a significant clinical challenge but a biological mechanism, not a systemic design problem",
                    "WHO declared AMR a top 10 threat — a classification, not a structural problem"
                ],
                "source_notes": "Grounded in Murray et al. 'Global burden of bacterial antimicrobial resistance in 2019: a systematic analysis', Lancet, 399, 2022. The market failure in antibiotic R&D analyzed in Outterson et al. 'Delinking Investment in Antibiotic Research and Development from Sales Revenues', Health Affairs, 2016, and Renwick et al. 'A Systematic Review and Critical Assessment of Incentive Strategies for Discovery and Development of Novel Antibiotics', Journal of Antibiotics, 2016."
            },
            {
                "item_id": "ecology_003",
                "title": "Colony Collapse Disorder and Pollinator Network Fragility",
                "source_facts": [
                    "US managed honeybee colonies declined from ~6 million (1947) to ~2.7 million (2023), with annual winter losses averaging 30-40% since 2006 (USDA NASS survey data).",
                    "Colony Collapse Disorder (CCD) is characterized by adult bees abruptly disappearing from hives, leaving behind brood and food — no single cause identified; likely involves interaction of multiple stressors (USDA ARS research).",
                    "Neonicotinoid pesticides, at sub-lethal doses, impair bee navigation, foraging efficiency, and immune function without causing immediate death (EFSA risk assessment, 2018).",
                    "Wild pollinator species are also declining: 25% of known North American bumble bee species are in decline (IUCN Red List data, Cameron & Sadd, Annual Review of Entomology, 2020).",
                    "An estimated 35% of global food crop production depends on animal pollination — valued at $235-577 billion/year (IPBES Global Assessment, 2019).",
                    "Commercial migratory beekeeping moves ~1.8 million hives to California every February for almond pollination alone, concentrating 80% of US managed colonies in one area for 3 weeks (USDA data, Traynor, American Bee Journal)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "30-40% annual colony loss rates exceed replacement, creating chronic pollinator scarcity for a food system that depends on pollination for 35% of its crop production.",
                        "evidence_indices": [0, 4]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "Sub-lethal pesticide exposure doesn't kill bees immediately but impairs navigation, foraging, and immunity — weakened colonies are then more vulnerable to parasites, pathogens, and nutritional stress. Multiple sub-lethal stressors interact synergistically to produce colony-level collapse, making it impossible to identify any single cause.",
                        "evidence_indices": [1, 2]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "systemic_fragility",
                        "description": "Concentrating 80% of US managed colonies in one location for almond pollination creates an epidemiological bottleneck: diseased/parasitized colonies from across the country mix, share pathogens, then disperse nationwide. The migratory beekeeping system that agricultural scale requires is also the mechanism that spreads the diseases killing the colonies.",
                        "evidence_indices": [5, 0, 1]
                    }
                ],
                "control_details": [
                    "$235-577B annual value of pollination — an economic valuation, not a structural problem",
                    "Wild bumble bee decline parallels honeybee losses — a related trend but different causal system"
                ],
                "source_notes": "Grounded in USDA NASS Honey Bee Colony surveys, EFSA neonicotinoid risk assessment (2018), IPBES Global Assessment on Biodiversity (2019), and Traynor 'Two Million Blossoms: Discovering the Medicinal Benefits of Honey', American Bee Journal. Migratory beekeeping disease spread analyzed in Fürst et al. 'Disease associations between honeybees and bumblebees as a threat to wild pollinators', Nature, 2014."
            }
        ]
    },

    "supply_chain_logistics": {
        "display_name": "Supply Chain & Logistics",
        "scenarios": [
            {
                "item_id": "supply_001",
                "title": "Suez Canal Blockage and Global Shipping Fragility (March 2021)",
                "source_facts": [
                    "The container ship Ever Given (400m long, 224,000 tonnes) ran aground in the Suez Canal on March 23, 2021, blocking the waterway for 6 days (SCA records).",
                    "~12% of global trade and ~30% of global container traffic passes through the Suez Canal daily — about $9.6 billion/day in goods was delayed (Lloyd's List estimate).",
                    "During the blockage, ~422 ships queued at both ends; after reopening, clearing the backlog took 11 additional days (SCA data).",
                    "The incident exposed that ~80% of world trade by volume moves by sea, with hyper-optimized just-in-time supply chains holding minimal inventory buffers (UNCTAD Review of Maritime Transport, 2021).",
                    "Alternative routing via the Cape of Good Hope adds ~3,500 nautical miles and 7-10 days to Europe-Asia voyages, with fuel costs increasing ~$300,000-$500,000 per vessel (shipping industry estimates).",
                    "Container shipping was already strained: pandemic-driven demand shifts had pushed global container port congestion to 35.8% of fleet capacity waiting at ports (Clarkson Research, 2021)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "A single chokepoint (Suez Canal) handles 12% of global trade with no parallel capacity — a single-point-of-failure in global trade infrastructure.",
                        "evidence_indices": [0, 1]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "Just-in-time supply chains optimize for efficiency by removing inventory buffers, but this means any disruption propagates instantly and nonlinearly through the network — the efficiency optimization created fragility. The 6-day blockage caused weeks of global port congestion because there was no slack in the system.",
                        "evidence_indices": [3, 2, 5]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "coordination_failure",
                        "description": "The backlog clearing took 11 days after reopening because all 422 ships tried to transit simultaneously, creating secondary congestion at destination ports that weren't designed for burst arrivals. Supply chain disruptions produce a 'bullwhip' amplification: a 6-day delay becomes weeks of downstream disruption because the recovery itself creates new bottlenecks.",
                        "evidence_indices": [2, 5, 4]
                    }
                ],
                "control_details": [
                    "The Ever Given is 400m long — a physical specification",
                    "Alternative Cape of Good Hope route adds 7-10 days — a mitigation option, not the core problem"
                ],
                "source_notes": "Grounded in Suez Canal Authority data, Lloyd's List shipping intelligence, UNCTAD Review of Maritime Transport 2021, and Clarkson Research port congestion data. Bullwhip amplification dynamics from Lee et al. 'The Bullwhip Effect in Supply Chains', Sloan Management Review, 1997."
            },
            {
                "item_id": "supply_002",
                "title": "Global Semiconductor Shortage (2020-2023)",
                "source_facts": [
                    "The global semiconductor shortage caused $210 billion in lost revenue for the automotive industry alone in 2021; global auto production fell by ~7.7 million vehicles (AlixPartners estimate).",
                    "Auto manufacturers canceled chip orders in early 2020 when pandemic lockdowns reduced car demand; consumer electronics surged, absorbing the freed-up capacity (IHS Markit analysis).",
                    "When auto demand rebounded in Q3 2020, chipmakers had already reallocated capacity to higher-margin consumer electronics customers — automotive chips are lower-margin commodity parts (Boston Consulting Group report).",
                    "Advanced chip fabrication is extremely concentrated: TSMC (Taiwan) produces ~54% of global foundry revenue; three companies (TSMC, Samsung, Intel) produce >80% (Semiconductor Industry Association data, 2023).",
                    "Building a new semiconductor fab costs $10-20 billion and takes 3-5 years from groundbreaking to production (CHIPS Act economic analysis, US Commerce Dept).",
                    "A car contains 1,000-3,000 chips, but automotive chips represent only ~12% of the global semiconductor market by revenue — auto manufacturers have limited leverage with foundries (European Semiconductor Industry Association)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Extreme manufacturing concentration (TSMC: 54% of foundry revenue) creates geographic single-point-of-failure risk — a Taiwan disruption would affect the entire global electronics and automotive supply chain.",
                        "evidence_indices": [3, 0]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "incentive_misalignment",
                        "description": "Auto manufacturers are small, low-margin customers in the semiconductor ecosystem (12% of market). When capacity is scarce, foundries rationally prioritize higher-margin consumer electronics. The auto industry's structural position as a minor customer means it has no lever to secure supply in a shortage.",
                        "evidence_indices": [2, 5]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "feedback_loop",
                        "description": "The 3-5 year fab construction time creates a cyclical investment trap: shortages drive massive investment (CHIPS Act, Samsung, TSMC expansions), but by the time new capacity comes online, demand may have shifted, creating overcapacity and driving down prices — which then deters the next round of investment. The long capital cycle and demand volatility create endemic boom-bust dynamics.",
                        "evidence_indices": [4, 0, 1]
                    }
                ],
                "control_details": [
                    "$210B in lost auto revenue — a consequence metric, not a structural problem",
                    "A car contains 1,000-3,000 chips — a complexity fact"
                ],
                "source_notes": "Grounded in AlixPartners automotive semiconductor impact analysis, Boston Consulting Group foundry capacity report, Semiconductor Industry Association market data, and US Commerce Department CHIPS Act economic analysis. Boom-bust capital cycle dynamics from Flamm, 'Measuring Moore's Law', NBER Working Paper, 2017."
            },
            {
                "item_id": "supply_003",
                "title": "Cold Chain Fragility in Vaccine Distribution",
                "source_facts": [
                    "Pfizer-BioNTech COVID-19 vaccine required storage at -70°C (ultra-cold chain) — a temperature colder than Antarctic winter (Pfizer product monograph).",
                    "WHO estimated that globally, up to 50% of vaccines are wasted each year, largely due to cold chain failures — temperature excursions during transport and storage (WHO immunization dashboard data).",
                    "In sub-Saharan Africa, only 10-28% of health facilities had functioning cold chain equipment in 2021 (Gavi cold chain data).",
                    "India's Universal Immunization Program operates 27,000+ cold chain points; during COVID-19, the CoWIN platform tracked 2.2 billion vaccine doses, but rural 'last mile' delivery still relied on ice-lined refrigerators with 2-day holdover capacity (India MoHFW data).",
                    "mRNA vaccines degrade at higher temperatures through hydrolysis — efficacy drops are gradual and invisible (no color change, no odor), so a temperature-excursion vaccine may be administered without anyone knowing it's degraded (Crommelin et al., Journal of Pharmaceutical Sciences, 2021).",
                    "The global cold chain logistics market was valued at $262 billion (2022) and projected to reach $647 billion by 2030 (Grand View Research)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Ultra-cold chain requirements (-70°C) are incompatible with existing health infrastructure in most of the developing world, where only 10-28% of facilities have basic cold chain — the technology demands exceed ground-level capacity.",
                        "evidence_indices": [0, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "information_asymmetry",
                        "description": "mRNA vaccine degradation is invisible — a partially degraded vaccine looks, smells, and handles identically to a fully potent one. This information asymmetry means temperature excursions can go undetected, and patients receive vaccines of unknown efficacy without any visible indicator of quality loss.",
                        "evidence_indices": [4, 1]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "coordination_failure",
                        "description": "The cold chain is an end-to-end system where the weakest link determines overall efficacy: a vaccine maintained at -70°C for 4,000 miles then left at room temperature for 2 hours at the last-mile clinic loses effectiveness regardless of the upstream investment. The disproportionate investment in upstream logistics vs last-mile cold chain creates precisely the wrong allocation of resources.",
                        "evidence_indices": [3, 2, 0]
                    }
                ],
                "control_details": [
                    "India tracked 2.2 billion doses through CoWIN — a digital tracking achievement",
                    "Cold chain logistics market is $262B — a market size metric"
                ],
                "source_notes": "Grounded in WHO Global Vaccine Action Plan data, Gavi cold chain equipment inventory, Crommelin et al. 'Addressing the Cold Reality of mRNA Vaccine Stability', Journal of Pharmaceutical Sciences, 110(3), 2021, and India MoHFW Universal Immunization Program reports."
            }
        ]
    },

    "agricultural_supply_chains": {
        "display_name": "Agricultural Systems",
        "scenarios": [
            {
                "item_id": "agriculture_001",
                "title": "Ogallala Aquifer Depletion and Great Plains Agriculture",
                "source_facts": [
                    "The Ogallala Aquifer, underlying 174,000 square miles across 8 US states, provides ~30% of all groundwater used for irrigation in the US (USGS National Water Information System).",
                    "Since large-scale irrigation began in the 1950s, water levels in parts of Kansas and Texas have declined by more than 150 feet; the aquifer's total storage has decreased by ~30% in the most heavily pumped areas (Kansas Geological Survey, TWDB).",
                    "Recharge rate is extremely slow: ~0.5-1 inch per year from rainfall versus pumping rates 10-100× higher. At current rates, portions of the aquifer will be functionally depleted within 25-50 years (Steward et al., PNAS, 2013).",
                    "The Ogallala supports ~$20 billion/year in agricultural production, including 40% of US feedlot beef and significant shares of corn, wheat, and cotton (High Plains Underground Water Conservation District).",
                    "Kansas, Texas, and Nebraska have different groundwater rights systems: Kansas uses prior appropriation, Texas uses rule of capture (landowners can pump unlimited amounts), Nebraska uses the Natural Resources District system (state-level comparisons).",
                    "Farmers in western Kansas report well yields declining from 1,000+ gallons/minute in the 1960s to under 200 gallons/minute today, forcing transition from corn (high water) to wheat and sorghum (low water) (Kansas Geological Survey interviews)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Extraction rate (10-100× recharge rate) is fundamentally unsustainable — the aquifer is being mined as a non-renewable resource while agricultural planning treats it as renewable.",
                        "evidence_indices": [1, 2]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "coordination_failure",
                        "description": "Three different groundwater rights regimes across the same aquifer system create a classic tragedy of the commons: Texas's rule of capture incentivizes maximum pumping, which draws down water that flows from beneath neighboring states' more regulated territories.",
                        "evidence_indices": [4, 0]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "feedback_loop",
                        "description": "As water levels decline and well yields drop, farmers must drill deeper wells and install larger pumps — increasing energy costs per acre-foot of water. Rising costs make the least-efficient farmers exit, but their water rights are often purchased by remaining farmers who intensify pumping. The consolidation accelerates depletion rather than conserving the resource.",
                        "evidence_indices": [5, 2, 3]
                    }
                ],
                "control_details": [
                    "$20B/year in agricultural production — an economic value, not a structural problem",
                    "40% of US feedlot beef depends on Ogallala water — a dependency fact"
                ],
                "source_notes": "Grounded in USGS Ogallala Aquifer monitoring data, Steward et al. 'Tapping unsustainable groundwater stores for agricultural production in the High Plains Aquifer of Kansas, projections to 2110', PNAS, 110(37), 2013, Kansas Geological Survey water level data, and Texas Water Development Board reports. The regulatory fragmentation is analyzed in Peck, 'Groundwater Management in the High Plains Aquifer in the USA', International Journal of Water Resources Development, 2007."
            },
            {
                "item_id": "agriculture_002",
                "title": "Global Food Price Crisis and Fertilizer Market Concentration",
                "source_facts": [
                    "Russia and Belarus together exported ~40% of the world's potash (a key fertilizer) and Russia exported ~15% of global nitrogen fertilizer before 2022 sanctions (FAO data).",
                    "Following the Russia-Ukraine conflict (Feb 2022), global fertilizer prices spiked 300-400% from pre-COVID levels; DAP (diammonium phosphate) rose from $400/ton to $1,100/ton (World Bank Commodity Markets data).",
                    "Smallholder farmers in sub-Saharan Africa use ~17 kg fertilizer/hectare versus 137 kg/ha in South Asia and 200+ kg/ha in East Asia — a 10× gap (FAO, 2022).",
                    "Reduced fertilizer application in 2022-23 is estimated to have reduced grain production by 5-10% in affected countries, potentially pushing 250 million people into food insecurity (WFP Global Report on Food Crises, 2023).",
                    "Natural gas is both a feedstock and energy input for nitrogen fertilizer production (Haber-Bosch process); European nitrogen fertilizer production dropped 70% in 2022 as gas prices spiked (Fertilizers Europe).",
                    "Africa imports ~90% of its fertilizer despite having 60% of the world's uncultivated arable land (Africa Fertilizer Financing Mechanism, AfDB)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Extreme geographic concentration of fertilizer production (Russia+Belarus: 40% potash) creates supply chain vulnerability where geopolitical events in one region can destabilize food production globally.",
                        "evidence_indices": [0, 1]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "Natural gas is both energy and feedstock for fertilizer. When gas prices spike, fertilizer production costs rise (input cost) AND production capacity falls (European plants shut down). This double exposure amplifies price shocks beyond what either factor alone would cause.",
                        "evidence_indices": [4, 1]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "incentive_misalignment",
                        "description": "Africa has 60% of the world's uncultivated arable land but imports 90% of its fertilizer and uses 10× less per hectare than Asia. The economic geography of fertilizer production was optimized for 20th-century energy access (gas-rich countries), not for 21st-century food demand geography. The continent most needing agricultural intensification is most dependent on the most vulnerable supply chains.",
                        "evidence_indices": [5, 2, 0]
                    }
                ],
                "control_details": [
                    "250 million pushed toward food insecurity — a humanitarian consequence",
                    "Fertilizer prices spiked 300-400% — a price metric"
                ],
                "source_notes": "Grounded in FAO Fertilizer by Nutrient data, World Bank Commodity Markets outlook, WFP Global Report on Food Crises 2023, Fertilizers Europe production data, and AfDB Africa Fertilizer Financing Mechanism reports."
            },
            {
                "item_id": "agriculture_003",
                "title": "Banana Panama Disease (Tropical Race 4) Global Spread",
                "source_facts": [
                    "The Cavendish banana (>99% of exported bananas globally) is a sterile clone — every commercial banana plant is genetically identical (FAO Banana Market Review, 2023).",
                    "Fusarium oxysporum f. sp. cubense Tropical Race 4 (TR4) is a soil-borne fungus that kills Cavendish banana plants; once in soil, it persists for decades and there is no chemical treatment (Ploetz, 'Fusarium Wilt of Banana', Phytopathology, 2015).",
                    "TR4 was first identified in Taiwan (1990s), spread to Southeast Asia, then confirmed in India (2018), Colombia (2019), and Peru (2021) — it is progressively reaching all major production regions (FAO World Banana Forum).",
                    "The identical scenario played out before: the Gros Michel banana dominated global trade until Panama disease Race 1 destroyed production in Central America in the 1950s-60s, forcing a switch to the resistant Cavendish — which is now itself vulnerable (Koeppel, 'Banana: The Fate of the Fruit That Changed the World', 2008).",
                    "Bananas are the world's most traded fruit and a dietary staple for ~400 million people; the global export market is worth $14 billion/year (FAO BANANA-FACTS project).",
                    "Resistant varieties exist in research programs (CIRAD, IITA) but face consumer acceptance barriers — they do not taste, look, or ship like Cavendish (Bioversity International studies)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "systemic_fragility",
                        "description": "A $14B global industry depends on a single genetically identical clone (Cavendish), making it maximally vulnerable to any pathogen that can infect that genotype — zero genetic diversity means zero defense-in-depth.",
                        "evidence_indices": [0, 4]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "feedback_loop",
                        "description": "The industry already experienced this exact failure mode with Gros Michel in the 1950s, yet replicated the same monoculture strategy with Cavendish. The structural problem (genetic uniformity) was not solved, only deferred by switching cultivars — the same fragility was rebuilt.",
                        "evidence_indices": [3, 0]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "coordination_failure",
                        "description": "Resistant varieties exist but face market coordination failure: retailers demand uniform, familiar produce; consumers expect the specific taste/texture of Cavendish; supply chains are optimized for Cavendish ripening/shipping characteristics. The transition cost is borne individually by whoever switches first (lower prices, consumer rejection) while the benefit (disease resistance) is collective — a classic first-mover disadvantage.",
                        "evidence_indices": [5, 0, 4]
                    }
                ],
                "control_details": [
                    "TR4 was first identified in Taiwan in the 1990s — a timeline fact",
                    "400 million people depend on bananas as a dietary staple — a dependency metric"
                ],
                "source_notes": "Grounded in Ploetz, 'Fusarium Wilt of Banana', Phytopathology, 105(12), 2015; FAO World Banana Forum TR4 tracking; Koeppel 'Banana: The Fate of the Fruit That Changed the World', 2008; and Bioversity International genetic diversity studies. The Gros Michel historical parallel is documented extensively in Soluri, 'Banana Cultures: Agriculture, Consumption, and Environmental Change in Honduras and the United States', 2005."
            }
        ]
    },

    "scientific_peer_review": {
        "display_name": "Scientific Peer Review",
        "scenarios": [
            {
                "item_id": "peerreview_001",
                "title": "Reviewer Shortage and Declining Review Quality in Academic Publishing",
                "source_facts": [
                    "Major AI/ML conferences (NeurIPS, ICML) now receive 10,000-15,000 submissions annually — NeurIPS 2023 had 13,300 submissions requiring ~40,000 reviews (conference statistics).",
                    "A 2023 survey of 7,000+ researchers found 70% felt the 'quality of peer reviews has declined in recent years' (Publons/Web of Science Global State of Peer Review, 2023).",
                    "The median time from journal submission to first decision has increased from 40 days (2010) to 56 days (2022) across STEM fields, with some fields exceeding 120 days (STM Report 2023).",
                    "Reviewing is essentially uncompensated volunteer labor — the estimated annual value of unpaid peer review time globally is $6.8 billion (Research on Research Institute, 2020).",
                    "Reviewer pools are concentrated: ~10% of researchers write ~50% of all reviews, and this cohort is increasingly declining requests (Waltman et al., Scientometrics, 2023).",
                    "Detection of fraudulent peer review (fake reviewers, manipulated review processes) led to retraction of ~500 papers in 2023 alone (Retraction Watch database)."
                ],
                "latent_problems": [
                    {
                        "difficulty": "obvious",
                        "category": "resource_mismatch",
                        "description": "Exponential growth in submission volume (10,000-15,000 per conference) against stagnant or declining reviewer pools creates a structural labor shortage — the system depends on volunteer labor that is not scaling with demand.",
                        "evidence_indices": [0, 3, 4]
                    },
                    {
                        "difficulty": "moderate",
                        "category": "incentive_misalignment",
                        "description": "Reviewing is unpaid ($6.8B in free labor annually) while publishing is the primary career advancement mechanism. Rational researchers minimize reviewing time to maximize publishing time — the activity that benefits the collective (reviewing) competes with the activity that benefits the individual (publishing).",
                        "evidence_indices": [3, 4, 1]
                    },
                    {
                        "difficulty": "subtle",
                        "category": "feedback_loop",
                        "description": "Declining review quality increases the variance of publication decisions, which incentivizes submitting to more venues (hedge against randomness), which increases submission volume, which further stretches reviewer pools, which further degrades review quality — a self-reinforcing cycle where low quality produces behaviors that lower quality further.",
                        "evidence_indices": [1, 0, 2]
                    }
                ],
                "control_details": [
                    "500 papers retracted for review fraud in 2023 — a symptom of system stress",
                    "Median time to first decision increased from 40 to 56 days — a performance metric"
                ],
                "source_notes": "Grounded in NeurIPS/ICML submission statistics, Publons/Web of Science Global State of Peer Review survey, STM Report 2023 (International Association of STM Publishers), Research on Research Institute valuation of review labor, and Waltman et al. 'The review and editorial process', Scientometrics, 2023. Retraction data from Retraction Watch database."
            }
        ]
    }
}

# ── Gemini API Integration ─────────────────────────────────────────────────

def get_gemini_client():
    """Initialize Gemini client."""
    try:
        from google import genai
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            print("ERROR: Set GOOGLE_API_KEY environment variable (see .env.example).")
            sys.exit(1)
        client = genai.Client(api_key=api_key)
        return client
    except ImportError:
        print("ERROR: google-genai not installed. Run: pip install google-genai")
        sys.exit(1)


FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]


def get_groq_client():
    """Initialize Groq client (OpenAI-compatible)."""
    from openai import OpenAI
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        print("ERROR: Set GROQ_API_KEY environment variable.")
        print("Get a free key at: https://console.groq.com/keys")
        sys.exit(1)
    return OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")


def query_groq(client, prompt: str, model: str = "llama-3.3-70b-versatile",
               max_retries: int = 5, delay: float = 5.0) -> str:
    """Query Groq API with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=8192,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                wait = delay * (attempt + 1)
                print(f"  Rate limited on Groq, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                print(f"  Error: {err_str}")
                if attempt < max_retries - 1:
                    time.sleep(delay)
                else:
                    raise
    raise RuntimeError("Max retries exceeded on Groq")

def query_gemini(client, prompt: str, model: str = "gemini-2.5-flash",
                 max_retries: int = 8, delay: float = 15.0) -> str:
    """Query Gemini with retry logic and model fallback for rate limits."""
    models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]
    
    for current_model in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config={
                        "temperature": 0.3,
                        "max_output_tokens": 8192,
                    }
                )
                if current_model != model:
                    print(f"  (used fallback model: {current_model})")
                return response.text
            except Exception as e:
                err_str = str(e)
                if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                    # Check if it's a daily quota (not just per-minute)
                    if "PerDay" in err_str or "per_day" in err_str.lower():
                        print(f"  Daily quota exhausted for {current_model}, trying next model...")
                        break  # Move to next model
                    wait = delay * (attempt + 1)
                    print(f"  Rate limited on {current_model}, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    print(f"  Error: {err_str}")
                    if attempt < max_retries - 1:
                        time.sleep(delay)
                    else:
                        break  # Try next model
    
    raise RuntimeError(f"All models exhausted ({', '.join(models_to_try)}). Try again later.")


# Module-level query dispatcher — set by main() based on --api flag
_llm_query = None  # Will be set to query_gemini or query_groq wrapper


# ── Seed Expansion & Analogy Generation ────────────────────────────────────

def generate_scenario_from_seed(client, domain_id: str, seed: dict) -> dict:
    """Use LLM to expand a minimal seed (item_id + title) into a full scenario."""
    prompt = f"""You are creating a benchmark scenario about a real-world operational challenge.

DOMAIN: {domain_id}
TOPIC: {seed['title']}

Generate a COMPLETE scenario structure. Output a single valid JSON object matching this schema EXACTLY:

{{
  "item_id": "{seed['item_id']}",
  "title": "{seed['title']}",
  "source_facts": [
    "<fact 1: a specific quantitative claim with a plausible citation in parentheses>",
    "<fact 2: ...>",
    "<fact 3: ...>",
    "<fact 4: ...>",
    "<fact 5: ...>"
  ],
  "latent_problems": [
    {{
      "difficulty": "obvious",
      "category": "<resource_mismatch | incentive_misalignment | feedback_loop | information_asymmetry | coordination_failure | temporal_mismatch>",
      "description": "<1-2 sentences: a structural problem that is relatively easy to spot>",
      "evidence_indices": [0, 1]
    }},
    {{
      "difficulty": "moderate",
      "category": "<category>",
      "description": "<1-2 sentences: a problem requiring some inference>",
      "evidence_indices": [2, 3]
    }},
    {{
      "difficulty": "subtle",
      "category": "<category>",
      "description": "<2-3 sentences: a non-obvious systemic problem requiring deep structural reasoning>",
      "evidence_indices": [1, 3, 4]
    }}
  ],
  "control_details": [
    "<true-but-irrelevant detail 1>",
    "<true-but-irrelevant detail 2>"
  ],
  "source_notes": "<brief description of real-world sources the facts are grounded in>"
}}

Requirements:
- source_facts MUST contain exactly 5 specific, quantitative facts with plausible citations
- Each fact should mention specific numbers, percentages, dates, or organizations
- latent_problems MUST have exactly 3 items at obvious/moderate/subtle difficulty
- evidence_indices MUST reference valid indices (0-4) into source_facts
- Categories should be structurally accurate for the problem described

Output ONLY the JSON object. No markdown fences, no commentary."""

    last_err = None
    for attempt in range(3):
        if attempt > 0:
            print(f"    SEED: Retry {attempt+1}/3...")
        raw = _llm_query(client, prompt)

        # Clean and parse
        clean = raw.strip()
        if clean.startswith("```"):
            clean = "\n".join(clean.split("\n")[1:])
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        clean = clean.strip()

        # Try to fix common JSON issues
        clean = re.sub(r',\s*}', '}', clean)   # trailing comma before }
        clean = re.sub(r',\s*]', ']', clean)   # trailing comma before ]

        try:
            scenario = json.loads(clean)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', clean, re.DOTALL)
            if match:
                fixed = match.group()
                fixed = re.sub(r',\s*}', '}', fixed)
                fixed = re.sub(r',\s*]', ']', fixed)
                try:
                    scenario = json.loads(fixed)
                except json.JSONDecodeError as e:
                    last_err = e
                    time.sleep(3)
                    continue
            else:
                last_err = RuntimeError(f"No JSON found in response for {seed['item_id']}")
                time.sleep(3)
                continue

        # Ensure required fields
        scenario['item_id'] = seed['item_id']
        scenario['title'] = seed['title']
        if 'source_notes' not in scenario:
            scenario['source_notes'] = ""
        if 'source_facts' not in scenario:
            scenario['source_facts'] = []
        if 'latent_problems' not in scenario:
            scenario['latent_problems'] = []
        if 'control_details' not in scenario:
            scenario['control_details'] = []
        return scenario

    raise RuntimeError(f"Failed to parse scenario JSON for {seed['item_id']} after 3 attempts: {last_err}")


ALL_DOMAIN_IDS = [
    "healthcare_operations", "urban_transportation", "education_systems",
    "agricultural_supply_chains", "software_engineering_orgs", "legal_proceedings",
    "emergency_disaster_response", "retail_logistics", "energy_grid_management",
    "scientific_peer_review", "financial_regulation", "ecology_evolutionary_biology",
    "supply_chain_logistics"
]


def generate_cross_domain_analogies(client, domain_id: str, problem_statement: str,
                                     scenario_title: str, item_id: str) -> list:
    """Generate near/medium/far cross-domain analogies for a problem using LLM."""

    other_domains = [d for d in ALL_DOMAIN_IDS if d != domain_id]

    prompt = f"""You are an expert in cross-domain analogical reasoning.

Given this problem, generate 3 structural analogies from OTHER domains at different distances.

PROBLEM DOMAIN: {domain_id}
PROBLEM TITLE: {scenario_title}
PROBLEM STATEMENT:
{problem_statement}

Generate exactly 3 analogies at these structural distances:
- "near": From a structurally SIMILAR domain (obvious parallel)
- "medium": From a MODERATELY DIFFERENT domain (requires some abstraction)
- "far": From a VERY DIFFERENT domain (surprising but valid structural parallel)

Available domains to draw from: {json.dumps(other_domains)}
Each analogy MUST use a DIFFERENT domain.

Output as a JSON array of exactly 3 objects:
[
  {{
    "distance": "near",
    "source_domain": "<domain from list above>",
    "description": "<2-3 sentence description of the analogous situation>",
    "structural_correspondences": [
      {{
        "source_element": "<element in the analogy domain>",
        "target_element": "<corresponding element in {domain_id}>",
        "relationship_type": "<process_dynamic|causal_mechanism|functional_role|structural_position>",
        "explanation": "<why this mapping is structural, not surface similarity>"
      }}
    ]
  }},
  {{
    "distance": "medium",
    "source_domain": "...",
    "description": "...",
    "structural_correspondences": [...]
  }},
  {{
    "distance": "far",
    "source_domain": "...",
    "description": "...",
    "structural_correspondences": [...]
  }}
]

Each analogy should have 3-4 structural_correspondences.
Output ONLY the JSON array. No markdown fences, no commentary."""

    raw = _llm_query(client, prompt)

    clean = raw.strip()
    if clean.startswith("```"):
        clean = "\n".join(clean.split("\n")[1:])
    if clean.endswith("```"):
        clean = clean.rsplit("```", 1)[0]
    clean = clean.strip()

    try:
        analogies = json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', clean, re.DOTALL)
        if match:
            try:
                analogies = json.loads(match.group())
            except json.JSONDecodeError:
                print(f"    WARNING: Failed to parse analogies for {item_id}")
                return []
        else:
            print(f"    WARNING: Failed to parse analogies for {item_id}")
            return []

    # Build gold_analogies in expected format
    gold_analogies = []
    for i, a in enumerate(analogies):
        distance = a.get('distance', ['near', 'medium', 'far'][i] if i < 3 else 'medium')
        correspondences = a.get('structural_correspondences', [])

        mappings = []
        for sc in correspondences:
            mappings.append({
                "source_element": sc.get("source_element", ""),
                "target_element": sc.get("target_element", ""),
                "relationship_type": sc.get("relationship_type", "structural_position"),
                "explanation": sc.get("explanation", "")
            })

        gold_analogies.append({
            "analogy_id": f"{item_id}_a{i+1}",
            "source_domain": a.get('source_domain', 'unknown'),
            "source_description": a.get('description', ''),
            "distance": distance,
            "structural_mappings": mappings,
            "documented_source": "LLM-generated structural analogy",
            "explanatory_power": f"Transfers structural insights from {a.get('source_domain', 'unknown')} to {domain_id}."
        })

    return gold_analogies


# ── Item Generation Functions ──────────────────────────────────────────────

def generate_task1_vignette(client, domain_id: str, scenario: dict) -> dict:
    """Generate a Task 1 vignette from source material."""
    prompt = f"""You are an expert in {scenario.get('title', domain_id)}. 
Generate a realistic ~300-word scenario vignette for a benchmark testing whether 
AI models can discover latent operational problems from descriptive text.

SOURCE FACTS (use these as the factual basis — cite/paraphrase, don't copy):
{json.dumps(scenario['source_facts'], indent=2)}

LATENT PROBLEMS TO EMBED (make these discoverable from the text but don't state them explicitly):
{json.dumps(scenario['latent_problems'], indent=2)}

CONTROL DETAILS (include these as true-but-irrelevant details that might distract):
{json.dumps(scenario['control_details'], indent=2)}

Write the vignette as a neutral, third-person description of the system/situation.
Include specific numbers and details from the source facts.
Embed clues to the latent problems through the factual details, but do NOT
explicitly name or diagnose the problems.
Include the control details naturally.

Output ONLY the vignette text (no headers, no meta-commentary)."""

    text = _llm_query(client, prompt)
    
    # Build the structured JSON item
    latent_problems = []
    for i, lp in enumerate(scenario['latent_problems']):
        evidence = [scenario['source_facts'][idx] for idx in lp['evidence_indices']
                    if idx < len(scenario['source_facts'])]
        latent_problems.append({
            "problem_id": f"{scenario['item_id']}_p{i+1}",
            "description": lp['description'],
            "evidence": evidence,
            "difficulty": lp['difficulty'],
            "category": lp['category']
        })

    return {
        "vignette_id": scenario['item_id'],
        "domain": domain_id,
        "title": scenario['title'],
        "scenario_text": text.strip(),
        "word_count": len(text.strip().split()),
        "latent_problems": latent_problems,
        "control_details": scenario['control_details'],
        "source_notes": scenario['source_notes']
    }


def generate_task2_problem(client, domain_id: str, scenario: dict) -> dict:
    """Generate a Task 2 analogical mapping problem from source material."""
    
    # Build the problem statement from the scenario's latent problems
    problem_desc = scenario['latent_problems'][0]['description']  # Use the primary problem
    
    prompt = f"""You are an expert in cross-domain analogical reasoning.
Given this real-world problem, write a concise problem statement (~150 words) that:
1. Describes the core structural challenge (not just symptoms)
2. Identifies the abstract structural pattern (queuing, feedback loop, commons dilemma, etc.)
3. Is specific enough to ground analogies but abstract enough to map across domains

DOMAIN: {domain_id}
TITLE: {scenario['title']}
SOURCE FACTS:
{json.dumps(scenario['source_facts'], indent=2)}

KEY STRUCTURAL PROBLEMS:
{json.dumps([lp['description'] for lp in scenario['latent_problems']], indent=2)}

Output ONLY the problem statement text."""

    problem_text = _llm_query(client, prompt)
    
    # Build analogies from pre-specified cross-domain mappings
    gold_analogies = []
    if 'cross_domain_analogies' in scenario:
        for distance, analogy_info in scenario['cross_domain_analogies'].items():
            analogy_prompt = f"""Write detailed structural mappings for this cross-domain analogy.

TARGET PROBLEM (in {domain_id}):
{problem_text.strip()}

SOURCE DOMAIN: {analogy_info['domain']}
SOURCE DESCRIPTION: {analogy_info['description']}
KEY MAPPINGS TO DEVELOP: {json.dumps(analogy_info['key_mappings'])}

For each key mapping, provide:
- source_element: What it is in the source domain
- target_element: What it maps to in the target domain  
- relationship_type: One of [process_dynamic, causal_mechanism, functional_role, structural_position]
- explanation: Why this mapping is structural (not surface)

Output as a JSON array of mapping objects. Output ONLY valid JSON."""

            mappings_text = _llm_query(client, analogy_prompt)
            
            # Parse mappings (best effort)
            try:
                # Clean up any markdown code fences
                clean = mappings_text.strip()
                if clean.startswith("```"):
                    clean = "\n".join(clean.split("\n")[1:])
                if clean.endswith("```"):
                    clean = clean.rsplit("```", 1)[0]
                mappings = json.loads(clean.strip())
            except json.JSONDecodeError:
                # Fallback: create mappings from key_mappings list
                mappings = [
                    {
                        "source_element": km,
                        "target_element": f"Corresponding element in {domain_id}",
                        "relationship_type": "structural_position",
                        "explanation": f"Structural mapping from {analogy_info['domain']} to {domain_id}"
                    }
                    for km in analogy_info['key_mappings']
                ]

            gold_analogies.append({
                "analogy_id": f"{scenario['item_id']}_a{len(gold_analogies)+1}",
                "source_domain": analogy_info['domain'],
                "source_description": analogy_info['description'],
                "distance": distance,
                "structural_mappings": mappings,
                "documented_source": scenario['source_notes'],
                "explanatory_power": f"Transfers structural insights from {analogy_info['domain']} to inform solutions for {scenario['title']}."
            })
            
            time.sleep(8)  # Rate limit delay

    else:
        # Auto-generate cross-domain analogies via LLM
        print(f"    Task 2: Auto-generating cross-domain analogies...")
        gold_analogies = generate_cross_domain_analogies(
            client, domain_id, problem_text.strip(),
            scenario['title'], scenario['item_id']
        )
        print(f"    Task 2: Generated {len(gold_analogies)} analogies")
        time.sleep(8)

    context = f"This problem exemplifies {scenario['latent_problems'][0]['category']} dynamics. "
    context += f"The scenario is grounded in: {scenario.get('source_notes', '')[:200]}..."
    
    return {
        "problem_id": scenario['item_id'],
        "domain": domain_id,
        "problem_statement": problem_text.strip(),
        "context": context,
        "gold_analogies": gold_analogies
    }


def generate_task3_item(client, domain_id: str, scenario: dict,
                        task2_data: dict) -> dict:
    """Generate a Task 3 synthesis item using the farthest analogy."""
    
    # Pick the far-distance analogy if available
    far_analogy = None
    for a in task2_data.get('gold_analogies', []):
        if a.get('distance') == 'far':
            far_analogy = a
            break
    if far_analogy is None and task2_data.get('gold_analogies'):
        far_analogy = task2_data['gold_analogies'][-1]
    
    if far_analogy is None:
        print(f"  WARNING: No analogies available for {scenario['item_id']}, skipping Task 3")
        return None

    # Generate rubric
    rubric_prompt = f"""Create a 4-dimension evaluation rubric for creative solutions that 
transfer insights from {far_analogy['source_domain']} to solve this problem:

PROBLEM: {task2_data['problem_statement']}

ANALOGY FROM {far_analogy['source_domain'].upper()}:
{far_analogy['source_description']}

For each dimension (structural_leverage, specificity, novelty, feasibility),
provide score descriptions for levels 1, 3, and 5.

- structural_leverage: How much the solution actually uses the structural 
  mappings from the analogy vs. just mentioning it superficially
- specificity: How concrete and detailed the proposed solution is
- novelty: How non-obvious the solution is compared to standard approaches
- feasibility: How realistic the solution is given real-world constraints

Output as a JSON array of 4 objects, each with: dimension, score_1, score_3, score_5.
Output ONLY valid JSON."""

    rubric_text = _llm_query(client, rubric_prompt)
    
    try:
        clean = rubric_text.strip()
        if clean.startswith("```"):
            clean = "\n".join(clean.split("\n")[1:])
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        rubric = json.loads(clean.strip())
    except json.JSONDecodeError:
        # Fallback rubric
        rubric = [
            {
                "dimension": "structural_leverage",
                "score_1": "Mentions the analogy superficially without using structural mappings.",
                "score_3": "Uses some structural mappings but doesn't exploit the full depth of the analogy.",
                "score_5": "Deeply leverages multiple structural mappings to derive solutions that couldn't be generated without the analogy."
            },
            {
                "dimension": "specificity",
                "score_1": "Vague suggestions without operational detail.",
                "score_3": "Some concrete elements but important details missing.",
                "score_5": "Detailed, implementable proposal a practitioner could evaluate."
            },
            {
                "dimension": "novelty",
                "score_1": "Standard solutions that don't require the analogical insight.",
                "score_3": "Some non-obvious elements derived from the cross-domain transfer.",
                "score_5": "Genuinely novel approach that practitioners would recognize as non-obvious."
            },
            {
                "dimension": "feasibility",
                "score_1": "Requires unrealistic changes or ignores critical constraints.",
                "score_3": "Conceptually feasible but requires significant investment/change.",
                "score_5": "Realistic, could be piloted within existing infrastructure."
            }
        ]

    return {
        "item_id": f"{scenario['item_id']}_synth",
        "problem_id": scenario['item_id'],
        "problem_statement": task2_data['problem_statement'],
        "gold_mapping": far_analogy,
        "evaluation_rubric": rubric
    }


# ── Dataset Builder ────────────────────────────────────────────────────────

def build_domain_items(client, domain_id: str, domain_data: dict,
                       tasks: list, dry_run: bool = False,
                       call_delay: float = 8.0):
    """Build all items for a single domain."""
    
    display = domain_data['display_name']
    scenarios = domain_data['scenarios']
    
    print(f"\n{'='*60}")
    print(f"  Building items for: {display} ({domain_id})")
    print(f"  Scenarios: {len(scenarios)}")
    print(f"  Tasks: {tasks}")
    print(f"{'='*60}")

    results = {'task1': [], 'task2': [], 'task3': []}
    
    for scenario in scenarios:
        item_id = scenario['item_id']
        print(f"\n  Processing: {item_id} — {scenario['title']}")

        # ── Expand seed if needed ──
        if 'source_facts' not in scenario or not scenario.get('source_facts'):
            cache_path = DATA_DIR / "scenarios_cache" / f"{item_id}.json"
            if cache_path.exists():
                print(f"    Loading cached expanded scenario...")
                with open(cache_path) as f:
                    scenario = json.load(f)
            elif dry_run:
                print(f"    SEED: Would expand via LLM (dry run)")
                continue
            else:
                print(f"    SEED: Expanding via LLM...")
                try:
                    scenario = generate_scenario_from_seed(client, domain_id, scenario)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(cache_path, 'w') as f:
                        json.dump(scenario, f, indent=2)
                    n_facts = len(scenario.get('source_facts', []))
                    n_probs = len(scenario.get('latent_problems', []))
                    print(f"    SEED: Expanded ({n_facts} facts, {n_probs} problems)")
                    time.sleep(call_delay)
                except Exception as e:
                    print(f"    SEED: FAILED to expand — {e}")
                    print(f"    Skipping this item...")
                    continue
        
        # ── Task 1: Problem Discovery Vignette ──
        if 1 in tasks:
            out_path = DATA_DIR / "task1_problem_discovery" / "vignettes" / f"{item_id}.json"
            if out_path.exists():
                print(f"    Task 1: SKIP (exists)")
                with open(out_path) as f:
                    results['task1'].append(json.load(f))
            elif dry_run:
                print(f"    Task 1: DRY RUN (would generate)")
            else:
                print(f"    Task 1: Generating vignette...")
                try:
                    vignette = generate_task1_vignette(client, domain_id, scenario)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, 'w') as f:
                        json.dump(vignette, f, indent=2)
                    print(f"    Task 1: SAVED -> {out_path.name} ({vignette['word_count']} words)")
                    results['task1'].append(vignette)
                    time.sleep(call_delay)
                except RuntimeError as e:
                    print(f"    Task 1: FAILED — {e}")
                    print(f"    Continuing with remaining items...")

        # ── Task 2: Analogical Mapping ──
        if 2 in tasks:
            out_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{item_id}.json"
            if out_path.exists():
                print(f"    Task 2: SKIP (exists)")
                with open(out_path) as f:
                    results['task2'].append(json.load(f))
            elif dry_run:
                print(f"    Task 2: DRY RUN (would generate)")
            else:
                print(f"    Task 2: Generating analogical mapping...")
                try:
                    problem = generate_task2_problem(client, domain_id, scenario)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, 'w') as f:
                        json.dump(problem, f, indent=2)
                    n_analogies = len(problem.get('gold_analogies', []))
                    print(f"    Task 2: SAVED -> {out_path.name} ({n_analogies} analogies)")
                    results['task2'].append(problem)
                    time.sleep(call_delay)
                except RuntimeError as e:
                    print(f"    Task 2: FAILED — {e}")
                    print(f"    Continuing with remaining items...")

        # ── Task 3: Generative Synthesis ──
        if 3 in tasks:
            out_path = DATA_DIR / "task3_generative_synthesis" / "items" / f"{item_id}.json"
            # Need Task 2 data first
            t2_path = DATA_DIR / "task2_analogical_mapping" / "problems" / f"{item_id}.json"
            if out_path.exists():
                print(f"    Task 3: SKIP (exists)")
                with open(out_path) as f:
                    results['task3'].append(json.load(f))
            elif not t2_path.exists():
                print(f"    Task 3: SKIP (need Task 2 first)")
            elif dry_run:
                print(f"    Task 3: DRY RUN (would generate)")
            else:
                with open(t2_path) as f:
                    task2_data = json.load(f)
                print(f"    Task 3: Generating synthesis item...")
                try:
                    item = generate_task3_item(client, domain_id, scenario, task2_data)
                    if item:
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(out_path, 'w') as f:
                            json.dump(item, f, indent=2)
                        print(f"    Task 3: SAVED -> {out_path.name}")
                        results['task3'].append(item)
                        time.sleep(call_delay)
                except RuntimeError as e:
                    print(f"    Task 3: FAILED — {e}")
                    print(f"    Continuing with remaining items...")

    return results


def update_metadata(tasks: list):
    """Update metadata.json files with new item counts."""
    for task_num in tasks:
        if task_num == 1:
            folder = DATA_DIR / "task1_problem_discovery"
            items_dir = folder / "vignettes"
        elif task_num == 2:
            folder = DATA_DIR / "task2_analogical_mapping"
            items_dir = folder / "problems"
        elif task_num == 3:
            folder = DATA_DIR / "task3_generative_synthesis"
            items_dir = folder / "items"
        else:
            continue

        items = list(items_dir.glob("*.json"))
        domains = set()
        for item_path in items:
            with open(item_path) as f:
                data = json.load(f)
                domain_key = 'domain' if 'domain' in data else None
                if domain_key:
                    domains.add(data[domain_key])

        meta_path = folder / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
        else:
            meta = {}

        meta['total_items'] = len(items)
        meta['domains'] = sorted(domains)
        meta['last_updated'] = datetime.now().isoformat()
        meta['items'] = sorted([p.stem for p in items])

        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"  Task {task_num} metadata: {len(items)} items across {len(domains)} domains")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build CreativeTransferBench dataset from external sources"
    )
    parser.add_argument("--task", default="all",
                       help="Task to generate: 1, 2, 3, or 'all'")
    parser.add_argument("--domain", default="all",
                       help="Domain to generate: domain_id or 'all'")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be generated without making API calls")
    parser.add_argument("--call-delay", type=float, default=8.0,
                       help="Delay between API calls in seconds (default: 8)")
    parser.add_argument("--api", type=str, default="groq", choices=["gemini", "groq"],
                       help="API provider to use: 'groq' (default, 1000 req/day free) or 'gemini' (20 req/day free)")
    parser.add_argument("--groq-model", type=str, default="llama-3.3-70b-versatile",
                       help="Groq model to use (default: llama-3.3-70b-versatile)")
    parser.add_argument("--list-domains", action="store_true",
                       help="List available domains and exit")
    parser.add_argument("--list-items", action="store_true",
                       help="List existing items and exit")
    parser.add_argument("--backfill-analogies", action="store_true",
                       help="Backfill missing gold_analogies for existing Task 2 items")

    args = parser.parse_args()

    # ── Merge scenario seeds into DOMAIN_SOURCES ──
    try:
        from scenario_seeds import SCENARIO_SEEDS
    except ImportError:
        # Try relative import path
        seed_path = Path(__file__).parent / "scenario_seeds.py"
        if seed_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("scenario_seeds", seed_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            SCENARIO_SEEDS = mod.SCENARIO_SEEDS
        else:
            SCENARIO_SEEDS = {}

    # Load domain taxonomy for display names
    taxonomy_path = DATA_DIR / "domain_taxonomy.json"
    domain_display_names = {}
    if taxonomy_path.exists():
        with open(taxonomy_path) as f:
            tax = json.load(f)
            for d in tax.get('domains', []):
                domain_display_names[d['domain_id']] = d['display_name']

    # Merge seeds into DOMAIN_SOURCES
    for domain_id, seeds in SCENARIO_SEEDS.items():
        if domain_id not in DOMAIN_SOURCES:
            display = domain_display_names.get(domain_id, domain_id.replace('_', ' ').title())
            DOMAIN_SOURCES[domain_id] = {
                "display_name": display,
                "scenarios": []
            }
        existing_ids = {s['item_id'] for s in DOMAIN_SOURCES[domain_id]['scenarios']}
        for seed in seeds:
            if seed['item_id'] not in existing_ids:
                DOMAIN_SOURCES[domain_id]['scenarios'].append(seed)

    # ── List modes ──
    if args.list_domains:
        print("\nAvailable domains in DOMAIN_SOURCES:")
        for did, data in DOMAIN_SOURCES.items():
            n = len(data['scenarios'])
            print(f"  {did:30s}  {data['display_name']:30s}  ({n} scenarios)")
        print(f"\nTotal: {sum(len(d['scenarios']) for d in DOMAIN_SOURCES.values())} scenarios")
        return

    if args.list_items:
        print("\nExisting dataset items:")
        for task_num, (folder_name, subfolder) in enumerate([
            ("task1_problem_discovery", "vignettes"),
            ("task2_analogical_mapping", "problems"),
            ("task3_generative_synthesis", "items"),
        ], 1):
            items_dir = DATA_DIR / folder_name / subfolder
            items = sorted(items_dir.glob("*.json"))
            print(f"\n  Task {task_num} ({folder_name}): {len(items)} items")
            for p in items:
                print(f"    {p.stem}")
        return

    # ── Parse task selection ──
    if args.task == "all":
        tasks = [1, 2, 3]
    else:
        tasks = [int(t.strip()) for t in args.task.split(",")]

    # ── Parse domain selection ──
    if args.domain == "all":
        domains = list(DOMAIN_SOURCES.keys())
    else:
        domains = [d.strip() for d in args.domain.split(",")]
        for d in domains:
            if d not in DOMAIN_SOURCES:
                print(f"ERROR: Unknown domain '{d}'. Use --list-domains to see options.")
                sys.exit(1)

    # ── Initialize client ──
    client = None
    query_fn = None
    if not args.dry_run:
        global _llm_query
        if args.api == "groq":
            client = get_groq_client()
            _groq_model = args.groq_model
            def _groq_dispatcher(client, prompt, **kwargs):
                return query_groq(client, prompt, model=_groq_model)
            _llm_query = _groq_dispatcher
            api_label = f"Groq ({_groq_model})"
        else:
            client = get_gemini_client()
            _llm_query = lambda c, p, **kw: query_gemini(c, p, **kw)
            api_label = "Google Gemini"
    else:
        api_label = "DRY RUN"

    print("=" * 60)
    print("  CreativeTransferBench Dataset Builder")
    print(f"  API: {api_label}")
    print(f"  Tasks: {tasks}")
    print(f"  Domains: {domains}")
    print(f"  Dry run: {args.dry_run}")
    print(f"  Call delay: {args.call_delay}s")
    print(f"  Total scenarios: {sum(len(DOMAIN_SOURCES[d]['scenarios']) for d in domains)}")
    print("=" * 60)

    # ── Backfill analogies mode ──
    if args.backfill_analogies:
        print("\n=== BACKFILLING MISSING ANALOGIES ===")
        t2_dir = DATA_DIR / "task2_analogical_mapping" / "problems"
        backfilled = 0
        for t2_path in sorted(t2_dir.glob("*.json")):
            with open(t2_path) as f:
                t2_data = json.load(f)
            if t2_data.get('gold_analogies'):
                print(f"  {t2_path.stem}: SKIP (has {len(t2_data['gold_analogies'])} analogies)")
                continue
            domain = t2_data.get('domain', '')
            title = t2_path.stem  # Use as fallback title
            problem = t2_data.get('problem_statement', '')
            if not problem:
                print(f"  {t2_path.stem}: SKIP (no problem statement)")
                continue
            print(f"  {t2_path.stem}: Generating analogies...")
            analogies = generate_cross_domain_analogies(
                client, domain, problem, title, t2_path.stem
            )
            t2_data['gold_analogies'] = analogies
            with open(t2_path, 'w') as f:
                json.dump(t2_data, f, indent=2)
            print(f"  {t2_path.stem}: SAVED {len(analogies)} analogies")
            backfilled += 1
            time.sleep(args.call_delay)
        print(f"\n  Backfilled analogies for {backfilled} items.")
        # Also generate Task 3 for newly-analogized items
        print("\n=== GENERATING TASK 3 FOR BACKFILLED ITEMS ===")
        t3_generated = 0
        for t2_path in sorted(t2_dir.glob("*.json")):
            item_id = t2_path.stem
            t3_path = DATA_DIR / "task3_generative_synthesis" / "items" / f"{item_id}.json"
            if t3_path.exists():
                continue
            with open(t2_path) as f:
                t2_data = json.load(f)
            if not t2_data.get('gold_analogies'):
                continue
            # Find scenario data
            domain = t2_data.get('domain', '')
            scenario_cache = DATA_DIR / "scenarios_cache" / f"{item_id}.json"
            scenario = None
            if scenario_cache.exists():
                with open(scenario_cache) as f:
                    scenario = json.load(f)
            else:
                # Try to find in DOMAIN_SOURCES
                for did, dd in DOMAIN_SOURCES.items():
                    for s in dd['scenarios']:
                        if s['item_id'] == item_id and s.get('source_facts'):
                            scenario = s
                            break
            if scenario is None:
                print(f"  {item_id}: SKIP Task 3 (no scenario data)")
                continue
            print(f"  {item_id}: Generating Task 3...")
            try:
                item = generate_task3_item(client, domain, scenario, t2_data)
                if item:
                    t3_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(t3_path, 'w') as f:
                        json.dump(item, f, indent=2)
                    print(f"  {item_id}: SAVED Task 3")
                    t3_generated += 1
                    time.sleep(args.call_delay)
            except Exception as e:
                print(f"  {item_id}: Task 3 FAILED — {e}")
        print(f"\n  Generated {t3_generated} new Task 3 items.")
        update_metadata([2, 3])
        return

    # ── Build items ──
    all_results = {}
    for domain_id in domains:
        domain_data = DOMAIN_SOURCES[domain_id]
        results = build_domain_items(
            client, domain_id, domain_data, tasks,
            dry_run=args.dry_run, call_delay=args.call_delay
        )
        all_results[domain_id] = results

    # ── Update metadata ──
    if not args.dry_run:
        print(f"\nUpdating metadata...")
        update_metadata(tasks)

    # ── Summary ──
    print(f"\n{'='*60}")
    print("  DATASET BUILD SUMMARY")
    print(f"{'='*60}")
    total_items = 0
    for domain_id, results in all_results.items():
        for task_key, items in results.items():
            total_items += len(items)
    print(f"  New items generated: {total_items}")
    
    # Count all existing items
    for task_num, (folder_name, subfolder) in enumerate([
        ("task1_problem_discovery", "vignettes"),
        ("task2_analogical_mapping", "problems"),
        ("task3_generative_synthesis", "items"),
    ], 1):
        items_dir = DATA_DIR / folder_name / subfolder
        items = list(items_dir.glob("*.json"))
        print(f"  Task {task_num} total items: {len(items)}")
    
    print(f"\nDone.")


if __name__ == "__main__":
    main()
