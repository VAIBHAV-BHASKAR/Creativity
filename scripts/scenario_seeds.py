"""
scenario_seeds.py — Compact scenario seeds for all 13 domains.

Each seed specifies only item_id + title.  build_dataset.py expands
each seed into a full scenario (source_facts, latent_problems, etc.)
via LLM before generating benchmark items.

Target: ~6 items per domain × 13 domains ≈ 78 total items.
"""

SCENARIO_SEEDS = {

    # ── Domains already in DOMAIN_SOURCES (need 3 more each) ────────────

    "energy_grid_management": [
        {"item_id": "energy_004", "title": "Grid Cybersecurity Vulnerabilities and Attack Surface Growth"},
        {"item_id": "energy_005", "title": "Energy Storage Integration and Renewable Curtailment Waste"},
        {"item_id": "energy_006", "title": "Cross-Border Electricity Trading and Regulatory Mismatch"},
    ],

    "financial_regulation": [
        {"item_id": "finance_004", "title": "Cryptocurrency Market Manipulation and Regulatory Gaps"},
        {"item_id": "finance_005", "title": "Algorithmic Trading Flash Crashes and Circuit Breaker Design"},
        {"item_id": "finance_006", "title": "Anti-Money Laundering Compliance Burden on Small Banks"},
    ],

    "ecology_evolutionary_biology": [
        {"item_id": "ecology_004", "title": "Coral Reef Bleaching Cascades and Thermal Stress Thresholds"},
        {"item_id": "ecology_005", "title": "Pollinator Network Decline and Agricultural Dependency"},
        {"item_id": "ecology_006", "title": "Invasive Species Disruption and Native Ecosystem Collapse"},
    ],

    "supply_chain_logistics": [
        {"item_id": "supply_004", "title": "Container Shipping Port Congestion and Global Trade Delays"},
        {"item_id": "supply_005", "title": "Semiconductor Supply Chain Geographic Concentration Risk"},
        {"item_id": "supply_006", "title": "Pharmaceutical Cold Chain Failures in Developing Countries"},
    ],

    "agricultural_supply_chains": [
        {"item_id": "agriculture_004", "title": "Post-Harvest Food Waste in Developing Country Supply Chains"},
        {"item_id": "agriculture_005", "title": "Smallholder Farmer Market Access and Middleman Exploitation"},
        {"item_id": "agriculture_006", "title": "Monoculture Vulnerability and Crop Diversification Barriers"},
    ],

    "scientific_peer_review": [
        {"item_id": "peerreview_002", "title": "Replication Crisis and Publication Bias in Biomedical Research"},
        {"item_id": "peerreview_003", "title": "Predatory Journal Proliferation and Quality Control Erosion"},
        {"item_id": "peerreview_004", "title": "Interdisciplinary Research Evaluation Challenges"},
        {"item_id": "peerreview_005", "title": "Preprint Server Adoption and Dual Publication Concerns"},
        {"item_id": "peerreview_006", "title": "Reviewer-Author Conflicts of Interest and Bias"},
    ],

    # ── Domains with 1 hand-crafted item (need 5 more each) ────────────

    "healthcare_operations": [
        {"item_id": "healthcare_002", "title": "Surgical Suite Scheduling and Operating Room Underutilization"},
        {"item_id": "healthcare_003", "title": "Hospital Bed Management and Patient Boarding Crises"},
        {"item_id": "healthcare_004", "title": "Nurse Staffing Ratios and Patient Safety Outcomes"},
        {"item_id": "healthcare_005", "title": "Clinical Laboratory Turnaround Time Delays"},
        {"item_id": "healthcare_006", "title": "Emergency Department Overcrowding and Ambulance Diversion"},
    ],

    "urban_transportation": [
        {"item_id": "transportation_002", "title": "Last-Mile Transit Connectivity Gaps in Suburban Areas"},
        {"item_id": "transportation_003", "title": "Ride-Sharing Platform Effects on Public Transit Ridership"},
        {"item_id": "transportation_004", "title": "Traffic Signal Coordination Failures and Congestion Cascading"},
        {"item_id": "transportation_005", "title": "Urban Freight Delivery Conflicts with Passenger Transit"},
        {"item_id": "transportation_006", "title": "Cycling Infrastructure Adoption Barriers and Safety"},
    ],

    "education_systems": [
        {"item_id": "education_002", "title": "Teacher Retention Crisis in High-Poverty Schools"},
        {"item_id": "education_003", "title": "Standardized Testing Misalignment with Learning Objectives"},
        {"item_id": "education_004", "title": "Digital Divide in Remote Learning Adoption"},
        {"item_id": "education_005", "title": "Grade Inflation and Credential Devaluation in Higher Education"},
        {"item_id": "education_006", "title": "Special Education Resource Allocation and Identification Bias"},
    ],

    # ── Domains with 0 items (need 6 each) ─────────────────────────────

    "software_engineering_orgs": [
        {"item_id": "software_001", "title": "Technical Debt Accumulation and Development Velocity Decline"},
        {"item_id": "software_002", "title": "Microservices Communication Overhead and Distributed Debugging"},
        {"item_id": "software_003", "title": "Code Review Bottlenecks and Team Productivity Loss"},
        {"item_id": "software_004", "title": "Alert Fatigue in Production Monitoring Systems"},
        {"item_id": "software_005", "title": "CI/CD Pipeline Reliability and Deployment Failure Cascades"},
        {"item_id": "software_006", "title": "Knowledge Silos and Bus Factor Risk in Engineering Teams"},
    ],

    "legal_proceedings": [
        {"item_id": "legal_001", "title": "Criminal Case Backlog and Pretrial Detention Overcrowding"},
        {"item_id": "legal_002", "title": "E-Discovery Document Explosion in Complex Litigation"},
        {"item_id": "legal_003", "title": "Plea Bargaining Pressure and Wrongful Conviction Risk"},
        {"item_id": "legal_004", "title": "Legal Aid Access Gap for Low-Income Defendants"},
        {"item_id": "legal_005", "title": "Appellate Court Bottlenecks and Precedent Inconsistency"},
        {"item_id": "legal_006", "title": "Patent Examination Backlog and Innovation Uncertainty"},
    ],

    "emergency_disaster_response": [
        {"item_id": "emergency_001", "title": "Multi-Agency Coordination Failure During Urban Flooding"},
        {"item_id": "emergency_002", "title": "Evacuation Logistics for Vulnerable and Mobility-Impaired Populations"},
        {"item_id": "emergency_003", "title": "Communication Infrastructure Collapse During Natural Disasters"},
        {"item_id": "emergency_004", "title": "Humanitarian Supply Chain Disruption in Conflict Zones"},
        {"item_id": "emergency_005", "title": "Volunteer Surge Coordination and Spontaneous Helper Management"},
        {"item_id": "emergency_006", "title": "Post-Disaster Housing Reconstruction Delays and Equity Gaps"},
    ],

    "retail_logistics": [
        {"item_id": "retail_001", "title": "Last-Mile Delivery Cost Escalation in E-Commerce"},
        {"item_id": "retail_002", "title": "Returns Processing and Reverse Logistics Inefficiency"},
        {"item_id": "retail_003", "title": "Inventory Bullwhip Effect in Omnichannel Retail"},
        {"item_id": "retail_004", "title": "Cold Chain Integrity Failures for Perishable Goods"},
        {"item_id": "retail_005", "title": "Warehouse Labor Shortage and Automation Transition Challenges"},
        {"item_id": "retail_006", "title": "Demand Forecasting Errors During Seasonal Spikes"},
    ],
}
