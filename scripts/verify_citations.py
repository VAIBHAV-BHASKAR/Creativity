#!/usr/bin/env python3
"""
verify_citations.py — Automated Citation Verification for CreativeTransferBench

Checks whether the citations and source claims in dataset items are verifiable
by querying the Semantic Scholar API (free, no key needed) and doing structural
checks on referenced organizations, dates, and papers.

This addresses the core concern: LLM-expanded items may contain hallucinated
citations that look plausible but reference non-existent papers or fabricated
statistics.

Verification levels:
  Level 1: Structural — does the citation follow real citation patterns?
  Level 2: Entity — do the cited organizations/authors actually exist?
  Level 3: Paper — can the cited paper be found in Semantic Scholar?

Usage:
  python scripts/verify_citations.py
  python scripts/verify_citations.py --item agriculture_004
  python scripts/verify_citations.py --tier llm-expanded --export-csv citations.csv
"""

import argparse
import json
import re
import sys
import time
import csv
from pathlib import Path
from collections import defaultdict
from urllib.request import urlopen, Request
from urllib.parse import quote_plus
from urllib.error import URLError, HTTPError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ── Semantic Scholar API (free, 100 requests/5min) ─────────────────────────
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_DELAY = 3.5  # seconds between requests to respect rate limit

# ── Known Real Organizations ──────────────────────────────────────────────
KNOWN_ORGS = {
    # Government/regulatory
    "CAISO", "ERCOT", "FERC", "NERC", "SEC", "CFTC", "PUCT", "EIA", "EPA",
    "FAO", "WHO", "USDOT", "NCES", "NTSB", "OSHA", "CDC", "NIH", "NSF",
    "BIS", "FSB", "IOM", "FEMA", "DHS", "USDA",
    # International
    "OECD", "UNDP", "UNICEF", "WFP", "IFAD", "IMF", "World Bank", "ENTSO-E",
    "Bundesnetzagentur", "BMWi",
    # Research
    "NREL", "Fraunhofer", "RAND", "Brookings", "McKinsey", "BCG",
    # Standards
    "IEEE", "NIST", "ISO", "ANSI",
    # Academic publishers
    "Elsevier", "Springer", "Wiley", "Nature", "Science", "PNAS",
    "Lancet", "JAMA", "BMJ", "NEJM",
    # Data providers
    "CoinGecko", "Preqin", "Chainalysis", "Retraction Watch",
}

# ── Known Real Journals/Publications ──────────────────────────────────────
KNOWN_JOURNALS = {
    "Journal of Finance", "Annals of Emergency Medicine", "Energy Research",
    "Ecological Economics", "Scientometrics", "Social Science",
    "American Economic Review", "Quarterly Journal of Economics",
    "The Energy Journal", "JACR", "BMJ", "Nature", "Science",
    "Journal of the American Medical Association",
}


def extract_citation_claims(source_notes: str) -> list[dict]:
    """Extract individual citation claims from a source_notes string.
    
    Returns list of dicts with: 'raw', 'authors', 'year', 'title_fragment', 'org'
    """
    if not source_notes:
        return []
    
    claims = []
    
    # Pattern: "Author et al., Title, Journal, Year"
    author_cites = re.findall(
        r'([A-Z][a-z]+(?:\s(?:et\s+al\.?|and\s+[A-Z][a-z]+|&\s+[A-Z][a-z]+))?)'
        r'[,\s]+["\']?([^"\']+?)["\']?[,\s]+(\d{4})',
        source_notes
    )
    for author, title_frag, year in author_cites:
        claims.append({
            "raw": f"{author}, {title_frag}, {year}",
            "authors": author.strip(),
            "year": year,
            "title_fragment": title_frag.strip()[:100],
            "org": None,
            "type": "paper"
        })
    
    # Pattern: "ORG Report/Data, Year" or "(ORG, Year)"
    org_cites = re.findall(
        r'\(([A-Z][A-Za-z/\s]+?),?\s*(\d{4})\)',
        source_notes
    )
    for org, year in org_cites:
        org_clean = org.strip()
        claims.append({
            "raw": f"({org_clean}, {year})",
            "authors": None,
            "year": year,
            "title_fragment": None,
            "org": org_clean,
            "type": "org_report"
        })
    
    # Pattern: standalone "ORG data/report/analysis"
    standalone_orgs = re.findall(
        r'([A-Z]{2,}(?:/[A-Z]+)?)\s+(?:data|report|analysis|statistics|survey)',
        source_notes, re.IGNORECASE
    )
    for org in standalone_orgs:
        if org not in [c.get("org") for c in claims]:
            claims.append({
                "raw": f"{org} data/report",
                "authors": None,
                "year": None,
                "title_fragment": None,
                "org": org,
                "type": "org_data"
            })
    
    return claims


def verify_org(org_name: str) -> dict:
    """Check if an organization name matches a known real entity."""
    if not org_name:
        return {"verified": False, "method": "no_org"}
    
    # Direct match
    if org_name in KNOWN_ORGS:
        return {"verified": True, "method": "known_org_exact"}
    
    # Substring match
    for known in KNOWN_ORGS:
        if known.lower() in org_name.lower() or org_name.lower() in known.lower():
            return {"verified": True, "method": f"known_org_partial({known})"}
    
    return {"verified": False, "method": "unknown_org"}


def query_semantic_scholar(title_fragment: str, authors: str = None, year: str = None) -> dict:
    """Query Semantic Scholar API to verify a paper citation.
    
    Returns dict with 'found', 'n_results', 'best_match'
    """
    if not title_fragment or len(title_fragment) < 10:
        return {"found": False, "n_results": 0, "reason": "title too short"}
    
    # Build query
    query = title_fragment
    if authors:
        # Just use first author surname
        first_author = authors.split(",")[0].split(" and ")[0].split("et al")[0].strip()
        query = f"{first_author} {query}"
    
    params = f"query={quote_plus(query)}&limit=3&fields=title,year,authors,citationCount"
    if year:
        params += f"&year={year}"
    
    url = f"{S2_API}?{params}"
    
    try:
        req = Request(url, headers={"User-Agent": "CreativeTransferBench/1.0"})
        with urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
        
        results = data.get("data", [])
        if results:
            best = results[0]
            return {
                "found": True,
                "n_results": data.get("total", len(results)),
                "best_match": {
                    "title": best.get("title", ""),
                    "year": best.get("year"),
                    "citations": best.get("citationCount", 0),
                    "authors": [a.get("name", "") for a in best.get("authors", [])[:3]],
                }
            }
        else:
            return {"found": False, "n_results": 0, "reason": "no results"}
    
    except (URLError, HTTPError) as e:
        return {"found": False, "n_results": 0, "reason": f"API error: {str(e)[:50]}"}
    except Exception as e:
        return {"found": False, "n_results": 0, "reason": f"Error: {str(e)[:50]}"}


def verify_source_facts(facts: list[str]) -> dict:
    """Check if source fact claims contain verifiable specifics vs vague assertions."""
    results = []
    
    for fact in facts:
        checks = {
            "has_number": bool(re.search(r'\b\d+\.?\d*\s*%|\$[\d,]+|\b\d{2,}\b', fact)),
            "has_year": bool(re.search(r'\b(?:19|20)\d{2}\b', fact)),
            "has_org": bool(re.search(r'\b[A-Z]{2,}\b', fact)),
            "has_citation": bool(re.search(r'\([^)]*\d{4}[^)]*\)', fact)),
            "length": len(fact),
            "is_specific": False,
        }
        # A fact is "specific" if it has at least 2 of: number, year, org/citation
        specificity = sum([checks["has_number"], checks["has_year"], 
                          checks["has_org"] or checks["has_citation"]])
        checks["is_specific"] = specificity >= 2
        results.append(checks)
    
    n_specific = sum(1 for r in results if r["is_specific"])
    return {
        "per_fact": results,
        "n_facts": len(facts),
        "n_specific": n_specific,
        "specificity_rate": round(n_specific / max(len(facts), 1), 2)
    }


def verify_item(item_id: str, check_papers: bool = False, verbose: bool = False) -> dict:
    """Run full citation verification on a single item."""
    
    result = {
        "item_id": item_id,
        "provenance": "hand-authored" if int(item_id.split("_")[-1]) <= 3 else "llm-expanded",
        "citation_claims": [],
        "org_verifications": [],
        "paper_verifications": [],
        "source_fact_checks": None,
        "overall_score": 0,
        "issues": [],
    }
    
    # Load Task 1 item for source_notes
    t1_path = DATA_DIR / "task1_problem_discovery" / "vignettes" / f"{item_id}.json"
    if not t1_path.exists():
        result["issues"].append("Task 1 item not found")
        return result
    
    t1 = json.loads(t1_path.read_text(encoding='utf-8'))
    source_notes = t1.get("source_notes", "")
    
    # Also check the cached scenario for source_facts
    cache_path = DATA_DIR / "scenarios_cache" / f"{item_id}.json"
    source_facts = []
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding='utf-8'))
        source_facts = cached.get("source_facts", [])
    
    # 1. Extract and classify claims
    claims = extract_citation_claims(source_notes)
    result["citation_claims"] = claims
    
    if not claims and len(source_notes) < 20:
        result["issues"].append("No parseable citations in source_notes")
    
    # 2. Verify organizations
    for claim in claims:
        if claim.get("org"):
            org_check = verify_org(claim["org"])
            result["org_verifications"].append({
                "org": claim["org"],
                **org_check
            })
            if not org_check["verified"]:
                result["issues"].append(f"Unknown org: {claim['org']}")
    
    # 3. Verify papers via Semantic Scholar (if enabled)
    if check_papers:
        paper_claims = [c for c in claims if c["type"] == "paper" and c.get("title_fragment")]
        for claim in paper_claims[:3]:  # Limit to 3 per item to respect rate limits
            if verbose:
                print(f"    Checking: {claim['raw'][:60]}...")
            
            paper_check = query_semantic_scholar(
                claim["title_fragment"],
                claim.get("authors"),
                claim.get("year")
            )
            result["paper_verifications"].append({
                "claim": claim["raw"][:80],
                **paper_check
            })
            
            if not paper_check["found"]:
                result["issues"].append(f"Paper not found: {claim['raw'][:60]}")
            
            time.sleep(S2_DELAY)
    
    # 4. Check source facts specificity
    if source_facts:
        result["source_fact_checks"] = verify_source_facts(source_facts)
        if result["source_fact_checks"]["specificity_rate"] < 0.5:
            result["issues"].append(
                f"Low fact specificity: {result['source_fact_checks']['specificity_rate']}"
            )
    
    # 5. Overall score
    n_claims = max(len(claims), 1)
    n_orgs_verified = sum(1 for v in result["org_verifications"] if v.get("verified"))
    n_papers_found = sum(1 for v in result["paper_verifications"] if v.get("found"))
    
    org_score = n_orgs_verified / max(len(result["org_verifications"]), 1) if result["org_verifications"] else 0.5
    paper_score = n_papers_found / max(len(result["paper_verifications"]), 1) if result["paper_verifications"] else 0.5
    fact_score = result["source_fact_checks"]["specificity_rate"] if result["source_fact_checks"] else 0.5
    claim_density = min(len(claims) / 3, 1.0)  # Want at least 3 claims
    
    result["overall_score"] = round(
        (org_score * 3 + paper_score * 3 + fact_score * 2 + claim_density * 2) , 1
    )
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Verify citations in dataset items")
    parser.add_argument("--item", type=str, default=None,
                       help="Verify a single item by ID")
    parser.add_argument("--tier", choices=["hand-authored", "llm-expanded", "all"],
                       default="all", help="Which tier to check")
    parser.add_argument("--check-papers", action="store_true",
                       help="Query Semantic Scholar to verify paper citations (slow, rate-limited)")
    parser.add_argument("--export-csv", type=str, default=None,
                       help="Export results to CSV")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    
    print("=" * 70)
    print("  CreativeTransferBench CITATION VERIFICATION")
    print("=" * 70)
    
    # Collect items to check
    vignettes_dir = DATA_DIR / "task1_problem_discovery" / "vignettes"
    
    if args.item:
        item_ids = [args.item]
    else:
        item_ids = sorted([f.stem for f in vignettes_dir.glob("*.json")])
        if args.tier == "hand-authored":
            item_ids = [i for i in item_ids if int(i.split("_")[-1]) <= 3]
        elif args.tier == "llm-expanded":
            item_ids = [i for i in item_ids if int(i.split("_")[-1]) > 3]
    
    print(f"\n  Items to verify: {len(item_ids)}")
    if args.check_papers:
        est_time = len(item_ids) * 3 * S2_DELAY  # ~3 papers per item
        print(f"  Estimated time (with paper checks): ~{int(est_time)}s ({int(est_time/60)}min)")
    print()
    
    results = []
    for item_id in item_ids:
        if args.verbose:
            print(f"  Checking {item_id}...")
        result = verify_item(item_id, check_papers=args.check_papers, verbose=args.verbose)
        results.append(result)
        
        status = "✓" if result["overall_score"] >= 6 else "⚠" if result["overall_score"] >= 3 else "✗"
        if args.verbose or result["overall_score"] < 6:
            n_issues = len(result["issues"])
            print(f"  {status} {item_id} [{result['provenance']}] score={result['overall_score']}/10, issues={n_issues}")
            if result["issues"] and args.verbose:
                for iss in result["issues"][:3]:
                    print(f"      → {iss}")
    
    # Summary
    print(f"\n{'=' * 70}")
    print(f"  CITATION VERIFICATION SUMMARY")
    print(f"{'=' * 70}")
    
    for tier in ["hand-authored", "llm-expanded"]:
        tier_results = [r for r in results if r["provenance"] == tier]
        if not tier_results:
            continue
        avg_score = sum(r["overall_score"] for r in tier_results) / len(tier_results)
        n_good = sum(1 for r in tier_results if r["overall_score"] >= 6)
        n_bad = sum(1 for r in tier_results if r["overall_score"] < 3)
        print(f"\n  {tier.upper()} ({len(tier_results)} items):")
        print(f"    Avg score: {avg_score:.1f}/10")
        print(f"    Good (≥6): {n_good}")
        print(f"    Bad (<3):  {n_bad}")
    
    if args.check_papers:
        all_paper_checks = [v for r in results for v in r["paper_verifications"]]
        n_found = sum(1 for v in all_paper_checks if v.get("found"))
        print(f"\n  Paper verification: {n_found}/{len(all_paper_checks)} found on Semantic Scholar")
    
    # Export
    if args.export_csv:
        rows = []
        for r in results:
            rows.append({
                "item_id": r["item_id"],
                "provenance": r["provenance"],
                "overall_score": r["overall_score"],
                "n_claims": len(r["citation_claims"]),
                "n_orgs_verified": sum(1 for v in r["org_verifications"] if v.get("verified")),
                "n_papers_found": sum(1 for v in r["paper_verifications"] if v.get("found")),
                "fact_specificity": r["source_fact_checks"]["specificity_rate"] if r["source_fact_checks"] else "",
                "n_issues": len(r["issues"]),
                "top_issues": "; ".join(r["issues"][:3])
            })
        with open(args.export_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Exported to: {args.export_csv}")
    
    print()


if __name__ == "__main__":
    main()
