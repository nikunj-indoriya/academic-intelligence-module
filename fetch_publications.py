#!/usr/bin/env python3
"""
fetch_publications.py

Purpose
-------
Given minimal faculty metadata (name, institution, department, optional profile link),
this module attempts to find the correct author record and fetch a list of publications
(titles, abstracts, year, url) using multiple sources, prioritizing data quality.

Sources used:
1. Semantic Scholar Graph API (primary)
2. CrossRef works search (fallback)
3. Profile page scraping (final fallback)

Usage
-----
# From another module
from fetch_publications import fetch_prof_papers
author, papers = fetch_prof_papers("Jane Doe", affiliation="MIT", department="CS", top_k=30)

# CLI usage
python fetch_publications.py --name "Jane Doe" --affiliation "MIT" --top_k 20
"""

import os
import re
import json
import time
import argparse
from typing import List, Dict, Tuple, Optional

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote_plus

# Optional dependency for extracting abstracts from PDFs
try:
    import fitz  # PyMuPDF
    HAVE_PYMUPDF = True
except Exception:
    HAVE_PYMUPDF = False

# ----------------------
# Configuration & Globals
# ----------------------

SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1"
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")  # optional API key for higher rate limits

CACHE_DIR = ".pub_cache"                      # local cache for author and paper data
CACHE_TTL_SECONDS = 7 * 24 * 3600             # 7 days cache lifetime
DATA_PROFESSORS_DIR = os.path.join("data", "professors")

# Create a persistent requests session with retry logic for reliability
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_session = None

def get_session() -> requests.Session:
    """Initialize and return a requests session with retry configuration."""
    global _session
    if _session is None:
        s = requests.Session()
        retries = Retry(total=3, backoff_factor=0.8, status_forcelist=(500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retries))
        s.mount("http://", HTTPAdapter(max_retries=retries))
        _session = s
    return _session


def sanitize_filename(s: str) -> str:
    """Convert a string into a lowercase, underscore-safe filename."""
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "cache"


def ensure_dir(path: str):
    """Create directory if it does not exist."""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def read_cache(key: str) -> Optional[dict]:
    """Read cached result for a given key if it exists and is still valid."""
    ensure_dir(CACHE_DIR)
    path = os.path.join(CACHE_DIR, f"{sanitize_filename(key)}.json")
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    # Skip stale cache entries
    if time.time() - mtime > CACHE_TTL_SECONDS:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_cache_and_data(key: str, data: dict, name: str):
    """
    Save results both to cache (.pub_cache) and to data/professors/ for later reuse.
    Automatically tags each paper and author with a data source.
    """
    # Ensure every entry has a 'source' tag
    if "author" in data and data["author"] is not None:
        data["author"].setdefault("source", "unknown")

    if "papers" in data and isinstance(data["papers"], list):
        for p in data["papers"]:
            p.setdefault("source", "unknown")

    # Write to cache directory
    ensure_dir(CACHE_DIR)
    cache_path = os.path.join(CACHE_DIR, f"{sanitize_filename(key)}.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # Also save normalized version in data/professors/
    ensure_dir(DATA_PROFESSORS_DIR)
    clean_name = sanitize_filename(name)
    data_path = os.path.join(DATA_PROFESSORS_DIR, f"{clean_name}.json")
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved cache → {cache_path}")
    print(f"[INFO] Saved professor data → {data_path}")


# ----------------------
# Semantic Scholar API Helpers
# ----------------------

def _ss_headers():
    """Build headers for Semantic Scholar API requests, including optional API key."""
    headers = {"User-Agent": "AcademicMatchBot/1.0 (contact: your-email@example.com)"}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY
    return headers


def search_author_semanticscholar(name: str, limit: int = 5) -> List[dict]:
    """Search Semantic Scholar authors by name. Returns a list of author records."""
    session = get_session()
    url = f"{SEMANTIC_SCHOLAR_BASE}/author/search"
    params = {"query": name, "limit": limit, "fields": "name,affiliations,authorId,url,paperCount"}
    resp = session.get(url, params=params, headers=_ss_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json().get("data", [])


def get_author_papers_semanticscholar(author_id: str, limit: int = 50) -> List[dict]:
    """Fetch papers for a given author ID from Semantic Scholar Graph API."""
    session = get_session()
    url = f"{SEMANTIC_SCHOLAR_BASE}/author/{quote_plus(author_id)}/papers"
    params = {"limit": limit, "fields": "title,abstract,year,venue,url,externalIds"}
    resp = session.get(url, params=params, headers=_ss_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json().get("data", [])


# ----------------------
# CrossRef Fallback Search
# ----------------------

def search_works_crossref(author: str = None, query: str = None, rows: int = 20) -> List[dict]:
    """
    Query the CrossRef API for publications, used as a fallback when Semantic Scholar fails.
    May return partial or metadata-only records (not all have abstracts).
    """
    session = get_session()
    base = "https://api.crossref.org/works"
    params = {"rows": rows}
    if author:
        params["query.author"] = author
    if query:
        params["query.title"] = query
    params["mailto"] = "your-email@example.com"  # polite API use

    resp = session.get(base, params=params, timeout=30, headers={"User-Agent": "AcademicMatchBot/1.0"})
    resp.raise_for_status()
    items = resp.json().get("message", {}).get("items", [])

    # Normalize CrossRef response to our internal schema
    results = []
    for it in items:
        results.append({
            "title": it.get("title", [""])[0] if it.get("title") else "",
            "abstract": it.get("abstract", None),
            "year": (it.get("issued", {}).get("date-parts", [[None]])[0][0] if it.get("issued") else None),
            "url": it.get("URL"),
            "DOI": it.get("DOI")
        })
    return results


# ----------------------
# Profile Page Scraping
# ----------------------

def scrape_profile_for_publications(profile_url: str, max_items: int = 30) -> List[dict]:
    """
    Heuristic-based scraping of faculty profile pages.
    Attempts to detect 'Publications' sections and extract list items or links to papers.
    """
    session = get_session()
    try:
        resp = session.get(profile_url, timeout=20, headers={"User-Agent": "AcademicMatchBot/1.0"})
        resp.raise_for_status()
    except Exception as e:
        print(f"[scrape_profile_for_publications] failed to fetch {profile_url}: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    candidates = []

    # Look for sections titled 'Publications' or similar
    headings = soup.find_all(re.compile("^h[1-6]$"))
    for h in headings:
        if "publication" in (h.get_text() or "").lower():
            nxt = h.find_next_sibling()
            # Grab list items following the heading
            if nxt and nxt.name in ("ul", "ol"):
                for li in nxt.find_all("li"):
                    txt = li.get_text(separator=" ", strip=True)
                    a = li.find("a")
                    url = urljoin(profile_url, a["href"]) if a and a.get("href") else None
                    candidates.append({"title": txt, "url": url})
            # Also collect nearby links
            anchors = h.find_all_next("a", limit=20)
            for a in anchors:
                href = a.get("href")
                if href:
                    href = urljoin(profile_url, href)
                    text = (a.get_text() or href)[:400]
                    candidates.append({"title": text, "url": href})
            if candidates:
                break  # Stop after first publication section found

    # If no obvious section found, scan the whole page for .pdf or /publications/ links
    if not candidates:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if ".pdf" in href.lower() or re.search(r"/papers/|/publications/|/pubs/", href, re.I):
                url = urljoin(profile_url, href)
                text = (a.get_text() or url)[:400]
                candidates.append({"title": text, "url": url})
                if len(candidates) >= max_items:
                    break

    # Deduplicate based on title + URL
    seen = set()
    out = []
    for c in candidates:
        key = (c.get("url") or "") + "|" + (c.get("title") or "")
        if key not in seen:
            seen.add(key)
            out.append(c)
        if len(out) >= max_items:
            break
    return out


def try_extract_abstract_from_pdf(pdf_url: str, max_chars: int = 2000) -> Optional[str]:
    """
    Optionally download a PDF and extract the abstract or first section of text.
    Used only if EXTRACT_PDF_ABSTRACTS=1 environment variable is set.
    """
    if not HAVE_PYMUPDF:
        return None
    session = get_session()
    try:
        resp = session.get(pdf_url, timeout=30, headers={"User-Agent": "AcademicMatchBot/1.0"})
        resp.raise_for_status()
    except Exception:
        return None

    try:
        doc = fitz.open(stream=resp.content, filetype="pdf")
        text = ""
        # Read first few pages to find abstract or first content
        for p in range(min(3, doc.page_count)):
            text += doc.load_page(p).get_text("text") + "\n"
            if len(text) >= max_chars:
                break
        # Extract 'Abstract' section using regex if possible
        m = re.search(r"(abstract[:\n\r\s-]*)(.+?)(\n\s*\n|introduction[:\n\r\s-])", text, re.I | re.S)
        if m:
            abstract = m.group(2).strip()
            return abstract[:max_chars]
        return text[:max_chars]
    except Exception:
        return None


# ----------------------
# Author Selection Logic
# ----------------------

def choose_best_author(authors: List[dict], affiliation: Optional[str], department: Optional[str]) -> Optional[dict]:
    """
    Select the most probable author from multiple Semantic Scholar results.
    Uses heuristic scoring based on:
    - Affiliation match (major factor)
    - Department match
    - Paper count (reasonable range)
    """
    if not authors:
        return None

    def score(a):
        s = a.get("paperCount", 0) or 0

        # Prefer matches with affiliation similarity
        if affiliation and a.get("affiliations"):
            affs = " ".join(a["affiliations"]).lower()
            aff_low = affiliation.lower()
            if aff_low in affs:
                s += 1000
            elif any(word in affs for word in aff_low.split() if len(word) > 3):
                s += 500

        # Secondary check: department keyword
        if department and a.get("affiliations"):
            dept_low = department.lower()
            affs = " ".join(a["affiliations"]).lower()
            if dept_low in affs:
                s += 200
            elif any(word in affs for word in dept_low.split() if len(word) > 3):
                s += 100

        # Penalize extreme paper counts (likely name duplicates)
        if s > 0:
            if 5 <= s <= 200:
                s += 50
            elif s > 200:
                s += 10
        return s

    filtered = [a for a in authors if (a.get("paperCount", 0) or 0) < 500] or authors
    best = max(filtered, key=score)
    best_score = score(best)

    # Reject low-confidence matches unless affiliation provided
    if best_score < 50 and not affiliation:
        print(f"[choose_best_author] Low confidence in author selection (score: {best_score})")
        return None

    print(f"[choose_best_author] Selected author: {best.get('name')} (score: {best_score}, papers: {best.get('paperCount', 0)})")
    return best


# ----------------------
# Main Public API
# ----------------------

def fetch_prof_papers(
    name: str,
    affiliation: Optional[str] = None,
    department: Optional[str] = None,
    profile_page: Optional[str] = None,
    top_k: int = 30,
    use_cache: bool = True
) -> Tuple[Optional[dict], List[dict]]:
    """
    Main pipeline: fetch papers for a professor using all available methods.
    Returns:
        (author_metadata_dict, papers_list)
    """

    cache_key = f"{name}__{affiliation or ''}__{department or ''}"
    if use_cache:
        cached = read_cache(cache_key)
        if cached:
            return cached.get("author"), cached.get("papers", [])

    # Step 1: Semantic Scholar search
    try:
        authors = search_author_semanticscholar(name, limit=8)
    except Exception as e:
        print(f"[fetch_prof_papers] Semantic Scholar author search failed: {e}")
        authors = []

    selected = choose_best_author(authors, affiliation, department)
    papers = []

    # Step 2: Fetch Semantic Scholar papers if possible
    if selected and selected.get("authorId"):
        try:
            print(f"[fetch_prof_papers] Fetching papers from Semantic Scholar for author {selected['authorId']}")
            raw = get_author_papers_semanticscholar(selected["authorId"], limit=top_k)
            for r in raw:
                if r.get("title"):
                    papers.append({
                        "title": r["title"].strip(),
                        "abstract": r.get("abstract", "").strip() or None,
                        "year": r.get("year"),
                        "url": r.get("url"),
                        "source": "semantic_scholar",
                        "externalIds": r.get("externalIds", {}),
                        "venue": r.get("venue", "")
                    })
            print(f"[fetch_prof_papers] Found {len(papers)} papers from Semantic Scholar")
        except Exception as e:
            print(f"[fetch_prof_papers] Failed to fetch papers from Semantic Scholar: {e}")

    # Step 3: Fallback to CrossRef if Semantic Scholar results are insufficient
    if len(papers) < 2:
        print(f"[fetch_prof_papers] Few papers from Semantic Scholar ({len(papers)}), trying CrossRef fallback")
        try:
            cr = search_works_crossref(author=name, rows=min(top_k, 20))
            for it in cr:
                if it.get("title"):
                    papers.append({
                        "title": it["title"].strip(),
                        "abstract": it.get("abstract", None),
                        "year": it.get("year"),
                        "url": it.get("url"),
                        "source": "crossref",
                        "DOI": it.get("DOI")
                    })
            print(f"[fetch_prof_papers] Added {len(cr)} papers from CrossRef")
        except Exception as e:
            print(f"[fetch_prof_papers] CrossRef fallback failed: {e}")

    # Step 4: Final fallback — scrape faculty profile page
    if len(papers) < 2 and profile_page:
        print(f"[fetch_prof_papers] Still few papers ({len(papers)}), trying profile scraping")
        scraped = scrape_profile_for_publications(profile_page, max_items=min(top_k, 15))
        for s in scraped:
            title = s.get("title", "").strip()
            if not title:
                continue
            enriched = None
            try:
                cr_hits = search_works_crossref(query=title, rows=1)
                if cr_hits and cr_hits[0].get("title"):
                    enriched = cr_hits[0]
            except Exception:
                pass
            papers.append({
                "title": enriched.get("title", title) if enriched else title,
                "abstract": enriched.get("abstract") if enriched else None,
                "year": enriched.get("year") if enriched else None,
                "url": enriched.get("url") or s.get("url"),
                "source": "profile_scrape"
            })
            if len(papers) >= 10:
                break

    # Step 5: Deduplicate papers by title and clean final list
    seen_titles = set()
    uniq = []
    for p in papers:
        title = (p.get("title") or "").strip().lower()
        if title and title not in seen_titles:
            uniq.append(p)
            seen_titles.add(title)
    papers = uniq[:top_k]

    # Count papers per data source
    source_counts = {}
    for p in papers:
        src = p.get("source", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    print(f"[fetch_prof_papers] Final paper counts by source: {source_counts}")

    # Build author metadata if not already available
    if selected:
        selected.update({
            "source": "semantic_scholar",
            "paper_count": len(papers),
            "source_breakdown": source_counts
        })
    elif papers:
        primary_source = max(source_counts.items(), key=lambda x: x[1])[0] if source_counts else "unknown"
        selected = {
            "name": name,
            "affiliations": [affiliation] if affiliation else [],
            "source": primary_source,
            "paper_count": len(papers),
            "source_breakdown": source_counts
        }
    else:
        selected = {
            "name": name,
            "affiliations": [affiliation] if affiliation else [],
            "source": "unknown",
            "paper_count": 0,
            "source_breakdown": {}
        }

    # Cache the result for reuse
    result = {"author": selected, "papers": papers}
    if use_cache:
        write_cache_and_data(cache_key, result, name)

    return selected, papers


# ----------------------
# CLI for manual testing
# ----------------------

def _print_summary(author: Optional[dict], papers: List[dict]):
    """Print summary of fetched author and paper list in a readable format."""
    print("=== AUTHOR ===")
    print(json.dumps(author, indent=2) if author else "No author found.")
    print()
    print(f"=== PAPERS ({len(papers)}) ===")
    for i, p in enumerate(papers, 1):
        print(f"{i}. {p.get('title', '<no title>')[:200]}")
        print(f"    year: {p.get('year')}  source: {p.get('source')}")
        if p.get("abstract"):
            print(f"    abstract (first 200 chars): {p['abstract'][:200].replace('\\n', ' ')}...")
        if p.get("url"):
            print(f"    url: {p['url']}")
        print()


def cli():
    """Command-line interface for manual testing or batch fetching."""
    ap = argparse.ArgumentParser(description="Fetch publications for a professor using minimal metadata.")
    ap.add_argument("--name", required=True, help="Professor full name (quoted if spaces).")
    ap.add_argument("--affiliation", help="Institute or university name (optional).")
    ap.add_argument("--department", help="Department name (optional).")
    ap.add_argument("--profile", help="Optional profile page URL to scrape if APIs fail.")
    ap.add_argument("--top_k", type=int, default=30, help="Maximum number of papers to fetch.")
    ap.add_argument("--no_cache", action="store_true", help="Skip cache and fetch fresh data.")
    args = ap.parse_args()

    author, papers = fetch_prof_papers(
        name=args.name,
        affiliation=args.affiliation,
        department=args.department,
        profile_page=args.profile,
        top_k=args.top_k,
        use_cache=(not args.no_cache)
    )
    _print_summary(author, papers)


if __name__ == "__main__":
    cli()


# End of fetch_publications.py
# Example usage:
# python fetch_publications.py --name "Andrew Ng" --affiliation "Stanford" --top_k 20
