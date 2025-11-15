#!/usr/bin/env python3
"""
match_and_generate.py

Purpose
-------
Main intelligence pipeline that:
  - Aligns student profiles with professors' research profiles
  - Uses cached or fetched data to compute similarity scores
  - Generates explainable results, outreach emails, and SOP drafts

Features
--------
- Automatically loads environment (.env)
- Uses OpenAI API for reasoning and text generation
- Caches professor and student fingerprints locally
- Produces explainability snippets for transparency
- Supports both single pair and batch processing modes
- Includes retry mechanisms, error handling, and logs

Usage
-----
Single pair mode:
    python match_and_generate.py --prof prof_embeddings/andrew_h._ng.pkl --student student_embeddings/alice_kumar.pkl

Batch mode:
    python match_and_generate.py --batch

The output includes alignment scores, top matched papers, and generated drafts.
"""

import os
from dotenv import load_dotenv
load_dotenv()

import time
import json
import argparse
import logging
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np

# Attempt to import modern OpenAI client
from openai import OpenAI

# Optional: ChromaDB integration (no-op if not installed)
try:
    import chromadb
    chroma_client = chromadb.Client()
    chroma_collection = None
    # Example: chroma_collection = chroma_client.get_or_create_collection(name="prof_student_embeddings")
except Exception:
    chroma_collection = None

# local modules
from fetch_publications import fetch_prof_papers
from embeddings_utils import encode_texts, average_embedding, cosine_similarity

# -----------------------
# Logging
# -----------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("match_and_generate")

# -----------------------
# Configuration
# -----------------------

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY environment variable before running.")

# initialize OpenAI client once
client = OpenAI(api_key=OPENAI_API_KEY)

# model & limits
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")  # configurable default
MAX_PAPER_ABSTRACT_CHARS = int(os.environ.get("MAX_PAPER_ABSTRACT_CHARS", "1500"))

# thresholds (tunable)
ALIGN_STRONG_THRESHOLD = float(os.environ.get("ALIGN_STRONG_THRESHOLD", 0.70))
ALIGN_WEAK_THRESHOLD = float(os.environ.get("ALIGN_WEAK_THRESHOLD", 0.50))

# cache directories
PROF_EMB_DIR = os.environ.get("PROF_EMB_DIR", "prof_embeddings")
STUDENT_EMB_DIR = os.environ.get("STUDENT_EMB_DIR", "student_embeddings")
os.makedirs(PROF_EMB_DIR, exist_ok=True)
os.makedirs(STUDENT_EMB_DIR, exist_ok=True)

# -----------------------
# Small helpers
# -----------------------

def _shorten(text: Optional[str], n: int = 1500) -> str:
    """Truncate text safely for token/window limits when building prompts."""
    if not text:
        return ""
    if len(text) <= n:
        return text
    return text[:n] + "..."

def sanitize_name_for_file(name: str) -> str:
    """Sanitize names for filenames."""
    s = (name or "unknown").strip().lower()
    s = "".join(ch if ch.isalnum() or ch in (" ", "_", "-") else "_" for ch in s)
    s = s.replace(" ", "_")
    s = "_".join([p for p in s.split("_") if p])
    return s or "unknown_prof"

# -----------------------
# OpenAI wrapper (safe)
# -----------------------

def _safe_openai_chat(system: str, user: str, model: str = OPENAI_MODEL,
                      max_tokens: int = 512, temperature: float = 0.2) -> str:
    """
    Simple retry wrapper for chat completions using modern OpenAI v1 client.
    Returns the assistant content (string).
    """
    last_exc = None
    # exponential backoff schedule
    for attempt, wait in enumerate((1, 2, 4), start=1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            # Access response safely
            if getattr(resp, "choices", None) and len(resp.choices) > 0:
                # depending on client version, shape may vary; this accesses common shape
                return resp.choices[0].message.content.strip()
            # fallback: return empty string if shape unexpected
            return ""
        except Exception as e:
            last_exc = e
            logger.warning("OpenAI call failed (attempt %d): %s -- retrying in %.1fs", attempt, e, wait)
            time.sleep(wait)
    logger.error("OpenAI failed after retries: %s", last_exc)
    raise last_exc

# -----------------------
# Cache helpers
# -----------------------

def prof_cache_paths(name: str) -> Tuple[str, str]:
    """Return pkl and npy paths for a given professor name."""
    safe = sanitize_name_for_file(name)
    pkl_path = os.path.join(PROF_EMB_DIR, f"{safe}.pkl")
    npy_path = os.path.join(PROF_EMB_DIR, f"{safe}_fingerprint.npy")
    return pkl_path, npy_path

def load_professor_from_cache(name: str) -> Optional[dict]:
    """
    Load professor profile (pickle) or minimal fingerprint (npy) from cache by name.
    Returns a dict or None.
    """
    pkl_path, npy_path = prof_cache_paths(name)
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            logger.info("Loaded professor profile from cache: %s", pkl_path)
            return data
        except Exception as e:
            logger.warning("Failed to load cached professor pickle %s: %s", pkl_path, e)
    # fallback: if only fingerprint exists, return minimal dict
    if os.path.exists(npy_path):
        try:
            fp = np.load(npy_path)
            logger.info("Loaded fingerprint numpy from cache: %s", npy_path)
            return {"name": name, "research_fingerprint": fp, "papers": []}
        except Exception as e:
            logger.warning("Failed to load cached fingerprint %s: %s", npy_path, e)
    return None

def save_professor_to_cache(profile: dict):
    """
    Save professor profile (pickle) and fingerprint (.npy).
    Skip if profile is minimal or fingerprint missing.
    """
    name = profile.get("name") or profile.get("author_id") or "unknown_prof"
    pkl_path, npy_path = prof_cache_paths(name)
    try:
        with open(pkl_path, "wb") as f:
            pickle.dump(profile, f)
        if "research_fingerprint" in profile and profile["research_fingerprint"] is not None:
            np.save(npy_path, profile["research_fingerprint"])
        logger.info("Saved professor profile to cache: %s, %s", pkl_path, npy_path)
    except Exception as e:
        logger.warning("Failed to save professor profile to cache: %s", e)

def load_student_from_cache(path: str) -> Optional[dict]:
    """Load a student profile from pkl or JSON (produced by process_student.py)."""
    if not os.path.exists(path):
        logger.error("Student file does not exist: %s", path)
        return None
    # Try pickle first (preferred)
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            logger.info("Loaded student profile from %s", path)
            return data
    except Exception:
        # try json fallback
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                logger.info("Loaded student profile (json) from %s", path)
                return data
        except Exception as e:
            logger.error("Failed to load student profile: %s", e)
    return None

# -----------------------
# Dedup helper
# -----------------------
def deduplicate_papers(papers: List[Dict]) -> List[Dict]:
    """
    Remove duplicate papers by (title, year) key. Keeps first occurrence.
    """
    seen = set()
    deduped = []
    for p in papers:
        title = (p.get("title") or "").strip()
        year = p.get("year")
        key = (title.lower(), year)
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped

# -----------------------
# Core pipeline
# -----------------------

def build_professor_fingerprint(papers: List[Dict]) -> Tuple[np.ndarray, List[Dict]]:
    """
    Given papers, compute per-paper embeddings and the professor fingerprint (average).
    Returns (prof_vector, enriched_papers).
    """
    if not papers:
        logger.warning("No papers provided for professor fingerprint")
        return np.zeros(768, dtype="float32"), []

    # Keep only those with title or abstract
    texts = []
    valid_papers = []
    for p in papers:
        title = p.get('title', '').strip()
        abstract = p.get('abstract', '')
        if title or abstract:
            combined_text = f"{title}. {_shorten(abstract, MAX_PAPER_ABSTRACT_CHARS)}"
            texts.append(combined_text)
            valid_papers.append(p)

    if not texts:
        logger.warning("No valid textual content found in papers")
        try:
            emb = encode_texts([""])[0]
            return np.zeros_like(emb), []
        except Exception as e:
            logger.error("Failed to create fallback embedding: %s", e)
            return np.zeros(768, dtype="float32"), []

    try:
        embeddings = encode_texts(texts)  # embeddings as numpy arrays
        prof_vec = average_embedding(embeddings).astype("float32")
    except Exception as e:
        logger.error("Failed to encode texts: %s", e)
        return np.zeros(768, dtype="float32"), []

    enriched = []
    for i, p in enumerate(valid_papers):
        # Ensure index i exists in embeddings (guard)
        emb = embeddings[i] if i < len(embeddings) else np.zeros_like(prof_vec)
        enriched.append({
            **p,
            "embedding": emb.astype("float32")
        })

        # store in Chroma if available (best-effort)
        if chroma_collection:
            try:
                chroma_collection.upsert(
                    documents=[texts[i]],
                    embeddings=[emb.tolist()],
                    ids=[f"prof_{sanitize_name_for_file(p.get('title',''))}_{i}"]
                )
            except Exception as e:
                logger.debug("Chroma insert failed for paper %s: %s", p.get("title"), e)

    return prof_vec, enriched

def build_student_vector(student_profile: Dict) -> Tuple[np.ndarray, str]:
    """
    Compose a short textual summary for the student and compute embedding.
    Returns (vector, textual_summary).
    """
    if not student_profile:
        logger.error("Empty student profile provided")
        return np.zeros(768, dtype="float32"), ""

    parts = []
    
    # Basic info
    name = student_profile.get('student_name') or student_profile.get('name', '')
    if name:
        parts.append(f"Name: {name}.")
    
    degree = student_profile.get('degree', '')
    year = student_profile.get('year', '')
    if degree or year:
        parts.append(f"Degree: {degree}, Year: {year}.")
    
    # courses
    courses = student_profile.get("courses") or student_profile.get("coursework", [])
    if courses:
        course_list = []
        for c in courses:
            if isinstance(c, dict):
                course_list.append(c.get("name", str(c)))
            else:
                course_list.append(str(c))
        if course_list:
            parts.append("Courses: " + ", ".join(course_list) + ".")
    
    # projects/experience
    projects = student_profile.get("projects") or student_profile.get("experience", [])
    if projects:
        proj_texts = []
        for pr in projects:
            if isinstance(pr, dict):
                t = pr.get("title", "")
                d = pr.get("short_description", "") or pr.get("description", "")
                proj_texts.append(f"{t}: {d}")
            else:
                proj_texts.append(str(pr))
        if proj_texts:
            parts.append("Projects: " + " ; ".join(proj_texts) + ".")
    
    # skills, interests, goal
    skills = student_profile.get("skills") or student_profile.get("interests", [])
    if skills:
        if isinstance(skills, list):
            parts.append("Skills: " + ", ".join(skills) + ".")
        else:
            parts.append("Skills: " + str(skills) + ".")
    
    research_interests = student_profile.get("research_interests")
    if research_interests:
        parts.append("Research interests: " + str(research_interests) + ".")
    
    career_goal = student_profile.get("career_goal")
    if career_goal:
        parts.append("Career goal: " + str(career_goal) + ".")

    summary = " ".join([p for p in parts if p.strip()])
    
    if not summary.strip():
        logger.warning("No valid content found in student profile")
        summary = "Student profile with no textual content"
    
    try:
        emb = encode_texts([summary])[0].astype("float32")
    except Exception as e:
        logger.error("Failed to encode student profile: %s", e)
        return np.zeros(768, dtype="float32"), summary

    # store student in chroma if available (best-effort)
    if chroma_collection:
        try:
            chroma_collection.upsert(
                documents=[summary],
                embeddings=[emb.tolist()],
                ids=[f"student_{sanitize_name_for_file(name or 'unknown')}"]
            )
        except Exception as e:
            logger.debug("Chroma insert failed for student %s: %s", name, e)

    return emb, summary

def compute_alignment(student_vec: np.ndarray, prof_vec: np.ndarray, enriched_papers: List[Dict]) -> Dict:
    """
    Compute alignment score using 3 components:
    1. Global vector similarity (student vs professor embedding)
    2. Best paper similarity
    3. Average top-K paper similarity (breadth)
    Returns score, level, matched papers, and human-readable explanation.
    """

    def safe_cosine(a, b):
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    # 1. Global similarity
    global_sim = safe_cosine(student_vec, prof_vec)

    matched = []
    if enriched_papers:
        for p in enriched_papers:
            emb = p.get("embedding")
            if emb is None:
                continue
            sim = safe_cosine(student_vec, emb)
            matched.append({
                "title": p.get("title"),
                "year": p.get("year"),
                "abstract": p.get("abstract"),
                "url": p.get("url"),
                "source": p.get("source"),
                "similarity": sim
            })

    matched_sorted = sorted(matched, key=lambda x: x["similarity"], reverse=True)
    max_paper_sim = matched_sorted[0]["similarity"] if matched_sorted else 0.0
    avg_topk_sim = float(np.mean([m["similarity"] for m in matched_sorted[:5]])) if matched_sorted else 0.0

    # Weighted blend (balanced)
    alignment_score = (
        0.4 * global_sim +
        0.3 * max_paper_sim +
        0.3 * avg_topk_sim
    )
    alignment_score = float(np.clip(alignment_score, 0.0, 1.0))

    if alignment_score >= ALIGN_STRONG_THRESHOLD:
        level = "strong"
    elif alignment_score >= ALIGN_WEAK_THRESHOLD:
        level = "moderate"
    else:
        level = "weak"

    # --- Explanation builder ---
    explanation_parts = []
    explanation_parts.append(f"Global thematic similarity: {global_sim:.2f}")
    explanation_parts.append(f"Best paper similarity: {max_paper_sim:.2f}")
    explanation_parts.append(f"Avg top-5 paper similarity: {avg_topk_sim:.2f}")

    if matched_sorted:
        top_titles = [m['title'] for m in matched_sorted[:3] if m.get("title")]
        if top_titles:
            explanation_parts.append("Top aligned papers: " + "; ".join(top_titles))

    explanation = f"Alignment classified as {level.upper()} because " \
                  f"global similarity, best paper, and top-5 average all indicate overlap. " \
                  + " | ".join(explanation_parts)

    return {
        "alignment_score": alignment_score,
        "match_level": level,
        "matched_papers": matched_sorted,
        "explanation": explanation
    }


# -----------------------
# Explainability helper
# -----------------------

def extract_snippet_from_abstract(abstract: str) -> str:
    """
    Heuristic to extract the first informative sentence from an abstract.
    """
    if not abstract:
        return ""
    candidates = [s.strip() for s in abstract.replace("\r", " ").split(".") if s.strip()]
    for c in candidates:
        if len(c) > 40:
            return c + "."
    return (abstract[:120] + "...") if len(abstract) > 120 else abstract

def generate_explainability(alignment: Dict) -> List[Dict]:
    """
    Generate small snippets for top matched papers to explain matches.
    """
    out = []
    for p in alignment.get("matched_papers", [])[:5]:
        snippet = extract_snippet_from_abstract(p.get("abstract") or "")
        out.append({"title": p.get("title"), "snippet": snippet, "similarity": p.get("similarity")})
    return out

# -----------------------
# Prompting / generation (LLM)
# -----------------------

RESEARCH_SUMMARY_SYSTEM = (
    "You analyze academic publications and produce individualized research profiles. "
    "Your summaries should adapt to the specific themes present in the papers and avoid formulaic phrasing. "
    "Write in a precise, formal academic tone and rely strictly on details contained in the provided material."
)

RESEARCH_SUMMARY_USER_TMPL = (
    "Using the following list of papers (title + abstract), generate:\n"
    "1) A 3–5 sentence description of the author's research direction that reflects the specific ideas recurring across the papers.\n"
    "2) A set of 3–5 technical methods or approaches repeatedly used, listed in comma-separated form.\n"
    "3) Three student-specific conversation angles grounded in the student's background: {student_summary}\n\n"
    "Papers:\n{papers_block}\n"
    "Ensure the style varies naturally, remains factual, and avoids any fixed template."
)

EMAIL_SYSTEM = (
    "You generate varied, technically grounded outreach emails from students to professors. "
    "Each email must adapt to the professor's research focus and the student's background, avoiding fixed patterns. "
    "Maintain a formal, respectful, concise tone."
)

EMAIL_USER_TMPL = (
    "Write a 120–180 word outreach email to Professor {prof_name} at {institution}, anchored on the paper titled \"{paper_title}\".\n"
    "Include:\n"
    "- An opening that references the paper's core idea or contribution.\n"
    "- One or two sentences linking the student's background to the professor's research: {student_summary}\n"
    "- A brief, courteous request to discuss potential research opportunities, phrased in a non-templated manner.\n"
    "End with a succinct formal sign-off including the student's name {student_name}.\n"
    "Make the email specific, technically relevant, and distinct from generic outreach."
)

SOP_SYSTEM = (
    "You write varied, academically sound SOPs tailored to both the student's background and the professor's research themes. "
    "Avoid repetitive structure, avoid clichés, and rely strictly on the provided information. "
    "Each paragraph should have its own natural rhythm and detail level while maintaining a clear academic tone."
)

SOP_USER_TMPL = (
    "Write a three-paragraph SOP for {student_name} applying to the {program} at {institution}, "
    "with a research alignment focus on Professor {prof_name}.\n"
    "Use the research summary and the provided list of relevant papers: {paper_titles}.\n"
    "Student background: {student_summary}\n\n"
    "Paragraph 1: Present the motivation for pursuing this line of research, grounded in the student's academic trajectory.\n"
    "Paragraph 2: Detail the student's technical preparation and explicitly connect it to methods or directions seen in the professor's papers.\n"
    "Paragraph 3: Explain the specific research fit and future goals, highlighting methodological or thematic alignment.\n"
    "Each paragraph should contain 4–6 sentences, avoid generic filler, and remain fully grounded in the inputs provided."
)

def generate_research_summary(matched_papers: List[Dict], student_summary: str) -> str:
    """Call LLM to generate a research summary based on matched papers and the student summary."""
    papers_block = []
    for p in matched_papers[:8]:
        title = p.get("title") or ""
        abstract = _shorten(p.get("abstract"), MAX_PAPER_ABSTRACT_CHARS)
        papers_block.append(f"- Title: {title}\n  Abstract: {abstract}\n")
    user_prompt = RESEARCH_SUMMARY_USER_TMPL.format(
        papers_block="\n".join(papers_block),
        student_summary=student_summary
    )
    return _safe_openai_chat(RESEARCH_SUMMARY_SYSTEM, user_prompt, max_tokens=300)

def generate_email(prof_name: str, institution: str, matched_paper: Dict, student_summary: str, student_name: str) -> str:
    """Generate a concise outreach email using the LLM."""
    user_prompt = EMAIL_USER_TMPL.format(
        prof_name=prof_name,
        institution=institution,
        paper_title=(matched_paper.get("title") or "")[:200],
        student_summary=student_summary,
        student_name=student_name
    )
    return _safe_openai_chat(EMAIL_SYSTEM, user_prompt, max_tokens=280)

def generate_sop(prof_name: str, institution: str, program: str, paper_titles: List[str], student_summary: str, student_name: str) -> str:
    """Generate a 3-paragraph SOP using the LLM."""
    user_prompt = SOP_USER_TMPL.format(
        student_name=student_name,
        program=program or "the target program",
        institution=institution or "",
        prof_name=prof_name,
        paper_titles=", ".join(paper_titles[:2]),
        student_summary=student_summary
    )
    return _safe_openai_chat(SOP_SYSTEM, user_prompt, max_tokens=900, temperature=0.15)

# -----------------------
# Public API function
# -----------------------

def match_and_generate(
    professor_info: Dict,
    student_profile: Dict,
    top_k_papers: int = 20,
    program: Optional[str] = None,
    use_cached_professor: bool = True
) -> Dict:
    """
    Main orchestrator function for professor–student alignment.

    Accepts:
      - professor_info: dict with at least {"name": "..."}.
          Optionally may include "cached_profile": <full profile dict> to avoid re-loading/fetching.
      - student_profile: structured dict (from process_student output).
    """

    prof_name = professor_info.get("name") or professor_info.get("professor_name")
    affiliation = professor_info.get("affiliation") or professor_info.get("institution") or professor_info.get("dept")
    department = professor_info.get("department")
    profile_page = professor_info.get("profile_page") or professor_info.get("profile_page_link")

    # Allow caller to pass a cached profile directly (so CLI-passed .pkl won't be re-fetched)
    prof_profile = professor_info.get("cached_profile") if professor_info.get("cached_profile") else None

    # If not provided, try loading by name from cache (prof_embeddings/)
    if use_cached_professor and prof_profile is None:
        prof_profile = load_professor_from_cache(prof_name)

    papers, prof_vec, enriched_papers = [], None, []

    if prof_profile and prof_profile.get("research_fingerprint") is not None:
        # Use cached fingerprint and papers (if present)
        logger.info("Using cached professor profile for %s", prof_name)
        prof_vec = prof_profile.get("research_fingerprint")
        papers = prof_profile.get("papers", [])

        if papers:
            # If cached per-paper embeddings are present, reuse them
            sample = papers[0]
            if isinstance(sample, dict) and sample.get("embedding") is not None:
                enriched_papers = papers
            else:
                # compute per-paper embeddings (do not overwrite cached fingerprint)
                _, enriched_papers = build_professor_fingerprint(papers)
        else:
            # no paper list in profile - keep enriched empty
            enriched_papers = []
    else:
        # 1) fetch author + papers using Semantic Scholar (or fallback in fetch_publications)
        logger.info("Fetching publications for %s (affiliation=%s)", prof_name, affiliation)
        selected_author, papers = fetch_prof_papers(
            name=prof_name,
            affiliation=affiliation,
            department=department,
            profile_page=profile_page,
            top_k=top_k_papers,
            use_cache=True
        )

        # ensure no duplicates in the fetched papers
        papers = deduplicate_papers(papers or [])

        # 2) build fingerprint & per-paper embeddings
        prof_vec, enriched_papers = build_professor_fingerprint(papers)

        # 3) Save professor profile to cache for future use
        profile_to_save = {
            "author_id": (selected_author.get("authorId") if selected_author else ""),
            "name": prof_name,
            "affiliations": (selected_author.get("affiliations") if selected_author else []),
            "research_fingerprint": prof_vec,
            "papers": enriched_papers  # store per-paper embeddings to accelerate future runs
        }
        try:
            save_professor_to_cache(profile_to_save)
        except Exception as e:
            logger.warning("Could not save professor to cache: %s", e)

        # author_meta is used for display / prompting
        author_meta = selected_author or {"name": prof_name, "affiliations": [affiliation] if affiliation else []}

    # Build student vector & short textual summary
    student_vec, student_summary = build_student_vector(student_profile)

    # Compute alignment between student and professor fingerprint
    alignment = compute_alignment(student_vec, prof_vec, enriched_papers)

    # Make sure author_meta is set to something useful (prefer cached profile's metadata if present)
    author_meta = prof_profile or {"name": prof_name, "affiliations": [affiliation] if affiliation else []}
    if not author_meta.get("name"):
        author_meta["name"] = prof_name

    # Generate research summary (LLM) using top matched papers
    research_summary = ""
    try:
        research_summary = generate_research_summary(alignment["matched_papers"], student_summary)
    except Exception as e:
        research_summary = "Failed to generate research summary: " + str(e)
        logger.exception("Research summary generation failed")

    # Generate email + SOP drafts (LLM)
    email_draft = ""
    sop_draft = ""
    top_paper = alignment["matched_papers"][0] if alignment["matched_papers"] else {"title": "", "abstract": ""}
    top_titles = [p["title"] for p in alignment["matched_papers"][:2] if p.get("title")]

    try:
        email_draft = generate_email(author_meta.get("name",""), affiliation or "", top_paper, student_summary, student_profile.get("student_name",""))
    except Exception as e:
        email_draft = "Failed to generate email draft: " + str(e)
        logger.exception("Email generation failed")

    try:
        sop_draft = generate_sop(author_meta.get("name",""), affiliation or "", program or "target program", top_titles, student_summary, student_profile.get("student_name",""))
    except Exception as e:
        sop_draft = "Failed to generate SOP draft: " + str(e)
        logger.exception("SOP generation failed")

    # Explainability snippets
    explainability = generate_explainability(alignment)

    # Recommendations based on alignment level
    recommendations = {"alternatives": [], "advice": ""}
    if alignment["match_level"] == "weak":
        recommendations["advice"] = (
            "Alignment appears weak. Consider doing projects or coursework closely related to the professor's research methods, "
            "or target other faculty whose topics better match your background. If you still reach out, clearly explain why you want to pivot to this area."
        )
    else:
        recommendations["advice"] = "Good alignment. Highlight matched papers and methods in your email and SOP."

    # Prepare final JSON output (deduplicate matched_papers in case of duplicates)
    # also shorten abstracts for readability
    seen_titles = set()
    final_matched = []
    for p in alignment.get("matched_papers", [])[:20]:
        title = p.get("title") or ""
        key = title.strip().lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        final_matched.append({
            "title": title,
            "year": p.get("year"),
            "abstract": _shorten(p.get("abstract"), 1200),
            "url": p.get("url"),
            "similarity": p.get("similarity"),
            "source": p.get("source")
        })

    # compute fetched_from metadata: if selected_author available prefer semantic_scholar marker
    fetched_from = list({p.get("source") for p in (papers or []) if p.get("source")})
    # if we used selected_author from fetch_prof_papers and it looks like semantic scholar, prefer that label
    try:
        if 'selected_author' in locals() and selected_author:
            # If fetch_publications returned something, we can mark semantic_scholar if present
            if selected_author.get("url", "").lower().find("semanticscholar") >= 0 or selected_author.get("source") == "semantic_scholar":
                if "semantic_scholar" not in fetched_from:
                    fetched_from.insert(0, "semantic_scholar")
    except Exception:
        pass

    out = {
        "professor": {
            "queried_name": prof_name,
            "selected_author": author_meta
        },
        "alignment_score": alignment["alignment_score"],
        "match_level": alignment["match_level"],
        "matched_papers": final_matched[:10],
        "research_summary": research_summary,
        "explainability": explainability,
        "talking_points": [],  # could be parsed from research_summary
        "email_draft": email_draft,
        "sop_draft": sop_draft,
        "recommendations": recommendations,
        "metadata": {
            "fetched_from": fetched_from,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }
    }
    return out

# -----------------------
# JSON utils + cleanup
# -----------------------

def convert_ndarrays(obj):
    """Recursively convert numpy arrays in dicts/lists to lists for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_ndarrays(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarrays(v) for v in obj]
    else:
        return obj

def remove_embedding_fields(obj):
    """Recursively remove 'embedding' keys from a dict/list structure before saving."""
    if isinstance(obj, dict):
        obj.pop("embedding", None)
        for v in obj.values():
            remove_embedding_fields(v)
    elif isinstance(obj, list):
        for item in obj:
            remove_embedding_fields(item)

# -----------------------
# CLI Execution helpers
# -----------------------

def run_single_pair(prof_path: str, student_path: str):
    """
    Run match_and_generate for a single professor-student pair.
    If prof_path points to a .pkl, we load it and pass the cached profile in to avoid re-fetch.
    """
    # load professor (try pickle)
    prof_profile = None
    professor_info = {}
    try:
        if prof_path and os.path.exists(prof_path):
            with open(prof_path, "rb") as f:
                prof_profile = pickle.load(f)
            # pass cached_profile into match_and_generate to avoid re-fetch or duplicate saving
            professor_info = {"name": prof_profile.get("name"), "cached_profile": prof_profile}
            logger.info("Loaded professor pickle from %s and passing cached_profile to match_and_generate", prof_path)
        else:
            # allow passing just a name string (prof_path may be professor name)
            professor_info = {"name": prof_path}
    except Exception as e:
        logger.warning("Could not load professor pickle %s: %s — will attempt cache/fetch by name", prof_path, e)
        professor_info = {"name": os.path.splitext(os.path.basename(prof_path))[0] if prof_path else None}

    # load student
    student_profile = load_student_from_cache(student_path)
    if not student_profile:
        logger.error("Couldn't load student profile, aborting.")
        return

    # compute
    res = match_and_generate(professor_info, student_profile)

    # Print summary to console
    student_name = student_profile.get('student_name') or student_profile.get('name') or 'unknown_student'
    prof_name = professor_info.get('name') or prof_profile.get("name", "unknown_prof") if prof_profile else (professor_info.get("name") or "unknown_prof")

    print("="*80)
    print(f"Student: {student_name}  ↔  Professor: {prof_name}")
    print(f"Alignment Score: {res['alignment_score']:.3f}  ({res['match_level']})")
    print("Recommendations:", res['recommendations']['advice'])
    print("\nTop Matched Papers:")
    for p in res['matched_papers'][:3]:
        print(f"  - {p['title']} ({p.get('year')}) [sim={p['similarity']:.3f}]")
    print("\nResearch Summary:\n", res['research_summary'])
    print("\nEmail Draft:\n", res['email_draft'])
    print("\nSOP Draft:\n", res['sop_draft'])
    print("="*80)

    # Clean up large / embedding fields before saving
    remove_embedding_fields(res)
    if "professor" in res and "selected_author" in res["professor"]:
        res["professor"]["selected_author"].pop("research_fingerprint", None)

    # Save JSON output (safe conversion)
    out_filename = f"output_{sanitize_name_for_file(student_name)}_to_{sanitize_name_for_file(prof_name)}.json"
    with open(out_filename, "w", encoding="utf-8") as f:
        json.dump(convert_ndarrays(res), f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to {out_filename}")

def run_batch():
    """Run matching for all students against all professors in the embedding dirs."""
    student_files = [os.path.join(STUDENT_EMB_DIR, f) for f in os.listdir(STUDENT_EMB_DIR) if f.endswith(".pkl")]
    prof_files = [os.path.join(PROF_EMB_DIR, f) for f in os.listdir(PROF_EMB_DIR) if f.endswith(".pkl")]

    if not student_files or not prof_files:
        logger.error("No student or professor embeddings found.")
        return

    for student_path in student_files:
        student_profile = load_student_from_cache(student_path)
        if not student_profile:
            continue

        results = []
        for prof_path in prof_files:
            try:
                with open(prof_path, "rb") as f:
                    prof_profile = pickle.load(f)
                professor_info = {"name": prof_profile.get("name"), "cached_profile": prof_profile}
                res = match_and_generate(professor_info, student_profile)
                results.append((prof_profile.get("name"), res["alignment_score"], res))
            except Exception as e:
                logger.warning("Skipping professor file %s: %s", prof_path, e)

        if not results:
            logger.warning("No results for student %s", student_path)
            continue

        results.sort(key=lambda x: x[1], reverse=True)
        best_prof, best_score, best_res = results[0]

        print("="*80)
        print(f"Student: {student_profile.get('student_name') or student_profile.get('name')}")
        print(f"Best Match: {best_prof} (score={best_score:.3f}, {best_res['match_level']})")
        print("Top 3 professors by alignment:")
        for name, score, _ in results[:3]:
            print(f"  - {name} (score={score:.3f})")
        print("="*80)

# -----------------------
# Save utility
# -----------------------
def save_results_to_json(results: Dict, out_path: str):
    """Convenience to write results to JSON and log it."""
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved results to %s", out_path)

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prof", help="Path to professor .pkl file (or professor name)")
    parser.add_argument("--student", help="Path to student .pkl file (or JSON)")
    parser.add_argument("--batch", action="store_true", help="Run for all students and professors")
    args = parser.parse_args()

    if args.batch:
        run_batch()
    elif args.prof and args.student:
        run_single_pair(args.prof, args.student)
    else:
        parser.print_help()