#!/usr/bin/env python3
"""
process_student.py

Purpose
-------
Convert a student's structured JSON profile or resume into a numerical
"research fingerprint" using text embeddings. This fingerprint is later
used for matching the student with professors (alignment), and for
generating tailored SOPs, emails, and summaries.

This script serves as the first stage in the academic-matching pipeline:
it standardizes student information, extracts meaningful text, computes
embeddings, and saves reusable student profiles.

Workflow
--------
1. Choose input source:
      - If --resume <file.pdf/docx> is given:
            Extract raw text from the resume.
            Build a minimal student profile containing resume text.
      - If --json <student.json> is given:
            Load a structured student profile directly.
2. Combine text information (interests, coursework, resume text, etc.).
3. Encode all text using the embedding model in embeddings_utils.py.
4. Compute an aggregated embedding ("research fingerprint") that
   represents the student's research background.
5. Save outputs:
      - <student>.pkl containing the full processed profile + fingerprint
      - <student>_fingerprint.npy containing only the embedding vector
6. These files are saved inside student_embeddings/ for later use by:
      - match_and_generate.py
      - run_alignment.py
      - future analytics or web apps

Supported Use Cases
-------------------
- Feed structured profiles from your database or forms.
- Automatically convert student resumes into embeddings.
- Allow fast reuse through cached pickle files.
- Ensure consistent representation for all students in the matching pipeline.

Usage Examples
--------------
Structured profile:
    python process_student.py --json data/students/alice.json

Resume file:
    python process_student.py --resume data/students/bob_cv.pdf

Dependencies
------------
- PyPDF2 (PDF parsing)
- python-docx (DOCX parsing)
- numpy
- embeddings_utils.py (must define encode_texts, average_embedding)
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np

from embeddings_utils import encode_texts, average_embedding

# Optional dependencies for resume parsing
try:
    import PyPDF2
    from docx import Document
except ImportError:
    print("[WARN] Missing PyPDF2 or python-docx. Resume parsing may fail.")
    # Script still works for JSON mode.


# ---------------------------------------------------------------------------
# Resume Parsing Helpers
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file using PyPDF2.

    Parameters
    ----------
    pdf_path : str
        Path to the PDF resume.

    Returns
    -------
    str
        Combined text from all PDF pages.
    """
    text = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            # Extract text from each page. Some PDFs may return None.
            text.append(page.extract_text() or "")
    return "\n".join(text)


def extract_text_from_docx(docx_path: str) -> str:
    """
    Extract text content from a DOCX file using python-docx.

    Parameters
    ----------
    docx_path : str
        Path to the DOCX resume.

    Returns
    -------
    str
        Combined text from all document paragraphs.
    """
    doc = Document(docx_path)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])


def build_student_profile_from_resume(file_path: str) -> dict:
    """
    Parse a student resume (PDF or DOCX) and construct a minimal
    student profile dictionary.

    This function does NOT attempt to extract structured fields like
    name, email, or skills. It simply loads all raw resume text and
    embeds it later along with optional structured fields.

    Parameters
    ----------
    file_path : str
        Path to the resume file.

    Returns
    -------
    dict
        A minimal student profile suitable for embedding.
    """
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif ext == ".docx":
        text = extract_text_from_docx(file_path)
    else:
        raise ValueError(f"Unsupported resume format: {ext}")

    return {
        "name": "Unknown Student",   # Placeholder; user may edit later
        "degree": "",
        "university": "",
        "interests": [],
        "resume_text": text
    }


# ---------------------------------------------------------------------------
# Core Student Processing
# ---------------------------------------------------------------------------

def process_student_profile(student_data: dict, save_dir: str = "student_embeddings"):
    """
    Convert a structured or resume-derived student profile into embeddings
    and compute the aggregate "research fingerprint".

    Parameters
    ----------
    student_data : dict
        Dictionary containing structured fields (interests, coursework, etc.)
        or a minimal resume profile.
    save_dir : str
        Directory where processed student files will be saved.

    Returns
    -------
    tuple : (result_dict, pickle_path, numpy_path)
        - result_dict : full processed student profile including fingerprint
        - pickle_path : path to saved .pkl file
        - numpy_path : path to saved _fingerprint.npy file

    Notes
    -----
    - The fingerprint vector is an average of sentence/document embeddings.
    - The structure ensures compatibility with match_and_generate.py.
    - All text fields are treated equally in encoding.
    """

    if not student_data:
        raise ValueError("Empty student data provided")

    texts = []

    # ---------- Structured Interests ----------
    interests = student_data.get("interests", [])
    if interests and isinstance(interests, list):
        texts.extend([str(interest) for interest in interests if interest])

    # ---------- Degree / University ----------
    degree = student_data.get("degree", "")
    if degree:
        texts.append(str(degree))

    university = student_data.get("university", "")
    if university:
        texts.append(str(university))

    # ---------- Resume Text (optional) ----------
    resume_text = student_data.get("resume_text", "")
    if resume_text:
        texts.append(str(resume_text))

    # ---------- Coursework ----------
    coursework = student_data.get("coursework", [])
    if coursework and isinstance(coursework, list):
        texts.extend([str(course) for course in coursework if course])

    # ---------- Experience ----------
    experience = student_data.get("experience", [])
    if experience and isinstance(experience, list):
        texts.extend([str(exp) for exp in experience if exp])

    # Ensure we have something to encode
    if not texts:
        raise ValueError("No valid text data found in student profile.")

    try:
        # Convert all extracted fields → embeddings
        embeddings = encode_texts(texts)

        # Compute the aggregate fingerprint vector
        fingerprint = average_embedding(embeddings)
    except Exception as e:
        raise ValueError(f"Failed to encode student profile: {e}")

    # Build final structured student profile
    result = {
        "student_name": student_data.get("name", "Unknown Student"),
        "name": student_data.get("name", "Unknown Student"),  # Kept for compatibility
        "degree": student_data.get("degree", ""),
        "university": student_data.get("university", ""),
        "interests": student_data.get("interests", []),
        "coursework": student_data.get("coursework", []),
        "experience": student_data.get("experience", []),
        "resume_text": student_data.get("resume_text", ""),
        "research_fingerprint": fingerprint,
    }

    # Ensure storage directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Sanitize filename
    safe_name = (result["name"] or "unknown_student").replace(" ", "_").lower()
    safe_name = "".join(c for c in safe_name if c.isalnum() or c in "_-")

    # ---------- Save Full Profile (.pkl) ----------
    pkl_path = os.path.join(save_dir, f"{safe_name}.pkl")
    try:
        with open(pkl_path, "wb") as f:
            pickle.dump(result, f)
    except Exception as e:
        raise ValueError(f"Failed to save pickle file: {e}")

    # ---------- Save Fingerprint Only (.npy) ----------
    npy_path = os.path.join(save_dir, f"{safe_name}_fingerprint.npy")
    try:
        np.save(npy_path, fingerprint)
    except Exception as e:
        raise ValueError(f"Failed to save numpy file: {e}")

    return result, pkl_path, npy_path


# ---------------------------------------------------------------------------
# CLI Handling
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process student profile into embeddings.")
    parser.add_argument("--json", type=str, help="Path to student JSON file.")
    parser.add_argument("--resume", type=str, help="Path to resume file (PDF/DOCX).")

    args = parser.parse_args()

    # If resume is provided → parse resume
    if args.resume:
        student_data = build_student_profile_from_resume(args.resume)

    # If structured JSON is provided
    elif args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            student_data = json.load(f)

    # If nothing provided
    else:
        print("Usage: python process_student.py --json <file> OR --resume <file>")
        sys.exit(1)

    # Process student and save embeddings
    result, pkl_file, npy_file = process_student_profile(student_data)

    # Summary output for user
    print(f"Processed student: {result['name']}")
    print(f"Degree: {result['degree']}, University: {result['university']}")
    print("Fingerprint vector shape:", result["research_fingerprint"].shape)
    print(f"Saved full profile → {pkl_file}")
    print(f"Saved fingerprint vector → {npy_file}")
