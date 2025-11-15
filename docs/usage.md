# Academic Intelligence Module — Usage and Technical Guide

---

## 1. Overview

The **Academic Intelligence Module** automates the matching between students and professors based on their research interests, publications, and experience.  
It uses local or cloud embeddings to represent research content as numerical vectors (called **research fingerprints**) and then compares them to estimate alignment.  
The system can also generate:
- Research summaries of the professor’s work  
- Personalized outreach emails  
- Drafts of Statements of Purpose (SOPs)  

The full pipeline integrates data collection, embedding generation, similarity analysis, and language model–driven text generation.

---

## 2. System Workflow

### Step 1 — Fetch Publications
Use `fetch_publications.py` to collect a professor’s research papers automatically from **Semantic Scholar**, with **CrossRef** and **profile scraping** as fallbacks.  
It outputs a normalized JSON file under `data/professors/`.

### Step 2 — Process Professor
Run `process_professor.py` to convert the JSON into embeddings and a **research fingerprint** stored in `prof_embeddings/`.

### Step 3 — Process Student
Run `process_student.py` to transform a student’s structured JSON or résumé into a comparable **embedding fingerprint**, saved in `student_embeddings/`.

### Step 4 — Run Alignment
Execute `run_alignment.py` to match a given student–professor pair.  
It computes similarity, classifies alignment strength, and generates research summaries, outreach emails, and SOP drafts.

### Step 5 — Inspect Results
The final JSON output (and console printout) includes:
- Alignment score and explanation  
- Top matched papers  
- LLM-generated research summary  
- Outreach email draft  
- SOP draft  
- Recommendations for the student  

---

## 3. Directory Layout

```text
project_root/
│
├── data/
│   ├── professors/       ←  JSON outputs from fetch_publications.py
│   └── students/         ←  Student profiles (manual or generated)
│
├── prof_embeddings/      ←  Processed professor fingerprints (.pkl, .npy)
├── student_embeddings/   ←  Processed student fingerprints (.pkl, .npy)
├── results/              ←  Alignment outputs (JSON)
├── .pub_cache/           ←  Cached publication API responses
├── chroma_index/         ←  Optional local vector database
│
├── embeddings_utils.py
├── fetch_publications.py
├── process_professor.py
├── process_student.py
├── match_and_generate.py
├── run_alignment.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
````
## 4. Setup Instructions

### 4.1 Install Dependencies
Create a virtual environment (recommended) and install packages:

```bash
python -m venv acadgpt
source acadgpt/bin/activate       # Linux/Mac
acadgpt\Scripts\activate          # Windows

pip install -r requirements.txt
````

### 4.2 Configure Environment Variables

Copy the example configuration and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your real credentials:

```env
OPENAI_API_KEY=sk-your-real-key
SEMANTIC_SCHOLAR_API_KEY=your-optional-key
```

The system will automatically load these via `dotenv`.

### 4.3 Verify API Access

(Optional) Run your local test script to confirm environment loading:

```bash
python api_test.py
```

---

## 5. Usage Examples

### 5.1 Fetch Publications

```bash
python fetch_publications.py --name "Yoshua Bengio" \
  --affiliation "University of Montreal" \
  --department "CS" \
  --top_k 30
```

This creates `data/professors/yoshua_bengio.json`.

### 5.2 Process Professor

```bash
python process_professor.py data/professors/yoshua_bengio.json
```

### 5.3 Process Student

```bash
python process_student.py --json data/students/sample_student.json
```

Both `.pkl` and `.npy` fingerprints will be stored in `student_embeddings/`.

### 5.4 Run Alignment

```bash
python run_alignment.py \
  --prof_name "Yoshua Bengio" \
  --affiliation "University of Montreal" \
  --student_json data/students/sample_student.json \
  --department "CS" \
  --output results/sample_alignment.json
```

### 5.5 Batch Mode (Optional)

Match all processed students against all cached professors:

```bash
python match_and_generate.py --batch
```

---

## 6. Key Modules Explained

| Script                    | Purpose                                                                          |
| ------------------------- | -------------------------------------------------------------------------------- |
| **fetch_publications.py** | Retrieves and normalizes professor publications from multiple sources.           |
| **process_professor.py**  | Converts publication JSON into semantic embeddings and a fingerprint.            |
| **process_student.py**    | Parses structured student data or résumé text and produces embeddings.           |
| **match_and_generate.py** | Performs vector-based alignment and generates outputs (summaries, emails, SOPs). |
| **run_alignment.py**      | Lightweight orchestrator for single-pair alignment using cached embeddings.      |
| **embeddings_utils.py**   | Handles text-to-embedding conversion, averaging, and cosine similarity.          |

---

## 7. Model and Embedding Details

* **Default model:** `all-mpnet-base-v2` (768-dimensional)
* **Fallback model:** `all-MiniLM-L6-v2`
* **Optional backend:** OpenAI `text-embedding-3-large`
* **Research Fingerprint:** Mean vector of all per-paper (or per-paragraph) embeddings
* **Similarity Metric:** Cosine similarity ∈ [0, 1]

---

## 8. Output Interpretation

| Field              | Description                                                  |
| ------------------ | ------------------------------------------------------------ |
| `alignment_score`  | Composite similarity between student and professor profiles. |
| `match_level`      | `strong` ≥ 0.70, `moderate` ≥ 0.50, `weak` otherwise.        |
| `matched_papers`   | Top papers most similar to the student’s embedding.          |
| `research_summary` | LLM-generated 3-part summary of the professor’s research.    |
| `email_draft`      | Personalized outreach email (120-180 words).                 |
| `sop_draft`        | Three-paragraph Statement of Purpose tailored to alignment.  |
| `recommendations`  | Advice on improving alignment or next steps.                 |

---

## 9. Best Practices

* Always verify the selected author identity before processing.
* Run `process_professor.py` and `process_student.py` before alignment to avoid re-encoding.
* Keep `.env` private; only commit `.env.example`.
* Clear `.pub_cache/` periodically to refresh outdated publication data.

---

## 10. Common Issues and Fixes

| Problem                      | Likely Cause                    | Fix                                                            |
| ---------------------------- | ------------------------------- | -------------------------------------------------------------- |
| `OPENAI_API_KEY` not found   | `.env` not configured           | Copy `.env.example` and fill keys                              |
| Alignment score always weak  | Few overlapping research topics | Increase paper count or improve student data                   |
| Semantic Scholar fetch fails | Network or API rate limit       | Try after delay or use CrossRef fallback                       |
| JSON serialization error     | Numpy arrays in output          | Use provided `convert_ndarrays()` helper (already implemented) |

---

## 11. Extending the System

Possible contributions for open-source collaborators:

* Integrate new data sources (e.g., ArXiv API, Scopus)
* Add visualizations for alignment heatmaps
* Improve prompt templates for LLM generation
* Build a simple web UI or CLI dashboard
* Implement caching and rate-limit handling for multiple APIs

---

## 12. License and Citation

This project is released under a **Custom Open License (Non-Commercial + Permission for Commercial Use)**.  
It is intended for **educational and research purposes**, allowing learning, modification, and non-commercial sharing.  
**Commercial use or redistribution** of any part of this project requires **prior written consent** from the author.

See the [`LICENSE`](./LICENSE.md) file for complete terms and conditions.

**Credits:**  
> Developed by **Nikunj Indoriya** as an educational and open initiative  
> to explore intelligent professor–student research alignment systems  
> and serve as a foundation for future startup and academic collaborations.


---

This document serves as the technical and operational reference for developers and contributors.