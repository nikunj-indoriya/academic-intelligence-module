# Academic Intelligence Module

[![License: Custom Non-Commercial](https://img.shields.io/badge/License-Custom%20Non--Commercial-blue.svg)](./LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow.svg)](https://www.python.org/)
[![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen.svg)](https://github.com/nikunj-indoriya/academic-intelligence-module/issues)
[![Status](https://img.shields.io/badge/Status-Active-lightgrey.svg)](https://github.com/nikunj-indoriya/academic-intelligence-module)

An open-source and research-driven system for **professor–student research alignment** using AI-based similarity matching, publication analysis, and LLM-powered generation.  
Designed for educational use and future startup integration.


---

## Features

- **Automated Publication Fetching**  
  Collects professor papers from **Semantic Scholar**, with **CrossRef** and **profile scraping** as fallbacks.  
- **Research Fingerprint Embeddings**  
  Converts papers and student profiles into high-dimensional semantic vectors.  
- **Alignment Scoring**  
  Computes thematic similarity between professor and student embeddings.  
- **LLM-Generated Outputs**  
  Creates concise research summaries, outreach emails, and SOP drafts.  
- **Caching and Reuse**  
  Saves processed embeddings for faster future comparisons.

---

## Project Structure

```text
project_root/
│
├── data/
│   ├── professors/        ←  Publication JSONs
│   └── students/          ←  Student profiles
│
├── prof_embeddings/       ←  Professor fingerprints (.pkl, .npy)
├── student_embeddings/    ←  Student fingerprints (.pkl, .npy)
├── results/               ←  Alignment outputs (JSON)
├── embeddings_utils.py
├── fetch_publications.py
├── process_professor.py
├── process_student.py
├── match_and_generate.py
├── run_alignment.py
├── requirements.txt
└── .env.example
````

---

## Setup

### 1. Create Environment and Install Dependencies

```bash
python -m venv acadgpt
source acadgpt/bin/activate       # Linux/Mac
acadgpt\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Add API Keys

Copy `.env.example` and fill in your credentials:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=sk-your-key
SEMANTIC_SCHOLAR_API_KEY=optional-key
```

### 3. Verify Installation

```bash
python api_test.py
```

---

## How to Run

### Fetch and Process a Professor

```bash
python fetch_publications.py --name "Professor Name" --affiliation "University" --top_k 30
python process_professor.py data/professors/professor_name.json
```

### Process a Student Profile

```bash
python process_student.py --json data/students/sample_student.json
```

### Run Alignment

```bash
python run_alignment.py \
  --prof_name "Professor Name" \
  --affiliation "University" \
  --student_json data/students/sample_student.json \
  --department "Department" \
  --output results/sample_alignment.json
```

---

## Documentation

Full usage and workflow guide is available in:

```
docs/USAGE.md
```

---

## Core Modules

| Script                    | Function                                                 |
| ------------------------- | -------------------------------------------------------- |
| **fetch_publications.py** | Retrieves and normalizes professor publications          |
| **process_professor.py**  | Creates embeddings and research fingerprints             |
| **process_student.py**    | Converts student profiles into embeddings                |
| **match_and_generate.py** | Performs alignment and generates summaries, emails, SOPs |
| **run_alignment.py**      | Simplified orchestrator for one professor–student pair   |

---

## 📜 License and Credits

This project is released under a **Custom Open License (Non-Commercial + Permission for Commercial Use)**.  
It is intended for **educational and research purposes**, allowing learning, modification, and non-commercial sharing.  
**Commercial use or redistribution** of any part of this project requires **prior written consent** from the author.

See the [`LICENSE`](./LICENSE.md) file for complete terms and conditions.

**Credits:**  
> Developed by **Nikunj Indoriya** as an educational and open initiative  
> to explore intelligent professor–student research alignment systems  
> and serve as a foundation for future startup and academic collaborations.

---


## Contributing

Contributions are welcome!
Potential improvements include:

* Integrating new data sources (ArXiv, Scopus)
* Building a web dashboard for interactive alignment
* Enhancing prompts and explanation generation
* Improving cache management and error handling
* Exploring new alternate LLMs for alignment purpose

Submit a pull request or open an issue to collaborate.

---

## Connect

If you find this useful or want to contribute, feel free to connect:

* **GitHub:** [https://github.com/nikunj-indoriya](https://github.com/nikunj-indoriya)
* **LinkedIn:** [https://www.linkedin.com/in/nikunj-indoriya](https://www.linkedin.com/in/nikunj-indoriya)

---

> “Education thrives when collaboration meets intelligence.”