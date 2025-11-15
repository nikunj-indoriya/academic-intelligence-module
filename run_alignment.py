#!/usr/bin/env python3
"""
run_alignment.py

Orchestrator script: takes professor name + student JSON and runs alignment pipeline.
"""

import argparse, json, os
import numpy as np
from match_and_generate import match_and_generate, save_results_to_json


# --------------------------------------------------------------------
# Helper: recursively convert numpy arrays and numpy scalars to JSON-safe types
# --------------------------------------------------------------------
def convert_ndarrays(obj):
    """
    Recursively convert numpy arrays, numpy floats, numpy ints, and similar
    objects into JSON-serializable Python primitives.

    This is necessary because match_and_generate returns structures that
    include numpy.ndarray objects (embeddings, similarity scores, etc.),
    which cannot be handled by json.dumps() directly.

    This function allows us to fix serialization without modifying the
    large match_and_generate.py file, keeping this orchestrator stable.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.int16)):
        return int(obj)
    elif isinstance(obj, dict):
        return {k: convert_ndarrays(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarrays(v) for v in obj]
    else:
        return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prof_name", required=True, help="Professor name")
    parser.add_argument("--affiliation", default="", help="Optional affiliation (e.g., Stanford)")
    parser.add_argument("--student_json", required=True, help="Path to student JSON file")
    parser.add_argument("--department", default="", help="Department name")
    parser.add_argument("--output", default="results.json", help="Output JSON path")
    args = parser.parse_args()

    # load student profile
    with open(args.student_json, "r", encoding="utf-8") as f:
        student_profile = json.load(f)

    # run alignment
    professor_info = {"name": args.prof_name, "affiliation": args.affiliation, "department": args.department}
    results = match_and_generate(professor_info, student_profile)

    # ----------------------------------------------------------------
    # Clean numpy arrays before printing or saving
    # This prevents "TypeError: Object of type ndarray is not JSON serializable"
    # ----------------------------------------------------------------
    results_clean = convert_ndarrays(results)

    # print on console
    print(json.dumps(results_clean, indent=2, ensure_ascii=False))

    # save to file
    save_results_to_json(results_clean, args.output)


if __name__ == "__main__":
    main()


# Example usage:
# python run_alignment.py --prof_name "Andrew Ng" --affiliation "Stanford" --student_json data/students/alice.json --output results/alice_andrew_ng.json

# python fetch_publications.py --name "Yoshua Bengio" --affiliation "University of Montreal, Canada" --department "CS" --top_k 30
# python run_alignment.py --prof_name "Yoshua Bengio" --affiliation "University of Montreal, Canada" --student_json data/students/alice_kumar.json --department "CS" --output results/bob_yoshua_bengio.json
