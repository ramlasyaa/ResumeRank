"""
main.py
-------
Entry point for ResumeRank.

Usage:
    python main.py
    python main.py --method bert
    python main.py --jd path/to/jd.txt --resumes path/to/folder/

Steps it does:
1. Read the job description from job_description.txt
2. Load all resumes from resumes/ folder
3. Rank them using TF-IDF (or BERT if --method bert)
4. Print a ranked table to the terminal
5. Save results to results/ranked_resumes.csv
"""

import os
import argparse
import pandas as pd
from tabulate import tabulate

import config
from extract_text import load_all_resumes, extract_text
from ranker import rank_resumes


def load_job_description(jd_path):
    """Read the job description from a text file."""
    if not os.path.exists(jd_path):
        print(f"\n[ERROR] Job description file not found: {jd_path}")
        print("  Create a file called job_description.txt in the project folder.")
        exit(1)

    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read().strip()

    if not jd_text:
        print("[ERROR] job_description.txt is empty!")
        exit(1)

    print(f"✅ Job description loaded: {len(jd_text.split())} words")
    return jd_text


def print_results(ranked, method):
    """Print a nicely formatted results table to the terminal."""

    print(f"\n{'='*60}")
    print(f"  RESULTS — Ranked by {method.upper()} Similarity")
    print(f"{'='*60}\n")

    table_data = []
    for rank, (filename, score) in enumerate(ranked, start=1):
        # Convert score to percentage string
        pct = f"{score * 100:.1f}%"

        # Visual match indicator
        if score >= 0.6:
            indicator = "🟢 Strong Match"
        elif score >= 0.35:
            indicator = "🟡 Moderate Match"
        else:
            indicator = "🔴 Weak Match"

        table_data.append([rank, filename, pct, indicator])

    headers = ["Rank", "Resume File", "Match Score", "Match Level"]
    print(tabulate(table_data, headers=headers, tablefmt="rounded_outline"))


def save_results(ranked, method, output_path):
    """Save ranked results to a CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rows = [
        {
            "Rank":         rank,
            "Resume File":  filename,
            "Score":        round(score, 4),
            "Score (%)":    f"{score * 100:.1f}%",
            "Method":       method
        }
        for rank, (filename, score) in enumerate(ranked, start=1)
    ]

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\n💾 Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="ResumeRank — Automated Resume Screening"
    )
    parser.add_argument(
        "--jd",
        type=str,
        default=config.JD_FILE,
        help="Path to job description text file"
    )
    parser.add_argument(
        "--resumes",
        type=str,
        default=config.RESUMES_FOLDER,
        help="Folder containing resume files (PDF/DOCX/TXT)"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["tfidf", "bert"],
        default=config.RANKING_METHOD,
        help="Ranking method: 'tfidf' (fast) or 'bert' (accurate)"
    )
    parser.add_argument(
        "--top",
        type=int,
        default=config.TOP_N,
        help="How many top results to show"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  ResumeRank — Automated Resume Screening System")
    print(f"  Method: {args.method.upper()}")
    print("=" * 60)

    # --- Step 1: Load Job Description ---
    jd_text = load_job_description(args.jd)

    # --- Step 2: Load Resumes ---
    resumes = load_all_resumes(args.resumes)

    if not resumes:
        exit(1)

    # --- Step 3: Rank ---
    print(f"\n🔍 Ranking {len(resumes)} resumes using {args.method.upper()}...")
    ranked = rank_resumes(jd_text, resumes, method=args.method)

    # Apply top N filter
    ranked = ranked[:args.top]

    # --- Step 4: Print Results ---
    print_results(ranked, args.method)

    # --- Step 5: Save CSV ---
    save_results(ranked, args.method, config.OUTPUT_CSV)


if __name__ == "__main__":
    main()
