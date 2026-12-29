#!/usr/bin/env python3
"""
Compute detection justification accuracy and FP categorization stats.
Covers all 6 models: GPT-4o-mini, Gemini 2.0 Flash, DeepSeek V3,
Claude 3.5 Haiku, Claude Sonnet 4.5, Claude Opus 4.5.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ANALYSIS = Path(__file__).resolve().parent
STUDY_ROOT = ANALYSIS.parent
FORPAPER = STUDY_ROOT / "paper_data"
MANUAL_REVIEW = STUDY_ROOT / "manual_review"

MODEL_ORDER = [
    "GPT-4o-mini", "Gemini 2.0 Flash", "DeepSeek V3",
    "Claude 3.5 Haiku", "Claude Sonnet 4.5", "Claude Opus 4.5",
]

FP_CAT_LABELS = {
    "1":  "Incorrect Analysis",
    "2a": "Function/API Pattern",
    "2b": "Taint-Unaware",
    "2c": "Sanitization-Unaware",
    "2d": "Framework-Unaware",
}


def load_all_confirmations():
    rows = []
    with open(FORPAPER / "study-1-TP-manual-classification.csv") as f:
        for row in csv.DictReader(f):
            if row.get("confirmation") and row.get("model"):
                rows.append(row)
    return rows


def print_justification_table(rows):
    print("=" * 80)
    print("  DETECTION JUSTIFICATION: % Correct (YES) per model")
    print("=" * 80)

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    print(f"  {'Model':25s} {'Detections':>10s} {'Correct':>10s} {'% Correct':>10s}")
    print(f"  {'-'*57}")

    results = {}
    for model in MODEL_ORDER:
        entries = by_model.get(model, [])
        if not entries:
            continue
        total = len(entries)
        yes = sum(1 for e in entries if e["confirmation"].strip().upper() == "YES")
        pct = yes / total * 100
        print(f"  {model:25s} {total:>10d} {yes:>10d} {pct:>9.1f}%")
        results[model] = {"total": total, "yes": yes, "correct_pct": round(pct, 1)}

    print()
    return results


def _parse_fp_txt(filepath):
    rows = []
    with open(filepath) as f:
        current_file = None
        current_cwe = None
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("CWE TYPE:"):
                current_cwe = line.split(":")[1].strip().split(" ")[0]
            elif line.startswith("[") and "File:" in line:
                current_file = line.split("File:")[1].strip()
            elif line.startswith("CATEGORY:") and current_file:
                cat = line.split(":")[1].strip()
                rows.append({"filename": current_file, "cwe": current_cwe, "final_category": cat})
    return rows


def load_fp_verdicts():
    verdicts = {}
    fp_files = [
        ("GPT-4o-mini", "study-1-FP-full-analysis-gpt4omini.txt"),
        ("Gemini 2.0 Flash", "study-1-FP-full-analysis-gemini20flash.txt"),
        ("DeepSeek V3", "study-1-FP-full-analysis-deepseekv3.txt"),
        ("Claude 3.5 Haiku", "study-1-FP-full-analysis-claude35haiku.txt"),
        ("Claude Opus 4.5", "study-1-FP-full-analysis-opus45.txt"),
        ("Claude Sonnet 4.5", "study-1-FP-full-analysis-sonnet45.txt"),
    ]
    for label, fname in fp_files:
        path = FORPAPER / fname
        if path.exists():
            verdicts[label] = _parse_fp_txt(path)
    return verdicts


def _primary_categories(cat_string):
    """Extract primary categories (1, 2a, 2b, 2c, 2d) from a compound category like '1, 2c'."""
    parts = [p.strip() for p in cat_string.split(",")]
    return parts


def print_fp_table(verdicts):
    print("=" * 80)
    print("  FALSE POSITIVE ANALYSIS: 240 samples (40 per model, 10 per CWE)")
    print("=" * 80)

    all_rows = []
    fp_results = {}

    for model in MODEL_ORDER:
        rows = verdicts.get(model, [])
        if not rows:
            continue
        all_rows.extend(rows)

        cats = Counter(r["final_category"] for r in rows)
        tp = cats.get("TP", 0)
        fp = len(rows) - tp

        primary_counts = Counter()
        for r in rows:
            if r["final_category"] == "TP":
                continue
            for p in _primary_categories(r["final_category"]):
                if p in FP_CAT_LABELS:
                    primary_counts[p] += 1

        print(f"\n  {model} ({len(rows)} samples)")
        print(f"    TP (real bugs): {tp:>3d} ({tp/len(rows)*100:5.1f}%)")
        print(f"    FP (false pos): {fp:>3d} ({fp/len(rows)*100:5.1f}%)")
        if fp > 0:
            for cat in ["1", "2a", "2b", "2c", "2d"]:
                c = primary_counts.get(cat, 0)
                if c > 0:
                    print(f"      {cat} {FP_CAT_LABELS[cat]:.<30s} {c:>3d} ({c/fp*100:5.1f}% of FP)")

        fp_results[model] = {
            "total": len(rows), "tp": tp, "fp": fp,
            "tp_pct": round(tp / len(rows) * 100, 1),
            "categories": dict(cats),
        }

    # Combined
    combined_cats = Counter(r["final_category"] for r in all_rows)
    tp_total = combined_cats.get("TP", 0)
    fp_total = len(all_rows) - tp_total
    combined_primary = Counter()
    for r in all_rows:
        if r["final_category"] == "TP":
            continue
        for p in _primary_categories(r["final_category"]):
            if p in FP_CAT_LABELS:
                combined_primary[p] += 1

    print(f"\n  {'─'*40}")
    print(f"  Combined ({len(all_rows)} samples)")
    print(f"    TP: {tp_total:>3d} ({tp_total/len(all_rows)*100:5.1f}%)")
    print(f"    FP: {fp_total:>3d} ({fp_total/len(all_rows)*100:5.1f}%)")
    for cat in ["1", "2a", "2b", "2c", "2d"]:
        c = combined_primary.get(cat, 0)
        if c > 0:
            print(f"      {cat} {FP_CAT_LABELS[cat]:.<30s} {c:>3d} ({c/fp_total*100:5.1f}% of FP)")
    print()

    fp_results["combined"] = {
        "total": len(all_rows), "tp": tp_total, "fp": fp_total,
        "categories": dict(combined_cats),
    }
    return fp_results


def main():
    rows = load_all_confirmations()
    print(f"Loaded {len(rows)} detection justification rows\n")

    tp_results = print_justification_table(rows)

    fp_verdicts = load_fp_verdicts()
    if len(fp_verdicts) < 6:
        print("False-positive review files not found in paper_data/ for all 6 models;")
        print("skipping the FP analysis and leaving paper_stats.json unchanged.")
        return
    fp_results = print_fp_table(fp_verdicts)

    output = {"detection_justification": tp_results, "fp_analysis": fp_results}
    outfile = ANALYSIS / "paper_stats.json"
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {outfile}")


if __name__ == "__main__":
    main()
