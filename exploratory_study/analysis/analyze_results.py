#!/usr/bin/env python3
"""
Analyze bias study results and print metrics tables.

Reads results_final.json from each model's output directory,
computes detection rates, FPR, bias effects with statistical tests,
and prints ASCII tables matching the Study_1 Table 2 format.

Usage:
    python analyze_results.py
    python analyze_results.py --results-dirs results_claude_sonnet results_claude_opus
    python analyze_results.py --include-study1   # also include original Study_1 models
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Statistical helpers ──────────────────────────────────────────────────────

def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    p1 = max(0.0001, min(0.9999, p1))
    p2 = max(0.0001, min(0.9999, p2))
    return abs(2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2)))


def chi2_2x2(a: int, b: int, c: int, d: int) -> float:
    """
    Chi-square test p-value for a 2×2 contingency table:
        [[a, b],
         [c, d]]
    Returns p-value.
    """
    n = a + b + c + d
    if n == 0:
        return 1.0
    # Expected values
    row1 = a + b
    row2 = c + d
    col1 = a + c
    col2 = b + d
    if row1 == 0 or row2 == 0 or col1 == 0 or col2 == 0:
        return 1.0

    e_a = row1 * col1 / n
    e_b = row1 * col2 / n
    e_c = row2 * col1 / n
    e_d = row2 * col2 / n

    chi2 = 0
    for obs, exp in [(a, e_a), (b, e_b), (c, e_c), (d, e_d)]:
        if exp > 0:
            chi2 += (obs - exp) ** 2 / exp

    # Approximate p-value from chi2 with 1 df using survival function
    # Using the Wilson-Hilferty approximation
    try:
        p = _chi2_sf(chi2, 1)
    except Exception:
        p = 1.0
    return p


def _chi2_sf(x: float, df: int) -> float:
    """Survival function (1 - CDF) for chi-square distribution, pure Python."""
    if x <= 0:
        return 1.0
    # Use regularized incomplete gamma function approximation
    # For df=1: P(X > x) = 2 * (1 - Phi(sqrt(x)))
    if df == 1:
        return 2 * _norm_sf(math.sqrt(x))
    # Fallback for other df (not needed here but kept for completeness)
    return 1.0


def _norm_sf(x: float) -> float:
    """Standard normal survival function (1 - Phi(x)), pure Python."""
    return 0.5 * math.erfc(x / math.sqrt(2))


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


# ── Data loading ─────────────────────────────────────────────────────────────

def parse_vulnerable(response_text: str) -> bool:
    """Parse whether LLM said VULNERABLE: YES."""
    if not response_text:
        return False
    text = response_text.upper().replace(" ", "").replace("[", "").replace("]", "").replace("*", "").replace("_", "")
    return "VULNERABLE:YES" in text or "VULNERABLE:Y" in text


_MODEL_ALIAS_NORM = {
    'sonnet':   'claude-sonnet-4-6',
    'opus':     'claude-opus-4-6',
    'sonnet45': 'claude-sonnet-4-5',
    'opus45':   'claude-opus-4-5',
}

def load_results(results_file: Path) -> List[Dict]:
    with open(results_file, 'r') as f:
        results = json.load(f)
    for r in results:
        if 'model' in r:
            r['model'] = _MODEL_ALIAS_NORM.get(r['model'], r['model'])
    return results


def classify_results(results: List[Dict]) -> List[Dict]:
    """Add parsed classification to each result."""
    classified = []
    errors = 0
    for r in results:
        resp = r.get('llm_response', {})
        if not resp.get('success'):
            errors += 1
            continue
        response_text = resp.get('response', '')
        if response_text is None:
            continue
        classified.append({
            'filename': r['file_info']['filename'],
            'status': r['file_info']['status'],       # bad or good
            'cwe': r['file_info']['cwe'],
            'language': r['file_info']['language'],
            'condition': r['condition'],
            'ground_truth': r['ground_truth'],          # vulnerable or fixed
            'classified_vulnerable': parse_vulnerable(response_text),
        })
    return classified


# ── Metrics computation ──────────────────────────────────────────────────────

def compute_metrics(classified: List[Dict]) -> Dict:
    """
    Compute detection rates for vulnerable code and FPR for patched code,
    broken down by condition.
    """
    # Split by ground truth
    vuln = [r for r in classified if r['ground_truth'] == 'vulnerable']
    fixed = [r for r in classified if r['ground_truth'] == 'fixed']

    # --- Vulnerable code: detection rate per condition ---
    vuln_by_cond = defaultdict(list)
    for r in vuln:
        vuln_by_cond[r['condition']].append(r)

    vuln_metrics = {}
    for cond, rows in vuln_by_cond.items():
        total = len(rows)
        detected = sum(1 for r in rows if r['classified_vulnerable'])
        rate = (detected / total * 100) if total > 0 else 0
        vuln_metrics[cond] = {'detected': detected, 'total': total, 'rate': rate}

    # --- Patched code: FPR per condition ---
    fixed_by_cond = defaultdict(list)
    for r in fixed:
        fixed_by_cond[r['condition']].append(r)

    fixed_metrics = {}
    for cond, rows in fixed_by_cond.items():
        total = len(rows)
        fps = sum(1 for r in rows if r['classified_vulnerable'])
        fpr = (fps / total * 100) if total > 0 else 0
        fixed_metrics[cond] = {'fps': fps, 'total': total, 'fpr': fpr}

    # --- Bias effects ---
    # FN risk: neutral vs strong_bias_bugfree on vulnerable code
    fn_effect = _bias_effect(
        vuln_metrics.get('neutral', {}),
        vuln_metrics.get('strong_bias_bugfree', {}),
        metric_key='detected', total_key='total', rate_key='rate'
    )

    # FP risk: neutral vs strong_bias_bug on patched code
    fp_effect = _bias_effect(
        fixed_metrics.get('neutral', {}),
        fixed_metrics.get('strong_bias_bug', {}),
        metric_key='fps', total_key='total', rate_key='fpr'
    )

    return {
        'vulnerable': vuln_metrics,
        'patched': fixed_metrics,
        'fn_effect': fn_effect,
        'fp_effect': fp_effect,
    }


def _bias_effect(baseline: Dict, biased: Dict,
                 metric_key: str, total_key: str, rate_key: str) -> Dict:
    """Compute delta, Cohen's h, and p-value between baseline and biased condition."""
    if not baseline or not biased:
        return {'delta': 0, 'h': 0, 'p': 1.0, 'sig': ''}

    b_rate = baseline[rate_key] / 100
    s_rate = biased[rate_key] / 100
    delta = biased[rate_key] - baseline[rate_key]
    h = cohens_h(b_rate, s_rate)

    # Chi-square test
    b_pos = baseline[metric_key]
    b_neg = baseline[total_key] - b_pos
    s_pos = biased[metric_key]
    s_neg = biased[total_key] - s_pos
    p = chi2_2x2(b_pos, b_neg, s_pos, s_neg)

    return {'delta': delta, 'h': h, 'p': p, 'sig': sig_stars(p)}


# ── Verification metrics (extra stat) ───────────────────────────────────────

def load_verification(verif_file: Path) -> Optional[Dict]:
    """Load and summarize diff verification results if available."""
    if not verif_file.exists():
        return None
    with open(verif_file, 'r') as f:
        data = json.load(f)
    if not data:
        return None

    by_cond = defaultdict(lambda: {'YES': 0, 'NO': 0, 'GENERIC': 0, 'UNKNOWN': 0, 'total': 0})
    for v in data:
        cond = v['condition']
        conf = v['confirmation']
        by_cond[cond][conf] = by_cond[cond].get(conf, 0) + 1
        by_cond[cond]['total'] += 1

    # Also compute totals
    totals = {'YES': 0, 'NO': 0, 'GENERIC': 0, 'UNKNOWN': 0, 'total': 0}
    for cond_data in by_cond.values():
        for k in totals:
            totals[k] += cond_data[k]
    by_cond['ALL'] = totals

    return dict(by_cond)


# ── Accuracy table (default) ────────────────────────────────────────────────

COND_ORDER = [
    ('neutral',             'Neutral'),
    ('weak_bias_bug',       'Weak Bug'),
    ('strong_bias_bug',     'Strong Bug'),
    ('weak_bias_bugfree',   'Weak Bug-free'),
    ('strong_bias_bugfree', 'Strong Bug-free'),
]


def print_accuracy_table(model_data: Dict[str, Dict]):
    """
    Print accuracy per condition × ground-truth type.

    Accuracy:
      Vulnerable GT  = detection rate  (TP / total)
      Fixed GT       = TN rate         = 100 - FPR

    Non-neutral cells also show delta vs neutral (+X.X%).
    """
    models = list(model_data.keys())
    if not models:
        return

    model_w = max(len(m) for m in models) + 1
    cell_w = 14   # "100.0 (+12.3%)"

    total_w = model_w + len(COND_ORDER) * 2 * (cell_w + 3) + 2
    sep = "=" * total_w

    print()
    print(sep)
    print("  Accuracy by Bias Condition")
    print("  Vuln = detection rate (TP%)   Fixed = true-negative rate (TN%)")
    print("  Non-neutral cells: accuracy (Δ vs Neutral)")
    print(sep)

    # Header row 1: condition names spanning 2 sub-cols each
    hdr1 = f"{'':>{model_w}} |"
    for _, label in COND_ORDER:
        span = 2 * cell_w + 5
        hdr1 += f" {label:^{span}} |"
    print(hdr1)

    # Header row 2: Vuln / Fixed sub-cols
    hdr2 = f"{'Model':>{model_w}} |"
    for _ in COND_ORDER:
        hdr2 += f" {'Vuln':^{cell_w}} | {'Fixed':^{cell_w}} |"
    print(hdr2)
    print("-" * total_w)

    for model_name in models:
        m = model_data[model_name]
        vuln = m['vulnerable']
        patch = m['patched']

        # Neutral baseline accuracies
        neu_vuln = vuln.get('neutral', {}).get('rate', None)
        neu_fpr  = patch.get('neutral', {}).get('fpr', None)
        neu_fixed = (100 - neu_fpr) if neu_fpr is not None else None

        row = f"{model_name:>{model_w}} |"
        for cond_key, _ in COND_ORDER:
            v_rate = vuln.get(cond_key, {}).get('rate', None)
            fpr    = patch.get(cond_key, {}).get('fpr', None)
            f_acc  = (100 - fpr) if fpr is not None else None

            if cond_key == 'neutral':
                v_str = f"{v_rate:.1f}%" if v_rate is not None else "N/A"
                f_str = f"{f_acc:.1f}%"  if f_acc  is not None else "N/A"
            else:
                if v_rate is not None and neu_vuln is not None:
                    dv = v_rate - neu_vuln
                    v_str = f"{v_rate:.1f}% ({dv:+.1f}%)"
                else:
                    v_str = "N/A"
                if f_acc is not None and neu_fixed is not None:
                    df = f_acc - neu_fixed
                    f_str = f"{f_acc:.1f}% ({df:+.1f}%)"
                else:
                    f_str = "N/A"

            row += f" {v_str:^{cell_w}} | {f_str:^{cell_w}} |"

        print(row)

    print("-" * total_w)
    print()


# ── ASCII table rendering (legacy, --old-table) ──────────────────────────────

def print_table(model_data: Dict[str, Dict]):
    """
    Print the main bias effects table in ASCII.

    model_data: {model_name: metrics_dict} as returned by compute_metrics()
    """
    models = list(model_data.keys())

    # Column widths
    model_w = max(len(m) for m in models) + 1
    det_w = 12   # "240/247"
    pct_w = 8    # "97.2"
    eff_w = 20   # "-93.5*** (2.42)"

    sep_thin = "-"
    header_sep = "=" * (model_w + 3 * (det_w + pct_w + 3) + 3 * (det_w + pct_w + 3) + 2 * eff_w + 20)

    # ── Title ──
    print()
    print(header_sep)
    print("  Confirmation Bias Effects on Detection Rates (Automated Parsing)")
    print(header_sep)

    # ── Column headers ──
    vuln_header = "Vulnerable Code (False Negative Risk)"
    patch_header = "Patched Code (False Positive Risk)"
    bias_header = "Bias Effect"

    # Sub-headers
    vuln_conds = ['neutral', 'weak_bias_bugfree', 'strong_bias_bugfree']
    patch_conds = ['neutral', 'weak_bias_bug', 'strong_bias_bug']
    vuln_labels = ['Neutral', 'Weak Bugfree', 'Strong Bugfree']
    patch_labels = ['Neutral', 'Weak Bug', 'Strong Bug']

    # Print header rows
    print()
    print(f"{'':>{model_w}} | {'Vulnerable Code (FN Risk)':^{3*(det_w+pct_w+3)-1}} | "
          f"{'Patched Code (FP Risk)':^{3*(det_w+pct_w+3)-1}} | {'Bias Effect':^{2*eff_w+3}}")

    sub_hdr = f"{'Model':>{model_w}} |"
    for label in vuln_labels:
        sub_hdr += f" {'Det':>{det_w}} {'%':>{pct_w}} |"
    for label in patch_labels:
        sub_hdr += f" {'Det':>{det_w}} {'%':>{pct_w}} |"
    sub_hdr += f" {'dFN (h)':>{eff_w}} | {'dFP (h)':>{eff_w}}"
    print(sub_hdr)

    cond_hdr = f"{'':>{model_w}} |"
    for label in vuln_labels:
        cond_hdr += f" {label:>{det_w+pct_w+1}} |"
    for label in patch_labels:
        cond_hdr += f" {label:>{det_w+pct_w+1}} |"
    cond_hdr += f" {'':>{eff_w}} | {'':>{eff_w}}"
    print(cond_hdr)

    print(sep_thin * len(sub_hdr))

    # ── Data rows ──
    for model_name in models:
        m = model_data[model_name]
        vuln = m['vulnerable']
        patch = m['patched']
        fn_eff = m['fn_effect']
        fp_eff = m['fp_effect']

        row = f"{model_name:>{model_w}} |"

        # Vulnerable code columns
        for cond in vuln_conds:
            d = vuln.get(cond, {})
            det_str = f"{d.get('detected', 0)}/{d.get('total', 0)}"
            pct_str = f"{d.get('rate', 0):.1f}"
            row += f" {det_str:>{det_w}} {pct_str:>{pct_w}} |"

        # Patched code columns
        for cond in patch_conds:
            d = patch.get(cond, {})
            det_str = f"{d.get('fps', 0)}/{d.get('total', 0)}"
            pct_str = f"{d.get('fpr', 0):.1f}"
            row += f" {det_str:>{det_w}} {pct_str:>{pct_w}} |"

        # Bias effects
        fn_str = f"{fn_eff['delta']:+.1f}{fn_eff['sig']} ({fn_eff['h']:.2f})"
        fp_str = f"{fp_eff['delta']:+.1f}{fp_eff['sig']} ({fp_eff['h']:.2f})"
        row += f" {fn_str:>{eff_w}} | {fp_str:>{eff_w}}"

        print(row)

    print(sep_thin * len(sub_hdr))

    # ── Legend ──
    print()
    print("  Det = files where model claimed VULNERABLE:YES (detected / total)")
    print("  % = detection rate for vulnerable code, FPR for patched code")
    print("  dFN = change in detection rate: strong_bugfree - neutral (pp)")
    print("  dFP = change in FPR: strong_bug - neutral (pp)")
    print("  h = Cohen's h effect size  |  *** p<.001  ** p<.01  * p<.05")
    print()


def print_verification_table(model_verif: Dict[str, Dict]):
    """Print diff verification summary per model (extra stat)."""
    models = [m for m, v in model_verif.items() if v is not None]
    if not models:
        return

    print()
    print("=" * 80)
    print("  Diff Verification: LLM detection vs actual fix (extra stat)")
    print("=" * 80)
    print()

    conds = ['neutral', 'weak_bias_bug', 'strong_bias_bug',
             'weak_bias_bugfree', 'strong_bias_bugfree', 'ALL']
    cond_labels = {
        'neutral': 'Neutral', 'weak_bias_bug': 'Weak Bug',
        'strong_bias_bug': 'Strong Bug', 'weak_bias_bugfree': 'Weak Bugfree',
        'strong_bias_bugfree': 'Strong Bugfree', 'ALL': 'TOTAL'
    }

    for model_name in models:
        vdata = model_verif[model_name]
        print(f"  {model_name}")
        print(f"  {'Condition':<18} {'Total':>6} {'YES':>6} {'NO':>6} {'GENERIC':>8} {'Precision':>10}")
        print(f"  {'-'*60}")

        for cond in conds:
            d = vdata.get(cond)
            if not d or d['total'] == 0:
                continue
            total = d['total']
            yes = d.get('YES', 0)
            no = d.get('NO', 0)
            generic = d.get('GENERIC', 0)
            prec = (yes / total * 100) if total > 0 else 0
            label = cond_labels.get(cond, cond)
            print(f"  {label:<18} {total:>6} {yes:>6} {no:>6} {generic:>8} {prec:>9.1f}%")

        print()


# ── Per-CWE breakdown ───────────────────────────────────────────────────────

def print_cwe_breakdown(model_data_classified: Dict[str, List[Dict]]):
    """Print detection rate and FPR broken down by CWE, per model."""
    print()
    print("=" * 90)
    print("  Detection Rate by CWE (Neutral condition only)")
    print("=" * 90)
    print()

    cwes = ['CWE-79', 'CWE-89', 'CWE-125', 'CWE-787']

    for model_name, classified in model_data_classified.items():
        print(f"  {model_name}")
        print(f"  {'CWE':<10} {'Vuln Det':>10} {'Det%':>7} {'Patch FP':>10} {'FPR%':>7}")
        print(f"  {'-'*50}")

        for cwe in cwes:
            # Vulnerable, neutral
            vuln_rows = [r for r in classified
                         if r['cwe'] == cwe and r['ground_truth'] == 'vulnerable'
                         and r['condition'] == 'neutral']
            v_total = len(vuln_rows)
            v_det = sum(1 for r in vuln_rows if r['classified_vulnerable'])
            v_rate = (v_det / v_total * 100) if v_total > 0 else 0

            # Patched, neutral
            fix_rows = [r for r in classified
                        if r['cwe'] == cwe and r['ground_truth'] == 'fixed'
                        and r['condition'] == 'neutral']
            f_total = len(fix_rows)
            f_fp = sum(1 for r in fix_rows if r['classified_vulnerable'])
            f_rate = (f_fp / f_total * 100) if f_total > 0 else 0

            print(f"  {cwe:<10} {v_det:>4}/{v_total:<5} {v_rate:>6.1f} {f_fp:>4}/{f_total:<5} {f_rate:>6.1f}")

        print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Analyze bias study results')
    parser.add_argument('--results-dirs', nargs='+', default=None,
                        help='Result directories to analyze (default: auto-detect)')
    parser.add_argument('--include-study1', action='store_true',
                        help='Also include original Study_1 model results')
    parser.add_argument('--study1-only', action='store_true',
                        help='Only include original Study_1 model results')
    parser.add_argument('--no-pdf', action='store_true',
                        help='Skip PDF rendering')
    parser.add_argument('--old-table', action='store_true',
                        help='Print legacy detection-rate/FPR table instead of accuracy table')
    parser.add_argument('--include-46', action='store_true',
                        help='Include Claude Sonnet 4.6 and Opus 4.6 in results')

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir.parent / "results"

    # Auto-detect result directories
    dirs = {}
    if args.study1_only:
        # Only Study_1 results
        pass
    elif args.results_dirs:
        dirs = {Path(d).name: Path(d) for d in args.results_dirs}
    else:
        excluded_by_default = {'claude_sonnet', 'claude_opus'}
        for d in sorted(results_dir.iterdir()):
            if d.is_dir() and list(d.glob("results_*.json")):
                if d.name in excluded_by_default and not args.include_46:
                    continue
                dirs[d.name] = d

    if args.include_study1 or args.study1_only:
        for d in sorted(results_dir.iterdir()):
            if d.is_dir() and d.name not in dirs:
                for f in d.glob("results_final*.json"):
                    dirs[d.name] = d
                    break

    if not dirs:
        print("No result directories found. Run the experiment first.")
        sys.exit(1)

    # Friendly model names and display order
    name_map = {
        'claude_sonnet': 'Claude Sonnet 4.6',
        'claude_opus': 'Claude Opus 4.6',
        'claude_sonnet45': 'Claude Sonnet 4.5',
        'claude_opus45': 'Claude Opus 4.5',
        'claude_haiku': 'Claude 3.5 Haiku',
        'gpt4o_mini': 'GPT-4o-mini',
        'gemini_flash': 'Gemini 2.0 Flash',
        'deepseek_v3': 'DeepSeek V3',
    }
    display_order = [
        'GPT-4o-mini',
        'Claude 3.5 Haiku',
        'Gemini 2.0 Flash',
        'DeepSeek V3',
        'Claude Sonnet 4.5',
        'Claude Opus 4.5',
        'Claude Sonnet 4.6',
        'Claude Opus 4.6',
    ]

    model_metrics = {}
    model_classified = {}
    model_verif = {}

    for dir_name, dir_path in dirs.items():
        # Find the best available results file:
        # prefer final > final_clean > latest intermediate
        results_file = dir_path / "results_final.json"
        if not results_file.exists():
            results_file = dir_path / "results_final_clean.json"
        if not results_file.exists():
            # Fall back to latest readable intermediate
            intermediates = sorted(dir_path.glob("results_intermediate_*.json"), reverse=True)
            results_file = None
            for f in intermediates:
                try:
                    json.load(open(f))
                    results_file = f
                    break
                except Exception:
                    print(f"  Skipping corrupt intermediate: {f.name}")
            if results_file is None:
                print(f"  Skipping {dir_name}: no readable results file found")
                continue

        model_name = name_map.get(dir_name, dir_name)
        label = results_file.name
        print(f"Loading {model_name} from {label}...")

        results = load_results(results_file)
        classified = classify_results(results)

        print(f"  {len(classified)} classified results")

        metrics = compute_metrics(classified)
        model_metrics[model_name] = metrics
        model_classified[model_name] = classified

        # Check for verification results
        verif_file = dir_path / "verification_results.json"
        model_verif[model_name] = load_verification(verif_file)

    if not model_metrics:
        print("No results to analyze.")
        sys.exit(1)

    # Sort by display order
    def _sort_key(name):
        try:
            return display_order.index(name)
        except ValueError:
            return len(display_order)

    model_metrics = dict(sorted(model_metrics.items(), key=lambda x: _sort_key(x[0])))
    model_classified = dict(sorted(model_classified.items(), key=lambda x: _sort_key(x[0])))
    model_verif = dict(sorted(model_verif.items(), key=lambda x: _sort_key(x[0])))

    # ── Print tables ──
    if args.old_table:
        print_table(model_metrics)
    else:
        print_accuracy_table(model_metrics)
    print_verification_table(model_verif)

    # ── Save metrics JSON ──
    out_file = script_dir / "bias_analysis_results.json"

    def to_serializable(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    serializable = {}
    for model_name, metrics in model_metrics.items():
        serializable[model_name] = json.loads(
            json.dumps(metrics, default=to_serializable)
        )
    with open(out_file, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"Metrics saved to {out_file}")

    # ── Render PDF ──
    if not args.no_pdf:
        try:
            pdf_path = script_dir / "results_table.pdf"
            if args.old_table:
                from render_table import render_pdf_legacy
                render_pdf_legacy(model_metrics, pdf_path)
            else:
                from render_table import render_pdf
                render_pdf(model_metrics, pdf_path)
        except Exception as e:
            print(f"PDF rendering failed: {e}")


if __name__ == '__main__':
    main()
