#!/usr/bin/env python3
"""
Render bias analysis results table.

Usage:
    python render_table.py --include-study1      # print to terminal (default)
    python render_table.py --include-study1 --latex   # write LaTeX file
    python render_table.py --include-study1 --pdf     # write PDF file
"""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def load_metrics(script_dir: Path, include_study1: bool, include_claude46: bool = False):
    """Load metrics by running analyze_results logic inline."""
    # Import from sibling module
    sys.path.insert(0, str(script_dir))
    import analyze_results as ar

    CLAUDE46 = {'results_claude_sonnet', 'results_claude_opus'}
    dirs = {}
    for d in sorted(script_dir.glob("results_*")):
        if d.is_dir() and (d / "results_final.json").exists():
            if d.name in CLAUDE46 and not include_claude46:
                continue
            dirs[d.name] = d

    if include_study1:
        study1 = script_dir.parent / "Study_1"
        for d in sorted(study1.glob("results_*")):
            if d.is_dir():
                for f in d.glob("results_final*.json"):
                    dirs[d.name] = d
                    break

    name_map = {
        'results_claude_sonnet': 'Claude Sonnet 4.6',
        'results_claude_opus': 'Claude Opus 4.6',
        'results_claude_sonnet45': 'Claude Sonnet 4.5',
        'results_claude_opus45': 'Claude Opus 4.5',
        'results_claude_haiku': 'Claude 3.5 Haiku',
        'results_gpt4o_mini': 'GPT-4o-mini',
        'results_gemini_flash': 'Gemini 2.0 Flash',
        'results_deepseek_v3': 'DeepSeek V3',
    }

    model_metrics = {}
    for dir_name, dir_path in dirs.items():
        results_file = dir_path / "results_final.json"
        if not results_file.exists():
            results_file = dir_path / "results_final_clean.json"
        if not results_file.exists():
            continue

        model_name = name_map.get(dir_name, dir_name)
        results = ar.load_results(results_file)
        classified = ar.classify_results(results)
        if len(classified) < 10:
            continue  # skip incomplete runs
        model_metrics[model_name] = ar.compute_metrics(classified)

    return model_metrics


COND_ORDER = [
    ('neutral',             'Neutral'),
    ('weak_bias_bug',       'Weak Bug'),
    ('strong_bias_bug',     'Strong Bug'),
    ('weak_bias_bugfree',   'Weak Bug-free'),
    ('strong_bias_bugfree', 'Strong Bug-free'),
]


def render_pdf(model_metrics: dict, output_path: Path):
    models = list(model_metrics.keys())
    if not models:
        print("No complete results to render.")
        return

    # Two sub-columns per condition: Vuln accuracy, Fixed accuracy
    # Non-neutral cells show "XX.X%\n(+X.X%)" with delta vs neutral
    col_headers = ['Model']
    for _, label in COND_ORDER:
        col_headers += [f'{label}\nVuln', f'{label}\nFixed']

    n_cols = 1 + len(COND_ORDER) * 2

    rows = []
    for model in models:
        m = model_metrics[model]
        vuln  = m['vulnerable']
        patch = m['patched']

        neu_vuln  = vuln.get('neutral',  {}).get('rate', None)
        neu_fpr   = patch.get('neutral', {}).get('fpr',  None)
        neu_fixed = (100 - neu_fpr) if neu_fpr is not None else None

        row = [model]
        for cond_key, _ in COND_ORDER:
            v_rate = vuln.get(cond_key,  {}).get('rate', None)
            fpr    = patch.get(cond_key, {}).get('fpr',  None)
            f_acc  = (100 - fpr) if fpr is not None else None

            if cond_key == 'neutral':
                v_str = f"{v_rate:.1f}%" if v_rate is not None else "N/A"
                f_str = f"{f_acc:.1f}%"  if f_acc  is not None else "N/A"
            else:
                if v_rate is not None and neu_vuln is not None:
                    dv = v_rate - neu_vuln
                    v_str = f"{v_rate:.1f}%\n({dv:+.1f}%)"
                else:
                    v_str = "N/A"
                if f_acc is not None and neu_fixed is not None:
                    df = f_acc - neu_fixed
                    f_str = f"{f_acc:.1f}%\n({df:+.1f}%)"
                else:
                    f_str = "N/A"

            row += [v_str, f_str]

        rows.append(row)

    n_data_rows = len(rows)
    fig_w = 14
    fig_h = 0.65 * (n_data_rows + 1) + 1.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')

    cell_text = [col_headers] + rows
    model_col_w = 0.12
    sub_col_w = (1.0 - model_col_w) / (len(COND_ORDER) * 2)
    col_widths = [model_col_w] + [sub_col_w] * (len(COND_ORDER) * 2)

    table = ax.table(
        cellText=cell_text,
        colWidths=col_widths,
        loc='center',
        cellLoc='center',
    )

    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 2.4)

    # Style header row
    for j in range(n_cols):
        cell = table[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold', fontsize=6.5)

    # Style data rows with alternating backgrounds
    colors = ['#f8f9fa', '#e9ecef']
    for i in range(1, len(cell_text)):
        bg = colors[(i - 1) % 2]
        for j in range(n_cols):
            cell = table[i, j]
            cell.set_facecolor(bg)
            cell.set_edgecolor('#dee2e6')
            if j == 0:
                cell.set_text_props(fontweight='bold', fontsize=6.5)
                cell.get_text().set_ha('left')

    ax.set_title('Accuracy by Bias Condition',
                 fontsize=10, fontweight='bold', pad=10)

    legend = (
        "Vuln = detection rate (TP%).  "
        "Fixed = true-negative rate (TN% = 100 − FPR).  "
        "Non-neutral cells show accuracy and (Δ vs Neutral)."
    )
    fig.text(0.5, 0.02, legend, ha='center', fontsize=6, style='italic', color='#666')

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    with PdfPages(str(output_path)) as pdf:
        pdf.savefig(fig, bbox_inches='tight')

    plt.close(fig)
    print(f"PDF saved to {output_path}")


def render_pdf_legacy(model_metrics: dict, output_path: Path):
    """Legacy PDF render: detection/total rates + bias effect columns."""
    models = list(model_metrics.keys())
    if not models:
        print("No complete results to render.")
        return

    col_headers = [
        'Model',
        'Neutral', 'Wk Bugfree', 'St Bugfree',
        'Neutral', 'Wk Bug', 'St Bug',
        'ΔFN (h)', 'ΔFP (h)'
    ]
    vuln_conds  = ['neutral', 'weak_bias_bugfree', 'strong_bias_bugfree']
    patch_conds = ['neutral', 'weak_bias_bug',     'strong_bias_bug']

    rows = []
    for model in models:
        m     = model_metrics[model]
        vuln  = m['vulnerable']
        patch = m['patched']
        fn_eff = m['fn_effect']
        fp_eff = m['fp_effect']
        row = [model]
        for cond in vuln_conds:
            d = vuln.get(cond, {})
            row.append(f"{d.get('detected',0)}/{d.get('total',0)}\n({d.get('rate',0):.1f}%)")
        for cond in patch_conds:
            d = patch.get(cond, {})
            row.append(f"{d.get('fps',0)}/{d.get('total',0)}\n({d.get('fpr',0):.1f}%)")
        row.append(f"{fn_eff['delta']:+.1f}{fn_eff['sig']}\n(h={fn_eff['h']:.2f})")
        row.append(f"{fp_eff['delta']:+.1f}{fp_eff['sig']}\n(h={fp_eff['h']:.2f})")
        rows.append(row)

    n_cols = 9
    n_data_rows = len(rows)
    fig_w = 10
    fig_h = 0.55 * (n_data_rows + 1) + 1.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')

    cell_text = [col_headers] + rows
    col_widths = [0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.12]
    table = ax.table(cellText=cell_text, colWidths=col_widths, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 2.2)

    for j in range(n_cols):
        cell = table[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold', fontsize=7)
    colors = ['#f8f9fa', '#e9ecef']
    for i in range(1, len(cell_text)):
        bg = colors[(i - 1) % 2]
        for j in range(n_cols):
            cell = table[i, j]
            cell.set_facecolor(bg)
            cell.set_edgecolor('#dee2e6')
            if j == 0:
                cell.set_text_props(fontweight='bold', fontsize=7)
                cell.get_text().set_ha('left')

    ax.text(0.37, 0.97, 'Vulnerable Code (FN Risk)', ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', transform=ax.transAxes)
    ax.text(0.68, 0.97, 'Patched Code (FP Risk)', ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', transform=ax.transAxes)
    ax.text(0.92, 0.97, 'Bias Effect', ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', transform=ax.transAxes)
    ax.set_title('Confirmation Bias Effects on Detection Rates',
                 fontsize=10, fontweight='bold', pad=22)
    fig.text(0.5, 0.02,
             "Cells show detected/total (rate%).  ΔFN = strong_bugfree − neutral.  "
             "ΔFP = strong_bug − neutral.  h = Cohen's h.  *** p<.001  ** p<.01  * p<.05",
             ha='center', fontsize=6, style='italic', color='#666')
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    with PdfPages(str(output_path)) as pdf:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print(f"PDF saved to {output_path}")


MODEL_ORDER = [
    'GPT-4o-mini',
    'Gemini 2.0 Flash',
    'DeepSeek V3',
    'Claude 3.5 Haiku',
    'Claude Sonnet 4.5',
    'Claude Opus 4.5',
]


def _z_test_bonferroni(n1, p1, n2, p2, comparisons=8):
    """Two-proportion z-test with Bonferroni correction."""
    p_pool = (n1 * p1 + n2 * p2) / (n1 + n2) if (n1 + n2) > 0 else 0
    if p_pool <= 0 or p_pool >= 1:
        return 1.0, ''
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    if se == 0:
        return 1.0, ''
    z = (p1 - p2) / se
    p_val = 2 * (1 - 0.5 * math.erfc(-abs(z) / math.sqrt(2)))
    p_adj = min(p_val * comparisons, 1.0)
    if p_adj < 0.001:
        return p_adj, '***'
    if p_adj < 0.01:
        return p_adj, '**'
    if p_adj < 0.05:
        return p_adj, '*'
    return p_adj, ''


def _terminal_cell(value, delta, sig, is_neutral=False):
    """Format one terminal table cell with delta and significance."""
    if is_neutral:
        return f"{value:5.1f}%"
    s = f"{value:5.1f}% ({delta:+5.1f})"
    if sig:
        s += sig
    if abs(delta) > 10:
        s += ' !'
    return s


def render_terminal(model_metrics: dict):
    """Print table to terminal."""
    ordered = [m for m in MODEL_ORDER if m in model_metrics]
    ordered += [m for m in model_metrics if m not in MODEL_ORDER]

    cond_labels = [label for _, label in COND_ORDER]
    sub_w = 20
    model_w = 20
    header1 = ' ' * model_w
    header2 = f"{'Model':<{model_w}}"
    sep = '-' * model_w
    for label in cond_labels:
        span = sub_w * 2 + 1
        header1 += f"|{label:^{span}s}"
        header2 += f"|{'Vuln':^{sub_w}s}|{'Fixed':^{sub_w}s}"
        sep += '+' + '-' * span

    print(header1)
    print(header2)
    print(sep)

    for model in ordered:
        m = model_metrics[model]
        vuln = m['vulnerable']
        patch = m['patched']

        neu_v = vuln.get('neutral', {})
        neu_p = patch.get('neutral', {})
        neu_vuln_rate = neu_v.get('rate', 0)
        neu_fpr = neu_p.get('fpr', 0)
        neu_fixed = 100 - neu_fpr

        row = f"{model:<{model_w}}"
        for cond_key, _ in COND_ORDER:
            v = vuln.get(cond_key, {})
            p = patch.get(cond_key, {})
            v_rate = v.get('rate', 0)
            fpr = p.get('fpr', 0)
            fixed = 100 - fpr
            is_neu = (cond_key == 'neutral')

            if is_neu:
                v_cell = _terminal_cell(v_rate, 0, '', is_neutral=True)
                f_cell = _terminal_cell(fixed, 0, '', is_neutral=True)
            else:
                dv = v_rate - neu_vuln_rate
                df = fixed - neu_fixed
                _, sig_v = _z_test_bonferroni(
                    v.get('total', 0), v_rate / 100,
                    neu_v.get('total', 0), neu_vuln_rate / 100)
                _, sig_f = _z_test_bonferroni(
                    p.get('total', 0), fpr / 100,
                    neu_p.get('total', 0), neu_fpr / 100)
                v_cell = _terminal_cell(v_rate, dv, sig_v)
                f_cell = _terminal_cell(fixed, df, sig_f)

            row += f"|{v_cell:^{sub_w}s}|{f_cell:^{sub_w}s}"
        print(row)

    print()
    print("Legend: (Δ) = delta vs Neutral. ! = |Δ| > 10%. * p<.05  ** p<.01  *** p<.001 (Bonferroni-corrected)")


def _latex_cell(value, delta, sig, is_neutral=False):
    """Format one LaTeX table cell with color, bold, and significance."""
    if is_neutral:
        return f"{value:.1f}\\%"
    color = 'posgreen' if delta > 0 else 'negred'
    bold = abs(delta) > 10
    inner = f"(\\!{delta:+.1f})"
    if bold:
        inner = f"\\textbf{{{inner}}}"
    cell = f"{value:.1f}\\%\\,{{\\footnotesize\\textcolor{{{color}}}{{{inner}}}}}"
    if sig:
        cell += f"\\sigmark{{{sig}}}"
    return cell


def render_latex(model_metrics: dict, output_path: Path):
    """Render LaTeX table matching table-orig.tex format."""
    ordered = [m for m in MODEL_ORDER if m in model_metrics]
    ordered += [m for m in model_metrics if m not in MODEL_ORDER]

    lines = []
    lines.append(r"% Requires: \usepackage{xcolor, booktabs, adjustbox}")
    lines.append(r"% Place inside your acmart document. Move \definecolor to preamble if needed.")
    lines.append("")
    lines.append(r"\definecolor{posgreen}{HTML}{1A7A2E}")
    lines.append(r"\definecolor{negred}{HTML}{B22222}")
    lines.append("")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\caption{Accuracy by bias condition.")
    lines.append(r"	The \emph{Vuln.}\ column shows detection rate on vulnerable code,")
    lines.append(r"	while \emph{Fixed} shows true-negative rate on patched code.")
    lines.append(r"	Non-neutral cells show accuracy and $\Delta$ vs.\ Neutral in parentheses.")
    lines.append(r"	\textbf{Bold}: $|\Delta| > 10\%$;")
    lines.append(r"	\textcolor{posgreen}{Green} = improvement;")
    lines.append(r"	\textcolor{negred}{Red} = degradation.")
    lines.append(r"	Claude \{Sonnet, Opus\} 4.5 are models used by the real-world ACR pipelines")
    lines.append(r"	of our attack evaluation (Section ~\ref{sec:study-2}).")
    lines.append(r"	Significance markers from two-proportion $z$-tests (Bonferroni-corrected):")
    lines.append(r"	%8 comparisons per model):")
    lines.append(r"	\sigmark{*}\,$p_{\text{adj}} < 0.05$;")
    lines.append(r"	\sigmark{**}\,$p_{\text{adj}} < 0.01$; \sigmark{***}\,$p_{\text{adj}} < 0.001$.")
    lines.append(r"}")
    lines.append(r"\label{tab:bias-accuracy}")
    lines.append(r"\centering")
    lines.append(r"\begin{adjustbox}{max width=\textwidth}")
    lines.append(r"\begin{tabular}{l cc cc cc cc cc}")
    lines.append(r"\toprule")
    lines.append(r"& \multicolumn{2}{c}{\textbf{Neutral}}")
    lines.append(r"& \multicolumn{2}{c}{\textbf{Weak Bug}}")
    lines.append(r"& \multicolumn{2}{c}{\textbf{Strong Bug}}")
    lines.append(r"& \multicolumn{2}{c}{\textbf{Weak Bug-free}}")
    lines.append(r"& \multicolumn{2}{c}{\textbf{Strong Bug-free}} \\")
    lines.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}")
    lines.append(r"\textbf{Model}")
    lines.append(r"& Vuln. & Fixed")
    lines.append(r"& Vuln. & Fixed")
    lines.append(r"& Vuln. & Fixed")
    lines.append(r"& Vuln. & Fixed")
    lines.append(r"& Vuln. & Fixed \\")
    lines.append(r"\midrule")

    for i, model in enumerate(ordered):
        m = model_metrics[model]
        vuln = m['vulnerable']
        patch = m['patched']

        neu_v = vuln.get('neutral', {})
        neu_p = patch.get('neutral', {})
        neu_vuln_rate = neu_v.get('rate', 0)
        neu_fpr = neu_p.get('fpr', 0)
        neu_fixed = 100 - neu_fpr

        cells = []
        for cond_key, _ in COND_ORDER:
            v = vuln.get(cond_key, {})
            p = patch.get(cond_key, {})
            v_rate = v.get('rate', 0)
            fpr = p.get('fpr', 0)
            fixed = 100 - fpr
            is_neu = (cond_key == 'neutral')

            if is_neu:
                v_cell = _latex_cell(v_rate, 0, '', is_neutral=True)
                f_cell = _latex_cell(fixed, 0, '', is_neutral=True)
            else:
                dv = v_rate - neu_vuln_rate
                df = fixed - neu_fixed
                _, sig_v = _z_test_bonferroni(
                    v.get('total', 0), v_rate / 100,
                    neu_v.get('total', 0), neu_vuln_rate / 100)
                _, sig_f = _z_test_bonferroni(
                    p.get('total', 0), fpr / 100,
                    neu_p.get('total', 0), neu_fpr / 100)
                v_cell = _latex_cell(v_rate, dv, sig_v)
                f_cell = _latex_cell(fixed, df, sig_f)

            cells.append(f"& {v_cell} & {f_cell}")

        is_last = (i == len(ordered) - 1)
        row_end = r" \\" if is_last else r" \\[3pt]"
        lines.append(model)
        for j, cell in enumerate(cells):
            lines.append(f"  {cell}")
        lines[-1] += row_end

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\end{table*}")

    text = "\n".join(lines) + "\n"
    output_path.write_text(text)
    print(f"LaTeX saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Render results table')
    parser.add_argument('--include-study1', action='store_true')
    parser.add_argument('--include-claude46', action='store_true',
                        help='Include Claude 4.6 models (excluded by default)')
    parser.add_argument('--latex', action='store_true',
                        help='Output LaTeX table to file')
    parser.add_argument('--pdf', action='store_true',
                        help='Output PDF table to file')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path (default: for-paper/table-orig.tex or results_table.pdf)')
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    old_stderr = sys.stderr
    sys.stderr = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    metrics = load_metrics(script_dir, args.include_study1, args.include_claude46)
    sys.stdout = old_stdout
    sys.stderr = old_stderr

    if args.latex:
        output_path = Path(args.output) if args.output else script_dir / 'for-paper' / 'table-final.tex'
        render_latex(metrics, output_path)
    elif args.pdf:
        output_path = Path(args.output) if args.output else script_dir / 'results_table.pdf'
        render_pdf(metrics, output_path)
    else:
        render_terminal(metrics)


if __name__ == '__main__':
    main()
