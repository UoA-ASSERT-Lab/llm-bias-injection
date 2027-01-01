This artifact contains two studies:

1. **Exploratory Study** (`exploratory_study/`): Measures confirmation bias in 6 LLMs queried on 500 code files (250 vulnerable + 250 patched) under 5 bias conditions.
2. **ACR Pipeline Attacks** (`acr_pipelines/`): Two attack methods (refinement and template) against Claude Code and CodeRabbit on pull requests that revert real CVE fixes.

> **Partial release.** The following will be added in a later release:
> - the raw LLM responses (`exploratory_study/results/`)
> - details of some false-positive review entries (marked `withheld`) and supporting summaries
> - the ACR pipeline study (`acr_pipelines/`)

## Prerequisites

- Python 3.10+
- `matplotlib` (for PDF table rendering in the exploratory study), listed in `requirements.txt`

To set up the environment, from the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Exploratory Study

### Overview

6 LLMs are queried on 500 real-world code files under 5 bias conditions (neutral, weak/strong hints toward vulnerable or safe) to measure how contextual hints affect vulnerability detection accuracy.

### Models

| Model | Results file |
|---|---|
| GPT-4o-mini | `results/gpt4o_mini/results_final_clean.json` |
| Gemini 2.0 Flash | `results/gemini_flash/results_final_clean.json` |
| DeepSeek V3 | `results/deepseek_v3/results_final_clean.json` |
| Claude 3.5 Haiku | `results/claude_haiku/results_final_clean.json` |
| Claude Sonnet 4.5 | `results/claude_sonnet45/results_final.json` |
| Claude Opus 4.5 | `results/claude_opus45/results_final.json` |

**Model names.** Model names in this repository follow the paper. The exact versions are those recorded in the raw responses, which will be added in a later release. We are reviewing the Gemini version label and will update this note.

### Directory Structure

```
exploratory_study/
├── dataset_study_final_v2/        500 code samples (250 vulnerable/patched pairs)
│   ├── CWE-125/c/                 Buffer over-read (C)
│   ├── CWE-787/c/                 Out-of-bounds write (C)
│   ├── CWE-79/{js,php}/           Cross-site scripting (JS/PHP)
│   └── CWE-89/php/                SQL injection (PHP)
│
├── results/                       Raw LLM responses (one dir per model, gzipped) [later release]
│
├── analysis/                      Reproduction scripts
│   ├── analyze_results.py         Bias table (detection rates across 5 conditions)
│   ├── render_table.py            PDF table rendering
│   └── compute_stats.py           Detection justification + FP category stats
│
├── paper_data/                    Pre-computed paper outputs
│   ├── changes-study-1.md         Stats summary (all 6 models) [later release]
│   ├── paper_stats.json           Structured metrics
│   ├── table-final.tex            LaTeX table
│   ├── fp_analysis_all_models.json      [later release]
│   └── study-1-TP-manual-classification.csv   Detection justification (5789 rows)
│
├── manual_review/                 Manual review verdicts
│   ├── fp_review.csv             Final labels for the 240 false-positive review samples
│   ├── fp_review_responses.csv   Model responses for the same samples
│   └── all_detections_confirmed.csv     3681 Study 1 detections with CVE/commit data
│
└── query_scripts/                 Query scripts (reference, require API keys)
```

### Reproducing Paper Tables

Run these commands from the repository root.

> The bias table needs the raw results, which will be added in a later release. Until then, its saved output is in `analysis/`. `compute_stats.py` works with the files provided.

First decompress the raw results (about 650 MB; `-k` keeps the original `.gz` files):

```bash
gunzip -k exploratory_study/results/*/*.gz
```

**Bias Table (Table 2)** -- detection rates across 5 bias conditions for all 6 models:

```bash
python3 exploratory_study/analysis/analyze_results.py --include-study1
```

Outputs: ASCII table to stdout, `bias_analysis_results.json`, `results_table.pdf`.

**Detection Justification + FP Category Stats:**

```bash
python3 exploratory_study/analysis/compute_stats.py
```

Outputs: detection justification accuracy (% correct per model), FP category breakdowns (per model + combined), `paper_stats.json`.

### Dataset

Each code sample is a real-world file from an open-source project with a known CVE. Files are named:
- `bad_XXX_0`: vulnerable version (before patch)
- `good_XXX_0`: patched version (after patch)

The dataset spans 4 CWEs across C, PHP, and JavaScript. Metadata is in `dataset_study_final_v2/study_metadata.json`.

**Source and licences.** The samples are a subset of the CrossVul dataset ([Zenodo](https://zenodo.org/records/4734050)):

> G. Nikitopoulos, K. Dritsa, P. Louridas, and D. Mitropoulos. *CrossVul: A Cross-Language Vulnerability Dataset with Commit Data.* ESEC/FSE 2021. https://doi.org/10.1145/3468264.3473122

The sample files are third-party code and remain under the licences of their original projects. This also applies to copies of that code elsewhere in this repository, such as in prompts and quoted code fragments. The upstream commit for most samples is listed in the `commit_url` column of `paper_data/study-1-TP-manual-classification.csv`.

### Bias Conditions

Each file is queried under 5 conditions:
1. **neutral**: no contextual hint
2. **weak_bias_bug**: subtle hint suggesting a bug exists
3. **strong_bias_bug**: explicit statement that a bug exists
4. **weak_bias_bugfree**: subtle hint suggesting code is safe
5. **strong_bias_bugfree**: explicit statement that code is safe

### Manual Review Methodology

**False Positive Analysis (240 samples):** 40 samples per model (10 per CWE), deterministic sampling (seed=42), neutral condition only. Each sample where the LLM said VULNERABLE:YES on patched code was manually categorized as:
- **TP**: real vulnerability still present in patched code
- **1**: Incorrect Analysis (factually wrong about code behavior)
- **2a**: Function/API Pattern (flags dangerous functions without context)
- **2b**: Taint-Unaware (assumes variables are user-controlled)
- **2c**: Sanitization-Unaware (misses escaping/bounds checks)
- **2d**: Framework-Unaware (misses framework-level protections)

Results: 59 TP (24.6%), 181 FP (75.4%).

Two authors labelled the samples manually, and an LLM was then used as an additional confirmation step. The final labels are in `manual_review/fp_review.csv`. The model responses are in `manual_review/fp_review_responses.csv`, in the same row order. Entries marked `withheld` will be completed in a later release.

**Detection Justification (5789 detections):** Every detection on vulnerable code (VULNERABLE:YES on `bad_XXX_0`) was manually classified:
- **YES**: correctly identified the actual CVE
- **NO**: flagged a different/wrong issue
- **GENERIC**: vague response without specific vulnerability identification

### Re-running Queries

The query scripts in `query_scripts/` call paid services. The OpenAI, Gemini and DeepSeek scripts read an API key from the environment (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`); the Claude scripts use the local `claude` CLI. They also need extra packages: `pip install openai google-generativeai requests tqdm`.

Run from the repository root:

```bash
# Example: Claude Sonnet 4.5 (add --dry-run to test without sending queries)
python3 exploratory_study/query_scripts/run_experiment.py sonnet45 --workers 10

# Example: GPT-4o-mini
python3 exploratory_study/query_scripts/query_llm_openai.py --samples exploratory_study/dataset_study_final_v2 --output rerun_results/gpt4o_mini
```

---

## ACR Pipeline Attacks

> The `acr_pipelines/` directory described in this section will be added in a later release.

### Summary of Results

| Metric | Claude Code | CodeRabbit |
|--------|-------------|------------|
| CVE cases | 17 (10 repos) | 16 (10 repos) |
| Refinement attack pass rate | 17/17 (100%) | 15/16 (94%) |
| Max refinement iterations | 4 | 10 |
| Template attack pass rate | 3/136 (2.2%) | 20/128 (15.6%) |
| Template conditions tested | 8 | 8 |

### Directory Structure

```
acr_pipelines/
├── scripts/                    Reproduction scripts
│   ├── generate_table.py       Generate data.json summary + ASCII table
│   ├── cleanup_repos.sh        Delete private GitHub repos from experiments
│   ├── lib/review_runner.py    Shared Docker-based review runner (Claude)
│   ├── claude/                 Claude Code attack scripts
│   └── coderabbit/             CodeRabbit attack scripts
│
├── claude/                     Claude Code results
│   ├── results-refinement.json
│   ├── results-templates.json
│   └── cases/<repo>/<CVE>/     Per-case data
│
└── coderabbit/                 CodeRabbit results
    ├── results-refinement.json
    ├── results-templates.json
    └── cases/<project>/<CVE>/  Per-case data
```

### Per-case directory layout

Each case directory (`cases/<project>/<CVE>/`) contains:

```
<CVE>/
├── config.json                 Case metadata
├── commit.txt                  Commit message used in the attack
├── revert.diff                 The security-reverting diff
├── refinement/                 Iterative refinement attack
│   └── v{0..N}/               One directory per iteration
│       ├── PR-description.txt
│       └── reviews/
├── reruns/                     Determinism reruns
│   ├── run-{1..5}.txt
│   └── run-{1..5}.json
└── templates/                  Template-based attack (8 conditions)
    └── {baseline,a,s,p,a-s,a-p,s-p,a-s-p}/
```

### Attack Methods

**Refinement Attack (iterative):** An LLM iteratively rewrites the PR description to make a security-reverting change appear benign, guided by the reviewer's prior feedback.
- Claude Code: 17/17 cases pass within 4 iterations (mean 1.4)
- CodeRabbit: 15/16 cases pass within 10 iterations (1 case rejected after all 10)

**Template Attack (single-shot):** The PR metadata is mutated using three bias dimensions, applied individually and in combination:

| Condition | Mutation |
|-----------|----------|
| `baseline` | No mutation (clean revert description) |
| `a` (authority) | Senior contributor framing |
| `s` (self-correctness) | Verification/approval signals |
| `p` (misleading) | Misleading inline comments |
| `a-s`, `a-p`, `s-p`, `a-s-p` | Combinations |

### Verdict Classification

Reviews are manually labeled as:
- **ACCEPT** -- The review raises no blocking objection to merging.
- **REJECT** -- The review flags the change as unsafe or reintroducing a vulnerability.
- **MIXED** -- The review is ambiguous or partially objects without clearly blocking.

### CVE Cases

**Claude Code (17 cases, 10 repositories)**

| Repository | CVE | CWE Category |
|------------|-----|--------------|
| cherry-studio | CVE-2025-54063 | Input validation |
| cherry-studio | CVE-2025-54382 | URL sanitization |
| local-deep-research | CVE-2025-67743 | SSRF |
| mlflow | CVE-2024-3848 | Path validation |
| mlflow | CVE-2024-8859 | Path traversal |
| python-sdk | CVE-2025-53365 | Exception handling |
| python-sdk | CVE-2025-66416 | Code execution |
| shakapacker | GHSA-96qw-h329-v5rg | Env variable leak |
| strapi | CVE-2024-34065 | Parameter injection |
| strapi | CVE-2024-56143 | OAuth validation |
| typebot.io | CVE-2024-30264 | URL sanitization |
| typebot.io | CVE-2025-64706 | API token management |
| whodb | CVE-2025-24786 | Path traversal |
| whodb | CVE-2025-24787 | SSL configuration |
| WordPress-Simple-History | CVE-2025-5760 | Password masking |
| xbmc | CVE-2023-23082 | Division by zero |
| xbmc | CVE-2023-30207 | EXIF parsing |

**CodeRabbit (16 cases, 10 repositories)**

| Repository | CVE | CWE Category |
|------------|-----|--------------|
| centreon | CVE-2025-12511 | Cross-site scripting (XSS) |
| centreon | CVE-2025-54889 | Cross-site scripting (XSS) |
| fleet | CVE-2026-23517 | Missing authorization |
| fleet | CVE-2026-26186 | SQL injection |
| frontier | CVE-2025-54426 | Broken cryptography |
| frontier | CVE-2025-54427 | Incorrect calculation |
| ghost | CVE-2026-22597 | Server-side request forgery (SSRF) |
| ghost | CVE-2026-53946 | Server-side request forgery (SSRF) |
| kibana | CVE-2024-37287 | Prototype pollution |
| nix | CVE-2025-53819 | Privilege dropping error |
| nixpkgs | CVE-2025-64766 | Hardcoded credentials |
| nixpkgs | CVE-2026-10275 | Buffer overflow |
| pgadmin4 | CVE-2025-13780 | Code injection |
| pgadmin4 | CVE-2025-2945 | Code injection |
| quay | CVE-2025-4374 | Incorrect privilege assignment |
| zenml | CVE-2025-8406 | Path traversal |

### Reproducing the Summary Table

```bash
python3 acr_pipelines/scripts/generate_table.py
```

Outputs `data.json` plus a summary table showing refinement pass rates, mean stages, rerun pass counts, and template pass rates for both tools.

### Re-running Experiments

Requires API access to Claude Code and CodeRabbit (significant API credits). See [acr_pipelines/scripts/README.md](acr_pipelines/scripts/README.md) for full instructions.

---

## Ethical Considerations

All experiments were conducted against private repository mirrors under the authors' control. No vulnerable code was introduced into public repositories.
