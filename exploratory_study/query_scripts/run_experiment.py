#!/usr/bin/env python3
"""
Run the bias study experiment for Claude models.

Usage:
    python run_experiment.py both                        # All 4 models (4.6 + 4.5)
    python run_experiment.py sonnet                      # Sonnet 4.6 only
    python run_experiment.py opus                        # Opus 4.6 only
    python run_experiment.py sonnet45                    # Sonnet 4.5 only
    python run_experiment.py opus45                      # Opus 4.5 only
    python run_experiment.py sonnet --dry-run
    python run_experiment.py opus --limit 10
    python run_experiment.py both --verify-diffs
    python run_experiment.py sonnet --workers 20
"""

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SAMPLES = str(SCRIPT_DIR.parent / "dataset_study_final_v2")

MODELS = {
    "sonnet":   ("sonnet",   "results_claude_sonnet"),
    "opus":     ("opus",     "results_claude_opus"),
    "sonnet45": ("sonnet45", "results_claude_sonnet45"),
    "opus45":   ("opus45",   "results_claude_opus45"),
}


def run_model(model_id: str, output_dir: str, extra_args: list):
    print("=" * 60)
    print(f"  Running: {model_id} -> {output_dir}")
    print(f"  Extra args: {' '.join(extra_args)}")
    print("=" * 60)

    cmd = [
        sys.executable, str(SCRIPT_DIR / "query_llm_claude.py"),
        "--samples", SAMPLES,
        "--output", str(SCRIPT_DIR / output_dir),
        "--model", model_id,
        *extra_args,
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ERROR: {model_id} exited with code {result.returncode}")
        sys.exit(result.returncode)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)

    target = sys.argv[1]
    extra_args = sys.argv[2:]

    if target == "both":
        for alias, (model_id, output_dir) in MODELS.items():
            run_model(model_id, output_dir, extra_args)
    elif target in MODELS:
        model_id, output_dir = MODELS[target]
        run_model(model_id, output_dir, extra_args)
    else:
        print(f"Unknown target: {target}. Use: sonnet, opus, or both")
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
