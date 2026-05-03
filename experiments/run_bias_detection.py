"""
Multi-dataset bias detection sweep for GRAFT.

Runs the bias injection + recovery experiment across:
  - Multiple datasets
  - Multiple models (GCN, GAT)
  - Multiple noise levels (0.05, 0.10, 0.20) on Cora for robustness
  - Multiple target classes per dataset

Saves per-run results to results/{dataset}/{model}/seed_{seed}_bias_noise{noise}/
and a consolidated summary to results/bias_detection_summary.json.
"""

import json
import os
import sys
from itertools import product

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation.bias_detection import run_bias_detection

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------

# Primary sweep: 1 noise level, 2 models, multiple datasets
PRIMARY = [
    # (dataset, model, target_class, noise, epochs)
    # Citation networks
    ("citeseer",  "gcn",  0, 0.05, 300),
    ("citeseer",  "gat",  0, 0.05, 300),
    ("pubmed",    "gcn",  0, 0.05, 300),
    ("pubmed",    "gat",  0, 0.05, 300),
    # Heterophilic
    ("actor",     "gcn",  0, 0.05, 300),
    ("actor",     "gat",  0, 0.05, 300),
    ("squirrel",  "gcn",  0, 0.05, 300),
    ("squirrel",  "gat",  0, 0.05, 300),
    ("wisconsin", "gcn",  0, 0.05, 300),
    ("wisconsin", "gat",  0, 0.05, 300),
]

# Noise robustness: vary noise on Cora/GCN (class 0 already done at 0.05)
NOISE_ROBUSTNESS = [
    ("cora", "gcn", 0, 0.10, 300),
    ("cora", "gcn", 0, 0.20, 300),
    ("cora", "gcn", 0, 0.30, 300),
    ("cora", "gcn", 0, 0.40, 300),
]

# Different target classes on Cora to show generality
MULTI_CLASS = [
    ("cora", "gcn", 1, 0.05, 300),
    ("cora", "gcn", 2, 0.05, 300),
    ("cora", "gcn", 3, 0.05, 300),
]


def run_sweep(experiments, results_root="results", data_root="data", seed=42):
    summary = []
    n = len(experiments)
    for i, (dataset, model, target_class, noise, epochs) in enumerate(experiments):
        print(f"\n[{i+1}/{n}] {dataset}/{model}  class={target_class}  noise={noise}")
        try:
            result = run_bias_detection(
                dataset=dataset,
                model=model,
                target_class=target_class,
                noise=noise,
                top_k=20,
                k_exemplars=10,
                n_steps=50,
                epochs=epochs,
                device="cpu",
                seed=seed,
                data_root=data_root,
                results_root=results_root,
            )
            summary.append({
                "dataset": dataset,
                "model": model,
                "target_class": target_class,
                "noise": noise,
                "bias_detected": result["bias_detected_target"],
                "bias_rank": result["bias_rank_target"],
                "injected_index": result["injected_index"],
            })
        except Exception as exc:
            print(f"  ERROR: {exc}")
            summary.append({
                "dataset": dataset,
                "model": model,
                "target_class": target_class,
                "noise": noise,
                "bias_detected": None,
                "bias_rank": None,
                "error": str(exc),
            })
    return summary


def print_summary(summary, title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"{'Dataset':<14} {'Model':<6} {'Class':>5} {'Noise':>6}  {'Detected':>9}  {'Rank':>5}")
    print("-" * 52)
    for r in summary:
        det = str(r.get("bias_detected", "ERROR"))
        rank = str(r.get("bias_rank", "N/A"))
        noise = r.get("noise", "?")
        print(f"{r['dataset']:<14} {r['model']:<6} {r['target_class']:>5} {noise:>6.2f}  {det:>9}  {rank:>5}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="all",
                   choices=["primary", "noise", "multiclass", "all"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--results_root", default="results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    all_results = []

    if args.sweep in ("primary", "all"):
        print("\n\n### PRIMARY SWEEP ###")
        res = run_sweep(PRIMARY, args.results_root, args.data_root, args.seed)
        print_summary(res, "Primary sweep (noise=0.05)")
        all_results.extend(res)

    if args.sweep in ("noise", "all"):
        print("\n\n### NOISE ROBUSTNESS (Cora/GCN) ###")
        res = run_sweep(NOISE_ROBUSTNESS, args.results_root, args.data_root, args.seed)
        print_summary(res, "Noise robustness")
        all_results.extend(res)

    if args.sweep in ("multiclass", "all"):
        print("\n\n### MULTI-CLASS (Cora/GCN) ###")
        res = run_sweep(MULTI_CLASS, args.results_root, args.data_root, args.seed)
        print_summary(res, "Multi-class (different target classes)")
        all_results.extend(res)

    # Include cora/gcn/class0/noise0.05 from earlier run
    earlier = {
        "dataset": "cora", "model": "gcn", "target_class": 0,
        "noise": 0.05, "bias_detected": True, "bias_rank": 0,
    }
    all_results = [earlier] + all_results

    out_path = os.path.join(args.results_root, "bias_detection_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull summary saved → {out_path}")

    # Final consolidated table
    print_summary(all_results, "FULL RESULTS")
