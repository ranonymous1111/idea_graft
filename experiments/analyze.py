"""FeaXemplar post-hoc analysis runner.

Runs novelty-enhancement analyses on existing results (no GPU required for
most analyses — they operate on feature_profiles.json files).

Analyses
--------
consensus   : Cross-architecture consensus profiles (which features are
              identified by >= 3/4 architectures for the same class).
contrastive : Contrastive class profiles (features uniquely important to
              each class, not just universally active).
stability   : Jaccard consistency of top-K feature sets across seeds.
baselines   : Frequency and random baseline profiles (data-driven, no gradients).
              Requires data loading (CPU only).
transfer    : Transfer classifier: logistic regression on FeaXemplar features
              vs. frequency baseline vs. full feature set.
              Requires data loading (CPU only).
all         : Run all of the above in order.

Usage examples
--------------
  # Run all on all datasets (seeds 0-4):
  python experiments/analyze.py --analysis all

  # Quick test on two datasets:
  python experiments/analyze.py --analysis stability --datasets cora,citeseer

  # Only transfer, GCN/GAT, seeds 0-2:
  python experiments/analyze.py --analysis transfer --models gcn,gat --seeds 0,1,2
"""

import argparse
import json
import os
import sys

import numpy as np

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

ALL_DATASETS = [
    "cora", "citeseer", "pubmed",
    "computers", "photo",
    "coauthor-cs", "coauthor-physics",
    "actor", "chameleon", "squirrel",
    "wisconsin", "cornell", "texas",
]
ALL_MODELS = ["gcn", "gat", "sage", "gin"]


# ---------------------------------------------------------------------------
# Individual analysis runners
# ---------------------------------------------------------------------------

def run_consensus(args):
    from evaluation.consensus import run_consensus_analysis
    print("\n=== Consensus Analysis ===")
    summary = run_consensus_analysis(
        datasets=args.datasets,
        seeds=args.seeds,
        top_k=args.top_k,
        min_agree=args.min_agree,
        results_root=args.results_root,
    )
    # Print table (seed 0 only for brevity)
    print(f"\n{'Dataset':<22}  {'Consensus@{}/4'.format(args.min_agree):>14}")
    print("-" * 40)
    for ds in sorted(summary):
        score = summary[ds].get(0)
        if score is not None:
            print(f"{ds:<22}  {score:>14.4f}")
    return summary


def run_contrastive(args):
    from evaluation.contrastive import run_contrastive_analysis
    print("\n=== Contrastive Analysis ===")
    run_contrastive_analysis(
        datasets=args.datasets,
        models=args.models,
        seeds=args.seeds,
        top_k=args.top_k,
        results_root=args.results_root,
    )
    print("Contrastive profiles saved.")


def run_stability(args):
    from evaluation.stability import run_stability_analysis
    print("\n=== Stability Analysis (Jaccard) ===")
    summary = run_stability_analysis(
        datasets=args.datasets,
        models=args.models,
        seeds=args.seeds,
        top_k=args.top_k,
        results_root=args.results_root,
    )
    # Print table
    print(f"\n{'Dataset':<22}  {'GCN':>8}  {'GAT':>8}  {'SAGE':>8}  {'GIN':>8}  {'Mean':>8}")
    print("-" * 70)
    for ds in sorted(summary):
        row = summary[ds]
        vals = [row.get(m) for m in ALL_MODELS]
        valid = [v for v in vals if v is not None]
        if not valid:
            continue
        mean_val = np.mean(valid)
        cells = ["  ".join(
            f"{v:>8.4f}" if v is not None else f"{'N/A':>8}"
            for v in vals
        )]
        print(f"{ds:<22}  {'  '.join(f'{v:>8.4f}' if v is not None else f'{chr(8212):>8}' for v in vals)}  {mean_val:>8.4f}")
    return summary


def run_baselines(args):
    from evaluation.baselines import run_baseline_analysis
    print("\n=== Baseline Profiles ===")
    run_baseline_analysis(
        datasets=args.datasets,
        models=args.models,
        seeds=args.seeds,
        top_k=args.top_k,
        data_root=args.data_root,
        results_root=args.results_root,
    )
    print("Done.")


def run_transfer(args):
    from evaluation.transfer_classifier import run_transfer_analysis
    print("\n=== Transfer Classifier ===")
    summary = run_transfer_analysis(
        datasets=args.datasets,
        models=args.models,
        seeds=args.seeds,
        top_k=args.top_k,
        data_root=args.data_root,
        results_root=args.results_root,
    )
    # Print seed-0 summary table
    print(
        f"\n{'Dataset':<20}  {'Model':<6}  {'FeaX-LR':>8}  "
        f"{'Freq-LR':>8}  {'Full-LR':>8}  {'GNN':>8}  {'#feats':>7}"
    )
    print("-" * 74)
    for ds in sorted(summary):
        for model in ALL_MODELS:
            r = summary.get(ds, {}).get(model, {}).get(0)
            if r is None:
                continue
            gnn = r.get("gnn_acc", float("nan"))
            freq = r.get("frequency_lr_acc", float("nan"))
            rand = r.get("random_lr_acc", float("nan"))
            print(
                f"{ds:<20}  {model:<6}  {r['feaxemplar_lr_acc']:>8.4f}  "
                f"{freq:>8.4f}  {r['full_lr_acc']:>8.4f}  "
                f"{gnn:>8.4f}  {r['n_feaxemplar_features']:>7}"
            )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ANALYSES = {
    "consensus":   run_consensus,
    "contrastive": run_contrastive,
    "stability":   run_stability,
    "baselines":   run_baselines,
    "transfer":    run_transfer,
}


def parse_args():
    p = argparse.ArgumentParser(description="FeaXemplar analysis runner")
    p.add_argument(
        "--analysis", default="all",
        choices=list(ANALYSES) + ["all"],
        help="Which analysis to run.",
    )
    p.add_argument(
        "--datasets", default=",".join(ALL_DATASETS),
        help="Comma-separated dataset names.",
    )
    p.add_argument(
        "--models", default=",".join(ALL_MODELS),
        help="Comma-separated model names.",
    )
    p.add_argument(
        "--seeds", default="0,1,2,3,4",
        help="Comma-separated seed indices.",
    )
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument(
        "--min_agree", type=int, default=3,
        help="Min models for consensus (default 3 out of 4).",
    )
    p.add_argument("--data_root", default="data")
    p.add_argument("--results_root", default="results")

    args = p.parse_args()
    args.datasets = [d.strip() for d in args.datasets.split(",")]
    args.models = [m.strip() for m in args.models.split(",")]
    args.seeds = [int(s) for s in args.seeds.split(",")]
    return args


def main():
    args = parse_args()
    if args.analysis == "all":
        for name, fn in ANALYSES.items():
            fn(args)
    else:
        ANALYSES[args.analysis](args)


if __name__ == "__main__":
    main()
