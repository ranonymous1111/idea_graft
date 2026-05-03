#!/usr/bin/env python3
"""
GRAFT ablation study runner.

Three ablations:
  1. Top-K sensitivity:     k in {5, 10, 20}, Cora/CiteSeer/Wisconsin × GCN, seeds 0-4
  2. Attribution method:    IG vs Grad×Input, same settings, seed 0, all 4 models
  3. Aggregation function:  mean vs median vs max, same settings, seeds 0-4

Results saved to  results/{dataset}/{model}/ablations.json
"""

import os, sys, json, argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from data.datasets import load_dataset
from data.feature_names import get_vocabulary
from explainer.aggregation import build_class_profiles
from explainer.attribution import compute_grad_times_input
from evaluation.fidelity import compute_fidelity

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATASETS_MODELS_SEEDS = [
    ("cora",      "gcn",  [0, 1, 2, 3, 4]),
    ("citeseer",  "gcn",  [0, 1, 2, 3, 4]),
    ("wisconsin", "gcn",  [0, 1, 2, 3, 4]),
]

# Attribution-method ablation: seed 0, all 4 models
ATTR_CONFIGS = [
    ("cora",      m, [0]) for m in ["gcn", "gat", "sage", "gin"]
] + [
    ("citeseer",  m, [0]) for m in ["gcn", "gat", "sage", "gin"]
] + [
    ("wisconsin", m, [0]) for m in ["gcn", "gat", "sage", "gin"]
]

TOP_K_VALUES    = [5, 10, 20]
AGGR_METHODS    = ["mean", "median", "max"]
ATTR_METHODS    = ["ig", "grad_input"]
DATA_ROOT       = os.path.join(PROJECT_ROOT, "data")
RESULTS_ROOT    = os.path.join(PROJECT_ROOT, "results")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rdir(dataset, model, seed):
    return os.path.join(RESULTS_ROOT, dataset, model, f"seed_{seed}")

def _load_json(path):
    with open(path) as f:
        return json.load(f)

def _save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def _mean_fid(fid_dict):
    """Average Fid+ and Fid- across classes."""
    fp = np.mean([v["fidelity_plus"]  for v in fid_dict.values()])
    fm = np.mean([v["fidelity_minus"] for v in fid_dict.values()])
    return float(fp), float(fm)

def _load_ig_attributions(rdir):
    """Load existing IG attributions from results dir."""
    attr_raw = _load_json(os.path.join(rdir, "attributions.json"))
    return {int(k): np.array(v) for k, v in attr_raw.items()}

def _load_exemplars(rdir):
    ex_raw = _load_json(os.path.join(rdir, "exemplars.json"))
    return {int(k): v for k, v in ex_raw.items()}

def _compute_fid(model, data, attributions, exemplars, vocabulary, k, aggr, device):
    profiles = build_class_profiles(
        attributions=attributions,
        exemplars_per_class=exemplars,
        vocabulary=vocabulary,
        k=k,
        method=aggr,
    )
    fid = compute_fidelity(model=model, data=data, profiles=profiles, top_k=k, device=device)
    return _mean_fid(fid)


# ---------------------------------------------------------------------------
# Ablation 1: Top-K sensitivity
# ---------------------------------------------------------------------------

def ablation_topk(device="cpu"):
    print("\n" + "="*60)
    print("  ABLATION 1: Top-K Sensitivity")
    print("="*60)

    results = {}  # (dataset, model, seed, k) -> (fp, fm)

    for dataset, model, seeds in DATASETS_MODELS_SEEDS:
        for seed in seeds:
            rdir = _rdir(dataset, model, seed)
            try:
                attributions = _load_ig_attributions(rdir)
                exemplars    = _load_exemplars(rdir)
                vocabulary   = get_vocabulary(dataset, data_root=DATA_ROOT)
                data, gnn, _, _ = load_dataset(dataset, data_root=DATA_ROOT,
                                               model_type=model, device=device, seed=seed)
            except Exception as e:
                print(f"  SKIP {dataset}/{model}/seed_{seed}: {e}")
                continue

            for k in TOP_K_VALUES:
                fp, fm = _compute_fid(gnn, data, attributions, exemplars,
                                      vocabulary, k, "mean", device)
                results[(dataset, model, seed, k)] = (fp, fm)
                print(f"  {dataset:<10} {model} seed={seed} k={k:2d}  Fid+={fp:.4f}  Fid-={fm:.4f}")

    return results


# ---------------------------------------------------------------------------
# Ablation 2: Attribution method (IG vs Grad×Input)
# ---------------------------------------------------------------------------

def ablation_attr_method(device="cpu"):
    print("\n" + "="*60)
    print("  ABLATION 2: Attribution Method (IG vs Grad×Input)")
    print("="*60)

    results = {}  # (dataset, model, seed, method) -> (fp, fm)

    for dataset, model, seeds in ATTR_CONFIGS:
        for seed in seeds:
            rdir = _rdir(dataset, model, seed)
            try:
                ig_attributions = _load_ig_attributions(rdir)
                exemplars       = _load_exemplars(rdir)
                vocabulary      = get_vocabulary(dataset, data_root=DATA_ROOT)
                data, gnn, _, _ = load_dataset(dataset, data_root=DATA_ROOT,
                                               model_type=model, device=device, seed=seed)
            except Exception as e:
                print(f"  SKIP {dataset}/{model}/seed_{seed}: {e}")
                continue

            # IG (already computed)
            fp_ig, fm_ig = _compute_fid(gnn, data, ig_attributions, exemplars,
                                        vocabulary, 20, "mean", device)
            results[(dataset, model, seed, "ig")] = (fp_ig, fm_ig)

            # Grad×Input (compute on the fly)
            all_exemplar_indices = [idx for idxs in exemplars.values() for idx in idxs]
            gi_attributions = compute_grad_times_input(
                model=gnn, data=data,
                exemplar_indices=all_exemplar_indices,
                abs_value=True, device=device,
            )
            fp_gi, fm_gi = _compute_fid(gnn, data, gi_attributions, exemplars,
                                        vocabulary, 20, "mean", device)
            results[(dataset, model, seed, "grad_input")] = (fp_gi, fm_gi)

            print(f"  {dataset:<10} {model} seed={seed}  "
                  f"IG: Fid+={fp_ig:.4f} Fid-={fm_ig:.4f}  |  "
                  f"GradIn: Fid+={fp_gi:.4f} Fid-={fm_gi:.4f}")

    return results


# ---------------------------------------------------------------------------
# Ablation 3: Aggregation function
# ---------------------------------------------------------------------------

def ablation_aggregation(device="cpu"):
    print("\n" + "="*60)
    print("  ABLATION 3: Aggregation Function")
    print("="*60)

    results = {}  # (dataset, model, seed, aggr) -> (fp, fm)

    for dataset, model, seeds in DATASETS_MODELS_SEEDS:
        for seed in seeds:
            rdir = _rdir(dataset, model, seed)
            try:
                attributions = _load_ig_attributions(rdir)
                exemplars    = _load_exemplars(rdir)
                vocabulary   = get_vocabulary(dataset, data_root=DATA_ROOT)
                data, gnn, _, _ = load_dataset(dataset, data_root=DATA_ROOT,
                                               model_type=model, device=device, seed=seed)
            except Exception as e:
                print(f"  SKIP {dataset}/{model}/seed_{seed}: {e}")
                continue

            for aggr in AGGR_METHODS:
                fp, fm = _compute_fid(gnn, data, attributions, exemplars,
                                      vocabulary, 20, aggr, device)
                results[(dataset, model, seed, aggr)] = (fp, fm)
                print(f"  {dataset:<10} {model} seed={seed} aggr={aggr:<6}  "
                      f"Fid+={fp:.4f}  Fid-={fm:.4f}")

    return results


# ---------------------------------------------------------------------------
# Summarise and format LaTeX
# ---------------------------------------------------------------------------

def summarise_topk(results):
    """Mean±std over seeds for each (dataset, k)."""
    print("\n\n--- Top-K Summary (mean±std over 5 seeds) ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    model = "gcn"
    rows = {}
    for dataset in datasets:
        for k in TOP_K_VALUES:
            vals = [results[(dataset, model, s, k)] for s in range(5)
                    if (dataset, model, s, k) in results]
            if not vals:
                continue
            fp = np.array([v[0] for v in vals])
            fm = np.array([v[1] for v in vals])
            rows[(dataset, k)] = (fp.mean(), fp.std(), fm.mean(), fm.std())
            print(f"  {dataset:<10} k={k:2d}  "
                  f"Fid+={fp.mean():.3f}±{fp.std():.3f}  "
                  f"Fid-={fm.mean():.3f}±{fm.std():.3f}")
    return rows

def summarise_attr(results):
    """Mean over seed=0 for each (dataset, model, method)."""
    print("\n\n--- Attribution Method Summary (seed 0) ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    models   = ["gcn", "gat", "sage", "gin"]
    rows = {}
    for dataset in datasets:
        for model in models:
            for method in ATTR_METHODS:
                key = (dataset, model, 0, method)
                if key not in results:
                    continue
                fp, fm = results[key]
                rows[(dataset, model, method)] = (fp, fm)
                print(f"  {dataset:<10} {model:<4} {method:<10}  "
                      f"Fid+={fp:.3f}  Fid-={fm:.3f}")
    return rows

def summarise_aggregation(results):
    """Mean±std over seeds for each (dataset, aggr)."""
    print("\n\n--- Aggregation Summary (mean±std over 5 seeds) ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    model = "gcn"
    rows = {}
    for dataset in datasets:
        for aggr in AGGR_METHODS:
            vals = [results[(dataset, model, s, aggr)] for s in range(5)
                    if (dataset, model, s, aggr) in results]
            if not vals:
                continue
            fp = np.array([v[0] for v in vals])
            fm = np.array([v[1] for v in vals])
            rows[(dataset, aggr)] = (fp.mean(), fp.std(), fm.mean(), fm.std())
            print(f"  {dataset:<10} aggr={aggr:<6}  "
                  f"Fid+={fp.mean():.3f}±{fp.std():.3f}  "
                  f"Fid-={fm.mean():.3f}±{fm.std():.3f}")
    return rows


def print_latex_topk(summary):
    print("\n\n--- LaTeX: Top-K table ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    header = ["Dataset"] + [f"k={k}" for k in TOP_K_VALUES]
    print("Fid- (mean±std)")
    print(" & ".join(header) + " \\\\")
    for dataset in datasets:
        row = [dataset.capitalize()]
        for k in TOP_K_VALUES:
            if (dataset, k) in summary:
                _, _, fmm, fms = summary[(dataset, k)]
                row.append(f"${fmm:.3f}\\pm{fms:.3f}$")
            else:
                row.append("--")
        print(" & ".join(row) + " \\\\")

def print_latex_attr(summary):
    print("\n\n--- LaTeX: Attribution method table ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    models   = ["gcn", "gat", "sage", "gin"]
    print("Fid- (seed 0)")
    header = ["Dataset", "Model", "IG (Fid-)", "Grad×In (Fid-)"]
    print(" & ".join(header) + " \\\\")
    for dataset in datasets:
        for model in models:
            ig_key = (dataset, model, "ig")
            gi_key = (dataset, model, "grad_input")
            if ig_key not in summary or gi_key not in summary:
                continue
            _, fm_ig = summary[ig_key]
            _, fm_gi = summary[gi_key]
            bold_ig = f"\\textbf{{{fm_ig:.3f}}}" if fm_ig >= fm_gi else f"{fm_ig:.3f}"
            bold_gi = f"\\textbf{{{fm_gi:.3f}}}" if fm_gi > fm_ig else f"{fm_gi:.3f}"
            print(f"{dataset.capitalize()} & {model.upper()} & {bold_ig} & {bold_gi} \\\\")

def print_latex_aggr(summary):
    print("\n\n--- LaTeX: Aggregation function table ---")
    datasets = ["cora", "citeseer", "wisconsin"]
    print("Fid- (mean±std)")
    header = ["Dataset"] + [f"{a.capitalize()}" for a in AGGR_METHODS]
    print(" & ".join(header) + " \\\\")
    for dataset in datasets:
        row = [dataset.capitalize()]
        vals = []
        for aggr in AGGR_METHODS:
            if (dataset, aggr) in summary:
                _, _, fmm, fms = summary[(dataset, aggr)]
                vals.append((fmm, fms))
            else:
                vals.append(None)
        best = max((v[0] for v in vals if v), default=None)
        for v in vals:
            if v is None:
                row.append("--")
            elif v[0] == best:
                row.append(f"$\\mathbf{{{v[0]:.3f}\\pm{v[1]:.3f}}}$")
            else:
                row.append(f"${v[0]:.3f}\\pm{v[1]:.3f}$")
        print(" & ".join(row) + " \\\\")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="GRAFT ablation studies")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ablation", default="all",
                   choices=["topk", "attr", "aggregation", "all"])
    args = p.parse_args()

    topk_res = attr_res = aggr_res = {}

    if args.ablation in ("topk", "all"):
        topk_res = ablation_topk(device=args.device)
        topk_sum = summarise_topk(topk_res)
        print_latex_topk(topk_sum)

    if args.ablation in ("attr", "all"):
        attr_res = ablation_attr_method(device=args.device)
        attr_sum = summarise_attr(attr_res)
        print_latex_attr(attr_sum)

    if args.ablation in ("aggregation", "all"):
        aggr_res = ablation_aggregation(device=args.device)
        aggr_sum = summarise_aggregation(aggr_res)
        print_latex_aggr(aggr_sum)

    # Save raw results
    def _ser(d):
        return {str(k): list(v) for k, v in d.items()}

    out = {
        "topk":        _ser(topk_res),
        "attr_method": _ser(attr_res),
        "aggregation": _ser(aggr_res),
    }
    out_path = os.path.join(RESULTS_ROOT, "ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nRaw results saved → {out_path}")


if __name__ == "__main__":
    main()
