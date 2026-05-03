#!/usr/bin/env python3
"""
Aggregate fidelity results across seeds → mean ± std table.

Usage:
    python experiments/summarize.py                    # all results
    python experiments/summarize.py --datasets cora,citeseer
    python experiments/summarize.py --models gcn,gat
    python experiments/summarize.py --latex            # print LaTeX table

Output: per (dataset, model) row with mean±std for Fidelity+, Fidelity-, and Test Acc.
"""

import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")

ALL_DATASETS = [
    "cora", "citeseer", "pubmed",
    "computers", "photo", "coauthor-cs", "coauthor-physics",
    "actor", "chameleon", "squirrel", "wisconsin", "cornell", "texas",
]
ALL_MODELS = ["gcn", "gat", "sage", "gin"]


def load_fidelity(dataset: str, model: str, seed: int) -> dict | None:
    path = os.path.join(RESULTS_ROOT, dataset, model, f"seed_{seed}", "fidelity.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def summarize(datasets, models, seeds):
    rows = []
    for dataset in datasets:
        for model in models:
            fid_plus_list, fid_minus_list = [], []
            n_seeds_found = 0

            for seed in seeds:
                res = load_fidelity(dataset, model, seed)
                if res is None:
                    continue
                n_seeds_found += 1

                # Average over classes
                fp = np.mean([v["fidelity_plus"]  for v in res.values()])
                fm = np.mean([v["fidelity_minus"] for v in res.values()])
                fid_plus_list.append(fp)
                fid_minus_list.append(fm)

            if n_seeds_found == 0:
                rows.append({
                    "dataset": dataset, "model": model,
                    "seeds_found": 0,
                    "fidelity_plus_mean": float("nan"),
                    "fidelity_plus_std":  float("nan"),
                    "fidelity_minus_mean": float("nan"),
                    "fidelity_minus_std":  float("nan"),
                })
                continue

            rows.append({
                "dataset": dataset, "model": model,
                "seeds_found": n_seeds_found,
                "fidelity_plus_mean":  float(np.mean(fid_plus_list)),
                "fidelity_plus_std":   float(np.std(fid_plus_list)),
                "fidelity_minus_mean": float(np.mean(fid_minus_list)),
                "fidelity_minus_std":  float(np.std(fid_minus_list)),
            })
    return rows


def print_table(rows, latex=False):
    if latex:
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\caption{FeaXemplar fidelity results (mean $\pm$ std over 5 seeds).}")
        print(r"\begin{tabular}{llcc}")
        print(r"\toprule")
        print(r"Dataset & Model & Fidelity$^+$ ($\uparrow$) & Fidelity$^-$ ($\downarrow$) \\")
        print(r"\midrule")
        for r in rows:
            fp = (f"{r['fidelity_plus_mean']:.3f} $\\pm$ {r['fidelity_plus_std']:.3f}"
                  if not np.isnan(r['fidelity_plus_mean']) else "—")
            fm = (f"{r['fidelity_minus_mean']:.3f} $\\pm$ {r['fidelity_minus_std']:.3f}"
                  if not np.isnan(r['fidelity_minus_mean']) else "—")
            n  = r["seeds_found"]
            print(f"  {r['dataset']} & {r['model'].upper()} & {fp} & {fm} "
                  f"  % n={n}")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")
        return

    # Plain text
    header = f"{'Dataset':<18} {'Model':<6} {'n':>3}  {'Fid+':>14}  {'Fid-':>14}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if np.isnan(r['fidelity_plus_mean']):
            fp = fm = "       —"
        else:
            fp = f"{r['fidelity_plus_mean']:.3f}±{r['fidelity_plus_std']:.3f}"
            fm = f"{r['fidelity_minus_mean']:.3f}±{r['fidelity_minus_std']:.3f}"
        n = r["seeds_found"]
        print(f"{r['dataset']:<18} {r['model']:<6} {n:>3}  {fp:>14}  {fm:>14}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", type=str, default=None)
    p.add_argument("--models",   type=str, default=None)
    p.add_argument("--seeds",    type=str, default="0,1,2,3,4")
    p.add_argument("--latex",    action="store_true")
    p.add_argument("--json",     action="store_true", help="Dump raw JSON summary")
    args = p.parse_args()

    datasets = args.datasets.split(",") if args.datasets else ALL_DATASETS
    models   = args.models.split(",")   if args.models   else ALL_MODELS
    seeds    = [int(s) for s in args.seeds.split(",")]

    rows = summarize(datasets, models, seeds)

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    print_table(rows, latex=args.latex)


if __name__ == "__main__":
    main()
