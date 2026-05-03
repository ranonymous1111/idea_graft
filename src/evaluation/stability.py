"""Explanation stability (Jaccard consistency) across seeds.

For each (dataset, model), computes pairwise Jaccard overlap of top-K feature
sets across all available seeds.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

High mean Jaccard (close to 1.0) means the global explanation is stable and
reproducible regardless of the random seed — a key property for trustworthy
global explanations.
"""

import json
import os
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np


def jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union > 0 else 0.0


def compute_stability(
    dataset: str,
    model: str,
    seeds: List[int],
    top_k: int = 20,
    results_root: str = "results",
) -> Dict:
    """
    Compute Jaccard stability of top-K feature sets across seeds.

    Returns:
        {
            "per_class": {class_idx: {"mean_jaccard": float, "std_jaccard": float, "n_pairs": int}},
            "overall_mean_jaccard": float,
            "overall_std_jaccard": float,
            "n_seeds": int,
            "n_pairs": int,
        }
    """
    seed_profiles: Dict[int, Dict[int, set]] = {}
    for seed in seeds:
        path = os.path.join(
            results_root, dataset, model, f"seed_{seed}", "feature_profiles.json"
        )
        if not os.path.exists(path):
            continue
        with open(path) as f:
            raw = json.load(f)
        seed_profiles[seed] = {
            int(k): {name for name, _ in v[:top_k]}
            for k, v in raw.items()
        }

    available = list(seed_profiles.keys())
    if len(available) < 2:
        return {"error": "fewer than 2 seeds available", "n_seeds": len(available)}

    all_classes: set = set()
    for profiles in seed_profiles.values():
        all_classes.update(profiles.keys())

    per_class_jaccards: Dict[int, List[float]] = {cls: [] for cls in all_classes}
    pairs = list(combinations(available, 2))
    for seed_a, seed_b in pairs:
        for cls in all_classes:
            set_a = seed_profiles[seed_a].get(cls, set())
            set_b = seed_profiles[seed_b].get(cls, set())
            per_class_jaccards[cls].append(jaccard(set_a, set_b))

    per_class_stats: Dict[int, Dict] = {}
    all_jaccards: List[float] = []
    for cls, scores in per_class_jaccards.items():
        per_class_stats[cls] = {
            "mean_jaccard": round(float(np.mean(scores)), 4),
            "std_jaccard": round(float(np.std(scores)), 4),
            "n_pairs": len(scores),
        }
        all_jaccards.extend(scores)

    return {
        "per_class": per_class_stats,
        "overall_mean_jaccard": round(float(np.mean(all_jaccards)), 4),
        "overall_std_jaccard": round(float(np.std(all_jaccards)), 4),
        "n_seeds": len(available),
        "n_pairs": len(pairs),
    }


def run_stability_analysis(
    datasets: List[str],
    models: List[str],
    seeds: List[int],
    top_k: int = 20,
    results_root: str = "results",
) -> Dict:
    """Run stability analysis and save per-(dataset, model) results.

    Returns nested summary: {dataset: {model: mean_jaccard}}.
    """
    summary: Dict[str, Dict[str, float]] = {}
    for dataset in datasets:
        summary[dataset] = {}
        for model in models:
            result = compute_stability(
                dataset=dataset, model=model, seeds=seeds,
                top_k=top_k, results_root=results_root,
            )
            if "error" in result:
                continue

            out_path = os.path.join(results_root, dataset, model,
                                    "jaccard_stability.json")
            serializable = {
                k: v for k, v in result.items() if k != "per_class"
            }
            serializable["per_class"] = {
                str(cls): v for cls, v in result["per_class"].items()
            }
            with open(out_path, "w") as f:
                json.dump(serializable, f, indent=2)
            print(f"  Saved → {out_path}")

            summary[dataset][model] = result["overall_mean_jaccard"]

    return summary
