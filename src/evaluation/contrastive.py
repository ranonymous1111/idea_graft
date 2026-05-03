"""Contrastive class profiles.

For class c, the discriminative score for feature i is:
    d_c[i] = mu_c[i] - max_{c' != c} mu_{c'}[i]

This filters out "generic" features that fire for multiple classes and
highlights truly class-discriminative ones.

High positive d_c[i]:  feature i is more important for class c than any other.
Near-zero  d_c[i]:     feature i is similarly important for another class too.
Negative   d_c[i]:     feature i is actually more characteristic of other classes.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


def compute_contrastive_profiles(
    profiles_raw: Dict[str, List],
    top_k: int = 20,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Compute contrastive class profiles from raw feature_profiles.json data.

    Args:
        profiles_raw: {str(class_idx): [[feature_name, score], ...]}
                      As loaded from feature_profiles.json.
        top_k:        Number of top contrastive features to return per class.

    Returns:
        {class_idx: [(feature_name, contrastive_score), ...]} sorted descending.
    """
    # Build feature-importance dict per class
    classes = {int(k): dict(v) for k, v in profiles_raw.items()}

    # Union of all feature names seen
    all_features = sorted({f for feats in classes.values() for f in feats})
    if not all_features:
        return {}

    feat_idx = {f: i for i, f in enumerate(all_features)}
    class_list = sorted(classes.keys())
    n_classes = len(class_list)
    n_feats = len(all_features)

    # Build importance matrix [n_classes, n_feats]
    importance = np.zeros((n_classes, n_feats), dtype=np.float64)
    for ci, cls in enumerate(class_list):
        for feat, score in classes[cls].items():
            importance[ci, feat_idx[feat]] = score

    # Contrastive score: mu_c - max_{c' != c} mu_{c'}
    contrastive = np.zeros_like(importance)
    for ci in range(n_classes):
        other_mask = np.ones(n_classes, dtype=bool)
        other_mask[ci] = False
        max_others = importance[other_mask].max(axis=0)  # [n_feats]
        contrastive[ci] = importance[ci] - max_others

    # Select top_k by contrastive score per class
    results: Dict[int, List[Tuple[str, float]]] = {}
    for ci, cls in enumerate(class_list):
        scores = contrastive[ci]
        if n_feats <= top_k:
            top_idx = np.argsort(scores)[::-1]
        else:
            top_idx = np.argpartition(scores, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        results[cls] = [
            (all_features[j], round(float(scores[j]), 8))
            for j in top_idx
        ]

    return results


def run_contrastive_analysis(
    datasets: List[str],
    models: List[str],
    seeds: List[int],
    top_k: int = 20,
    results_root: str = "results",
) -> None:
    """Compute and save contrastive profiles for all (dataset, model, seed)."""
    for dataset in datasets:
        for model in models:
            for seed in seeds:
                path = os.path.join(
                    results_root, dataset, model, f"seed_{seed}",
                    "feature_profiles.json",
                )
                if not os.path.exists(path):
                    continue

                with open(path) as f:
                    profiles_raw = json.load(f)

                contrastive = compute_contrastive_profiles(profiles_raw, top_k=top_k)

                serializable = {
                    str(cls): [[name, score] for name, score in feats]
                    for cls, feats in contrastive.items()
                }
                out_path = os.path.join(
                    results_root, dataset, model, f"seed_{seed}",
                    "contrastive_profiles.json",
                )
                with open(out_path, "w") as f:
                    json.dump(serializable, f, indent=2)
                print(f"  Saved → {out_path}")
