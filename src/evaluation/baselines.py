"""Baseline feature selection methods for comparison with FeaXemplar.

Methods
-------
frequency : Select top-K features per class by mean feature value over training
            nodes.  No gradient computation required — purely data-driven.
random    : Select K features uniformly at random per class (sanity-check floor).

These baselines are saved alongside FeaXemplar profiles and evaluated with the
same fidelity metrics, allowing direct comparison.

Expected fidelity ordering:  FeaXemplar >= frequency > random
(if FeaXemplar does not beat frequency, the gradient signal adds no value).
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def frequency_baseline(
    data,
    top_k: int = 20,
    vocabulary: Optional[Dict[int, str]] = None,
    use_train_mask: bool = True,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Select top-K features per class by mean feature value over training nodes.

    Args:
        data:           PyG Data object (.x [N,d], .y [N], .train_mask [N]).
        top_k:          Number of features to select per class.
        vocabulary:     {feature_index: feature_name}. If None, uses "feat_{i}".
        use_train_mask: If True, restrict mean computation to training nodes.

    Returns:
        {class_idx: [(feature_name, mean_value), ...]} sorted descending.
    """
    x = data.x.cpu().numpy()
    y = data.y.cpu().numpy()
    n_features = x.shape[1]

    if use_train_mask and hasattr(data, "train_mask"):
        mask = data.train_mask.cpu().numpy().astype(bool)
    else:
        mask = np.ones(len(y), dtype=bool)

    if vocabulary is None:
        vocabulary = {i: f"feat_{i}" for i in range(n_features)}

    n_classes = int(y.max()) + 1
    k = min(top_k, n_features)
    profiles: Dict[int, List[Tuple[str, float]]] = {}

    for cls in range(n_classes):
        class_mask = mask & (y == cls)
        if class_mask.sum() == 0:
            profiles[cls] = []
            continue

        means = x[class_mask].mean(axis=0)  # [d]
        top_indices = np.argpartition(means, -k)[-k:]
        top_indices = top_indices[np.argsort(means[top_indices])[::-1]]

        profiles[cls] = [
            (vocabulary.get(int(i), f"feat_{i}"), round(float(means[i]), 8))
            for i in top_indices
        ]

    return profiles


def random_baseline(
    data,
    top_k: int = 20,
    vocabulary: Optional[Dict[int, str]] = None,
    seed: int = 0,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Select K features uniformly at random per class (reproducible sanity baseline).

    Returns:
        {class_idx: [(feature_name, 1.0), ...]}
    """
    rng = random.Random(seed)
    n_features = data.x.shape[1]
    n_classes = int(data.y.max().item()) + 1

    if vocabulary is None:
        vocabulary = {i: f"feat_{i}" for i in range(n_features)}

    all_indices = list(range(n_features))
    k = min(top_k, n_features)
    profiles: Dict[int, List[Tuple[str, float]]] = {}

    for cls in range(n_classes):
        selected = rng.sample(all_indices, k)
        profiles[cls] = [
            (vocabulary.get(i, f"feat_{i}"), 1.0) for i in selected
        ]

    return profiles


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_baseline_analysis(
    datasets: List[str],
    models: List[str],
    seeds: List[int],
    top_k: int = 20,
    data_root: str = "data",
    results_root: str = "results",
) -> None:
    """Compute and save frequency + random baseline profiles for all combos."""
    import sys
    src_dir = os.path.join(os.path.dirname(__file__), "..")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from data.datasets import load_dataset
    from data.feature_names import get_vocabulary

    for dataset in datasets:
        print(f"\n[baselines] {dataset}")

        try:
            data, _, _, _ = load_dataset(
                dataset, data_root=data_root, model_type="gcn",
                device="cpu", seed=0,
            )
        except Exception as exc:
            print(f"  Error loading {dataset}: {exc}")
            continue

        vocabulary = get_vocabulary(dataset, data_root=data_root)

        # Frequency baseline is data-only (same for all models/seeds)
        freq_profiles = frequency_baseline(data, top_k=top_k, vocabulary=vocabulary)

        for model in models:
            for seed in seeds:
                rdir = os.path.join(results_root, dataset, model, f"seed_{seed}")
                if not os.path.exists(rdir):
                    continue

                # Frequency
                freq_serial = {
                    str(cls): [[name, score] for name, score in feats]
                    for cls, feats in freq_profiles.items()
                }
                with open(os.path.join(rdir, "baseline_profiles_frequency.json"), "w") as f:
                    json.dump(freq_serial, f, indent=2)

                # Random (seed-dependent)
                rand_profiles = random_baseline(
                    data, top_k=top_k, vocabulary=vocabulary, seed=seed
                )
                rand_serial = {
                    str(cls): [[name, score] for name, score in feats]
                    for cls, feats in rand_profiles.items()
                }
                with open(os.path.join(rdir, "baseline_profiles_random.json"), "w") as f:
                    json.dump(rand_serial, f, indent=2)

        print(f"  Saved frequency + random baselines → {dataset} ({len(models)} models × {len(seeds)} seeds)")
