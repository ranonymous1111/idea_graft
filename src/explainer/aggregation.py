"""
Class-level feature importance aggregation for FeaXemplar.

Takes per-exemplar attribution vectors and aggregates them into a single
class-level importance profile, then selects the top-K most important features.

Usage:
    class_importance = aggregate_class_importance(
        attributions,         # {node_idx: np.ndarray [d]}
        exemplars_per_class,  # {class_label: [node_idx, ...]}
    )
    # class_importance[c] -> np.ndarray [d]  (mean |IG| over class exemplars)

    top_features = get_top_features(
        class_importance[c],
        vocabulary,           # {feat_idx: word_name}
        k=20,
    )
    # top_features -> [(word_name, score), ...]  sorted descending
"""

import numpy as np
from typing import Dict, List, Tuple


def aggregate_class_importance(
    attributions: Dict[int, np.ndarray],
    exemplars_per_class: Dict[int, List[int]],
    method: str = "mean",
    confidence_scores: Dict[int, float] = None,
) -> Dict[int, np.ndarray]:
    """
    Aggregate per-exemplar attribution vectors into one vector per class.

    Args:
        attributions:        {node_idx: attribution_array [d]}
        exemplars_per_class: {class_label: [node_idx, ...]}
        method:              "mean" | "median" | "max" | "conf_weighted"
        confidence_scores:   {node_idx: float} — softmax probability of the predicted
                             class.  Required when method='conf_weighted'.

    Returns:
        {class_label: importance_array [d]}  — higher = more important
    """
    if method == "conf_weighted" and confidence_scores is None:
        raise ValueError("confidence_scores must be provided for method='conf_weighted'.")

    class_importance = {}

    for cls, node_indices in exemplars_per_class.items():
        valid = [node_indices[i] for i in range(len(node_indices))
                 if node_indices[i] in attributions]

        if not valid:
            # No attributions for this class; return zeros
            d = next(iter(attributions.values())).shape[0]
            class_importance[cls] = np.zeros(d)
            continue

        stack = np.stack([attributions[idx] for idx in valid], axis=0)  # [|E_c|, d]

        if method == "mean":
            imp = stack.mean(axis=0)
        elif method == "median":
            imp = np.median(stack, axis=0)
        elif method == "max":
            imp = stack.max(axis=0)
        elif method == "conf_weighted":
            weights = np.array([confidence_scores.get(idx, 1.0) for idx in valid],
                               dtype=np.float64)
            w_sum = weights.sum()
            if w_sum == 0:
                imp = stack.mean(axis=0)
            else:
                imp = (weights[:, None] * stack).sum(axis=0) / w_sum
        else:
            raise ValueError(f"Unknown aggregation method: {method}. "
                             f"Choose from: mean, median, max, conf_weighted")

        class_importance[cls] = imp

    return class_importance


def get_top_features(
    importance: np.ndarray,
    vocabulary: Dict[int, str],
    k: int = 20,
) -> List[Tuple[str, float]]:
    """
    Return the top-k most important features with their names and scores.

    Args:
        importance:  1-D array of feature importance scores.
        vocabulary:  {feat_idx: feature_name}
        k:           number of features to return.

    Returns:
        List of (feature_name, score) tuples, sorted by score descending.
    """
    k = min(k, len(importance))
    top_indices = np.argpartition(importance, -k)[-k:]
    top_indices = top_indices[np.argsort(importance[top_indices])[::-1]]

    return [(vocabulary.get(int(i), f"word_{i}"), float(importance[i]))
            for i in top_indices]


def build_class_profiles(
    attributions: Dict[int, np.ndarray],
    exemplars_per_class: Dict[int, List[int]],
    vocabulary: Dict[int, str],
    k: int = 20,
    method: str = "mean",
    confidence_scores: Dict[int, float] = None,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Full pipeline: aggregate → top-k per class.

    Returns:
        {class_label: [(feature_name, score), ...]}  top-k per class
    """
    class_importance = aggregate_class_importance(
        attributions, exemplars_per_class, method=method,
        confidence_scores=confidence_scores,
    )
    profiles = {}
    for cls, imp in class_importance.items():
        profiles[cls] = get_top_features(imp, vocabulary, k=k)
    return profiles


def normalise_importance(importance: np.ndarray) -> np.ndarray:
    """L1-normalise an importance vector so scores sum to 1."""
    total = importance.sum()
    if total == 0:
        return importance
    return importance / total
