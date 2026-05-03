"""
Exemplar selection for FeaXemplar.

Three methods are provided:
  - 'fps'      (default) Farthest Point Sampling — robust to embedding scale;
                directly maximises pairwise diversity.
  - 'cs_fps'   Confidence-Stratified FPS — splits the exemplar budget between
                high-confidence nodes (class prototypes) and low-confidence but
                correctly-predicted nodes (boundary/hard cases).  Requires
                confidence_scores to be passed to select_exemplars().
  - 'coverage' GnnXemplar's reverse-KNN + greedy set-cover (kept for ablation).

Usage:
    exemplars = select_exemplars(
        node_embeddings,   # np.ndarray [N, d]
        gnn_pred,          # np.ndarray [N]  (predicted class for each node)
        num_classes=7,
        target_size=10,
        method='fps',
    )
    # exemplars[c] -> list of global node indices for class c
"""

import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# Farthest Point Sampling  (default, robust to embedding scale)
# ---------------------------------------------------------------------------

def _fps(embeddings: np.ndarray, k: int, seed: int = 0) -> list:
    """
    Farthest Point Sampling on rows of `embeddings`.

    1. Start from the node closest to the class centroid.
    2. Greedily pick the node maximally distant from all already-chosen nodes.

    Returns a list of local indices (length min(k, len(embeddings))).
    """
    n = len(embeddings)
    k = min(k, n)

    # Seed: node closest to centroid
    centroid = embeddings.mean(axis=0, keepdims=True)        # [1, d]
    dists_to_centroid = np.linalg.norm(embeddings - centroid, axis=1)
    first = int(np.argmin(dists_to_centroid))

    chosen = [first]
    # min dist from each node to the nearest chosen exemplar
    min_dists = np.linalg.norm(embeddings - embeddings[first], axis=1)
    min_dists[first] = -1.0   # mark as chosen

    for _ in range(k - 1):
        next_idx = int(np.argmax(min_dists))
        chosen.append(next_idx)
        # Update min-distances
        new_dists = np.linalg.norm(embeddings - embeddings[next_idx], axis=1)
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[next_idx] = -1.0

    return chosen


# ---------------------------------------------------------------------------
# Confidence-Stratified FPS  (CS-FPS)
# ---------------------------------------------------------------------------

def _cs_fps(embeddings: np.ndarray, confidence: np.ndarray, k: int) -> list:
    """
    Confidence-Stratified Farthest Point Sampling.

    Splits the budget k into:
      k_core  = k // 2  exemplars from high-confidence nodes (class prototypes)
      k_bound = k - k_core exemplars from low-confidence nodes (boundary/hard cases)

    The confidence threshold is the per-class median, giving an adaptive 50/50 split.
    If either stratum has fewer nodes than its budget, the remainder is taken from
    the other stratum.

    Args:
        embeddings: float array [N_c, d]  — embeddings already filtered to this class.
        confidence: float array [N_c]     — model confidence (softmax prob) per node.
        k:          total exemplar budget.

    Returns:
        list of local indices (length min(k, N_c)).
    """
    n = len(embeddings)
    k = min(k, n)
    if k == 0:
        return []

    k_core = k // 2
    k_bound = k - k_core

    # Adaptive split at median confidence
    tau = float(np.median(confidence))
    high_mask = confidence >= tau
    low_mask = ~high_mask

    high_idx = np.where(high_mask)[0]
    low_idx = np.where(low_mask)[0]

    # Rebalance budget if a stratum is too small
    if len(high_idx) < k_core:
        k_core = len(high_idx)
        k_bound = min(k - k_core, len(low_idx))
    if len(low_idx) < k_bound:
        k_bound = len(low_idx)
        # Backfill from high stratum
        k_core = min(k - k_bound, len(high_idx))

    chosen = []
    if k_core > 0 and len(high_idx) > 0:
        local = _fps(embeddings[high_idx], k=k_core)
        chosen.extend(high_idx[local].tolist())
    if k_bound > 0 and len(low_idx) > 0:
        local = _fps(embeddings[low_idx], k=k_bound)
        chosen.extend(low_idx[local].tolist())

    return chosen


# ---------------------------------------------------------------------------
# Coverage maximization  (GnnXemplar's original, kept for ablation)
# ---------------------------------------------------------------------------

def _find_reverse_knn(distance_mat, k):
    num_nodes = distance_mat.shape[0]
    knn = []
    for node in range(num_nodes):
        if k >= num_nodes:
            topk = np.argsort(distance_mat[node]).tolist()
        else:
            topk = np.argpartition(distance_mat[node], -k)[-k:].tolist()
        knn.append(topk)
    rknn = defaultdict(set)
    for node, knn_nodes in enumerate(knn):
        for i in knn_nodes:
            rknn[i].add(node)
    return rknn, knn


def _set_cover(knn, rknn, target_size):
    """Greedy maximum-coverage set cover (GnnXemplar algorithm)."""
    sorted_rknn = sorted(rknn.items(), key=lambda x: len(x[1]), reverse=True)
    if not sorted_rknn:
        return []
    chosen = [sorted_rknn[0][0]]
    remaining = [n for n in rknn if n != chosen[0]]
    covered = set(rknn[chosen[0]])
    del sorted_rknn

    while len(chosen) < target_size and remaining:
        best, best_gain = None, 0
        for node in remaining:
            gain = len(rknn[node] - covered)
            if gain > best_gain:
                best_gain, best = gain, node
        if best is None:
            break
        chosen.append(best)
        covered |= rknn[best]
        remaining.remove(best)

    return chosen


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def select_exemplars(
    node_embeddings: np.ndarray,
    gnn_pred: np.ndarray,
    num_classes: int,
    target_size: int = 10,
    method: str = "fps",
    knn_k: int = 5,
    sample_rate: float = 1.0,
    seed: int = 0,
    confidence_scores: np.ndarray = None,
) -> dict:
    """
    Select exemplar nodes per class.

    Args:
        node_embeddings:   float array [N, d] — penultimate-layer embeddings.
        gnn_pred:          int array   [N]    — predicted class per node.
        num_classes:       number of classes.
        target_size:       exemplars per class (upper bound).
        method:            'fps' (default), 'cs_fps', or 'coverage'.
        knn_k:             k for reverse-KNN (only used when method='coverage').
        sample_rate:       fraction of per-class nodes to consider (1.0 = all).
        seed:              random seed.
        confidence_scores: float array [N] — per-node model confidence (softmax
                           probability of the predicted class).  Required when
                           method='cs_fps'; ignored otherwise.

    Returns:
        dict {class_label (int): list of global node indices (int)}
    """
    if method == "cs_fps" and confidence_scores is None:
        raise ValueError("confidence_scores must be provided for method='cs_fps'.")

    rng = np.random.default_rng(seed)
    exemplars_per_class = {}

    for label in range(num_classes):
        mapping = np.where(gnn_pred == label)[0].tolist()
        if not mapping:
            exemplars_per_class[label] = []
            continue

        if sample_rate < 1.0:
            n_keep = max(1, int(len(mapping) * sample_rate))
            mapping = rng.choice(mapping, n_keep, replace=False).tolist()

        mapping = np.asarray(mapping)
        local_emb = node_embeddings[mapping]   # [|C|, d]

        if method == "fps":
            chosen_local = _fps(local_emb, k=target_size, seed=seed)
        elif method == "cs_fps":
            local_conf = confidence_scores[mapping]  # [|C|]
            chosen_local = _cs_fps(local_emb, local_conf, k=target_size)
        elif method == "coverage":
            dist_mat = local_emb @ local_emb.T
            rknn, knn = _find_reverse_knn(dist_mat, knn_k)
            chosen_local = _set_cover(knn=knn, rknn=rknn, target_size=target_size)
        else:
            raise ValueError(
                f"Unknown exemplar method: {method!r}. Use 'fps', 'cs_fps', or 'coverage'."
            )

        exemplars_per_class[label] = mapping[chosen_local].tolist()

    total = sum(len(v) for v in exemplars_per_class.values())
    per_class = [len(exemplars_per_class[c]) for c in range(num_classes)]
    print(f"[exemplar] Selected {total} exemplars across {num_classes} classes "
          f"({per_class} per class)")

    return exemplars_per_class


def coverage_fraction(
    exemplars_per_class: dict,
    node_embeddings: np.ndarray,
    k: int = 5,
) -> float:
    """
    Fraction of nodes within the k-NN of at least one exemplar.
    Uses cosine similarity (L2-normalised dot product).
    """
    num_nodes = node_embeddings.shape[0]
    all_exemplars = [idx for idxs in exemplars_per_class.values() for idx in idxs]
    if not all_exemplars:
        return 0.0

    # L2-normalise for cosine similarity
    norms = np.linalg.norm(node_embeddings, axis=1, keepdims=True).clip(min=1e-9)
    emb_norm = node_embeddings / norms
    dist_mat = emb_norm @ emb_norm.T   # cosine similarities

    covered = set()
    for ex in all_exemplars:
        row = dist_mat[ex].copy()
        row[ex] = -np.inf
        top_k = np.argpartition(row, -k)[-k:]
        covered.update(top_k.tolist())
        covered.add(ex)

    return len(covered) / num_nodes
