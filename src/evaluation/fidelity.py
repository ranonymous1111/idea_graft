"""
Fidelity evaluation metrics for FeaXemplar.

Fidelity+ : accuracy drop when the top-K important features are MASKED (zeroed).
             Higher = the features are genuinely important to the model.

Fidelity- : accuracy when ONLY the top-K features are kept (others zeroed).
             Higher = the features are sufficient to retain predictive performance.

Both metrics are computed class-wise and globally.

Reference: Yuan et al. (2022) "Explainability in Graph Neural Networks: A Taxonomic Survey"
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple


@torch.no_grad()
def _predict(model, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Return class predictions [N] from the model."""
    model.explaining = True
    out = model(x, edge_index)
    model.explaining = False
    out = out[0] if isinstance(out, (tuple, list)) else out  # [N, C]
    return out.argmax(dim=-1)


def compute_fidelity(
    model,
    data,
    profiles: Dict[int, List[Tuple[str, float]]],
    top_k: int = 20,
    device: str = "cpu",
) -> Dict[int, Dict[str, float]]:
    """
    Compute Fidelity+ and Fidelity- for each class.

    Args:
        model:    Trained GNN with .explaining flag.
        data:     PyG Data object (.x, .edge_index, .y, .test_mask).
        profiles: {class_idx: [(feature_name, score), ...]}
                  feature_name must be "word_{i}" or a name resolvable via
                  the vocabulary — for pure index access we need the index.
                  If names are "word_{i}", we parse i directly.
        top_k:    Number of top features to use per class.
        device:   "cpu" or "cuda".

    Returns:
        {class_idx: {"fidelity_plus": float, "fidelity_minus": float,
                     "base_acc": float}}
    """
    model = model.to(device).eval()
    x_orig = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)

    # Use test mask if available, else all nodes
    mask = data.test_mask if hasattr(data, "test_mask") else torch.ones(data.num_nodes, dtype=torch.bool)
    mask = mask.to(device)

    # Baseline accuracy
    base_preds = _predict(model, x_orig, edge_index)
    base_acc = (base_preds[mask] == y[mask]).float().mean().item()

    results = {}

    for cls, feature_scores in profiles.items():
        # Extract feature indices from profile
        # Names are expected to be "word_{i}" — parse i
        feat_indices = []
        for name, _ in feature_scores[:top_k]:
            # Names follow pattern "{prefix}_{index}" (e.g. word_42, tfidf_7, feat_3)
            try:
                feat_indices.append(int(name.rsplit("_", 1)[-1]))
            except ValueError:
                pass

        if not feat_indices:
            results[cls] = {"fidelity_plus": 0.0, "fidelity_minus": 0.0,
                            "base_acc": base_acc}
            continue

        feat_indices = list(set(feat_indices))  # deduplicate
        class_mask = mask & (y == cls)

        if class_mask.sum() == 0:
            results[cls] = {"fidelity_plus": 0.0, "fidelity_minus": 0.0,
                            "base_acc": base_acc}
            continue

        # --- Fidelity+ : mask out top-K features ---
        x_masked = x_orig.clone()
        x_masked[:, feat_indices] = 0.0
        preds_masked = _predict(model, x_masked, edge_index)
        acc_masked = (preds_masked[class_mask] == y[class_mask]).float().mean().item()
        fidelity_plus = base_acc - acc_masked   # drop in accuracy

        # --- Fidelity- : keep only top-K features ---
        x_keep = torch.zeros_like(x_orig)
        x_keep[:, feat_indices] = x_orig[:, feat_indices]
        preds_keep = _predict(model, x_keep, edge_index)
        acc_keep = (preds_keep[class_mask] == y[class_mask]).float().mean().item()
        fidelity_minus = acc_keep

        results[cls] = {
            "fidelity_plus": round(fidelity_plus, 4),
            "fidelity_minus": round(fidelity_minus, 4),
            "base_acc": round(base_acc, 4),
        }

    return results
