"""
Integrated Gradients attribution for FeaXemplar.

Computes per-node feature attributions with respect to the GNN's
class prediction, using the Integrated Gradients method (Sundararajan et al., 2017).

The baseline is the zero-feature vector (absence of all features), which is
the natural counterfactual for binary bag-of-words Cora/CiteSeer features.

Usage:
    attributions = compute_ig_attributions(
        model,             # trained GNN (GCN/GAT with explaining flag)
        data,              # PyG Data object
        exemplar_indices,  # list of global node indices
        n_steps=50,
    )
    # attributions[node_idx] -> np.ndarray [d]  (absolute IG scores)
"""

import os
import sys
from typing import Dict, List

import numpy as np
import torch

_GNNX_SRC = os.path.join(os.path.dirname(__file__), "../../gnnxemplar/src")
if _GNNX_SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_GNNX_SRC))


# -------------------------------------------------------------------------
# Forward wrapper for captum
# -------------------------------------------------------------------------

def _make_node_forward_fn(model, edge_index, node_idx: int, target_class: int):
    """
    Return a scalar-output forward function for a specific (node, class) pair.

    f(x) -> scalar logit of node `node_idx` for class `target_class`.
    This is the correct form for captum's IntegratedGradients: gradients are
    computed w.r.t. the full input x, attributed to this single output scalar.
    """
    def forward_fn(x):
        result = model(x, edge_index)
        out = result[0] if isinstance(result, (tuple, list)) else result  # [N, C]
        return out[node_idx, target_class].unsqueeze(0)   # [1] — scalar output

    return forward_fn


# -------------------------------------------------------------------------
# Main attribution function
# -------------------------------------------------------------------------

def compute_ig_attributions(
    model,
    data,
    exemplar_indices: List[int],
    n_steps: int = 50,
    abs_value: bool = True,
    device: str = "cpu",
    internal_batch_size: int = 10,
) -> Dict[int, np.ndarray]:
    """
    Compute Integrated Gradients attributions for each exemplar node.

    Args:
        model:            Trained GNN with .explaining flag (GnnXemplar convention).
        data:             PyG Data object with .x and .edge_index.
        exemplar_indices: Global node indices to attribute.
        n_steps:          Number of Riemann approximation steps for IG.
        abs_value:        If True, return |IG| (absolute attribution).
        device:           "cpu" or "cuda".

    Returns:
        dict {node_idx (int): attribution_vector (np.ndarray, shape [d])}
        where d = data.num_node_features.
    """
    from captum.attr import IntegratedGradients

    model = model.to(device).eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    num_classes = int(data.y.max().item()) + 1

    baseline = torch.zeros_like(x)   # zero-feature baseline

    attributions = {}
    for i, node_idx in enumerate(exemplar_indices):
        target_class = int(data.y[node_idx].item())

        # Fresh forward fn closure for this (node, class) pair
        forward_fn = _make_node_forward_fn(model, edge_index, node_idx, target_class)
        ig = IntegratedGradients(forward_fn)

        x_input = x.clone().detach().requires_grad_(True)

        attr = ig.attribute(
            inputs=x_input,
            baselines=baseline,
            target=None,             # output is already scalar [1]
            n_steps=n_steps,
            method="gausslegendre",
            internal_batch_size=internal_batch_size,
        )  # shape: [N, d] — gradients w.r.t. every node's features

        # Attribution for this specific exemplar node [d]
        node_attr = attr[node_idx].detach().cpu().numpy()
        if abs_value:
            node_attr = np.abs(node_attr)

        attributions[node_idx] = node_attr

        if (i + 1) % 10 == 0 or (i + 1) == len(exemplar_indices):
            print(f"[attribution] {i+1}/{len(exemplar_indices)} exemplars processed")

    return attributions


# -------------------------------------------------------------------------
# Gradient × Input baseline (faster alternative for ablations)
# -------------------------------------------------------------------------

def compute_grad_times_input(
    model,
    data,
    exemplar_indices: List[int],
    abs_value: bool = True,
    device: str = "cpu",
) -> Dict[int, np.ndarray]:
    """
    Gradient × Input attribution (GradInput).
    Faster than IG; used as an ablation baseline.

    Returns:
        dict {node_idx: attribution_vector [d]}
    """
    model = model.to(device).eval()
    edge_index = data.edge_index.to(device)
    num_classes = int(data.y.max().item()) + 1

    attributions = {}
    for node_idx in exemplar_indices:
        target_class = int(data.y[node_idx].item())
        target = node_idx * num_classes + target_class

        x = data.x.to(device).clone().detach().requires_grad_(True)

        model.explaining = True
        out = model(x, edge_index)   # [N, C] or tuple (logits, embeddings)
        model.explaining = False

        if isinstance(out, tuple):
            out = out[0]
        score = out.reshape(-1)[target]
        score.backward()

        grad = x.grad[node_idx].detach().cpu().numpy()   # [d]
        feat = data.x[node_idx].cpu().numpy()            # [d]
        attr = grad * feat

        attributions[node_idx] = np.abs(attr) if abs_value else attr

    return attributions
