"""Dataset bias/artifact detection via FeaXemplar.

Injects a synthetic bias feature that is perfectly correlated with a target
class label, retrains a GNN on the modified dataset, then verifies that
FeaXemplar recovers the injected feature in the top-K for the target class.

This experiment demonstrates that FeaXemplar can detect spurious correlations
(feature shortcuts) that a model has learned to exploit — a key application for
model debugging and dataset auditing.

Design
------
1. Load a dataset and inject a noisy binary feature correlated with class 0.
   - P(feat=1 | class 0) = 1 - noise    (default 0.95)
   - P(feat=1 | class c≠0) = noise       (default 0.05)
2. Train a fresh GNN from scratch on the modified dataset.
3. Run full FeaXemplar pipeline (exemplar → IG attribution → aggregation).
4. Report whether the injected feature appears in top-K for class 0.

Usage
-----
    python src/evaluation/bias_detection.py --dataset cora --model gcn
    python src/evaluation/bias_detection.py --dataset cora --model gcn --noise 0.1
"""

import argparse
import copy
import json
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

# Make src/ importable when run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Bias injection
# ---------------------------------------------------------------------------

def inject_bias_feature(data, target_class: int = 0, noise: float = 0.05, seed: int = 42):
    """
    Append one synthetic binary feature correlated with target_class.

    P(feat=1 | class == target_class) = 1 - noise
    P(feat=1 | class != target_class) = noise

    Returns:
        data_biased:      Modified PyG Data (new .x with appended column).
        injected_index:   Column index of the injected feature.
    """
    rng = np.random.RandomState(seed)
    y = data.y.cpu().numpy()
    n = len(y)

    bias = np.zeros(n, dtype=np.float32)
    bias[y == target_class] = rng.binomial(
        1, 1 - noise, size=(y == target_class).sum()
    ).astype(np.float32)
    bias[y != target_class] = rng.binomial(
        1, noise, size=(y != target_class).sum()
    ).astype(np.float32)

    corr = float(np.corrcoef(bias, (y == target_class).astype(float))[0, 1])
    print(f"  Injected bias feature: corr with class-{target_class} label = {corr:.4f}")

    import copy as _copy
    data_biased = _copy.copy(data)
    # Ensure x is a new tensor (not shared) before appending
    bias_col = torch.tensor(bias, dtype=torch.float32).unsqueeze(1)
    data_biased.x = torch.cat([data.x.cpu(), bias_col.cpu()], dim=1)
    # Move all other tensors to CPU explicitly
    for attr in ["edge_index", "y", "train_mask", "val_mask", "test_mask"]:
        if hasattr(data, attr):
            setattr(data_biased, attr, getattr(data, attr).cpu())
    injected_index = int(data_biased.x.shape[1]) - 1
    print(f"  Feature index of injected bias: {injected_index}")
    return data_biased, injected_index


# ---------------------------------------------------------------------------
# Mini GNN trainer (self-contained, no load_dataset dependency)
# ---------------------------------------------------------------------------

def _train_gnn_on_biased(data_biased, model_type: str, device: str,
                          seed: int = 42, epochs: int = 200):
    """Train a fresh GNN on the biased dataset and return (model, gnn_pred, node_emb)."""
    from models.gnn import GCN, GAT, SAGE, GIN

    torch.manual_seed(seed)
    in_dim = data_biased.x.shape[1]
    num_classes = int(data_biased.y.max().item()) + 1
    hidden = 64

    arch_map = {"gcn": GCN, "gat": GAT, "sage": SAGE, "gin": GIN}
    ModelClass = arch_map[model_type]
    model = ModelClass(in_channels=in_dim, hidden_channels=hidden,
                       out_channels=num_classes).to(device)

    data_biased = data_biased.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    train_mask = data_biased.train_mask

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        model.explaining = True
        out = model(data_biased.x, data_biased.edge_index)
        model.explaining = False
        logits = out[0] if isinstance(out, (tuple, list)) else out
        loss = F.nll_loss(logits[train_mask], data_biased.y[train_mask])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                model.explaining = True
                out = model(data_biased.x, data_biased.edge_index)
                model.explaining = False
                logits = out[0] if isinstance(out, (tuple, list)) else out
                val_acc = (logits.argmax(dim=-1)[data_biased.test_mask]
                           == data_biased.y[data_biased.test_mask]).float().mean()
            print(f"    epoch {epoch+1:3d}  loss={loss.item():.4f}  test_acc={val_acc:.4f}")
            model.train()

    model.eval()
    model.to("cpu")
    # Move data back to CPU manually to avoid PyG shallow-copy device issues
    x_cpu = data_biased.x.cpu()
    ei_cpu = data_biased.edge_index.cpu()
    with torch.no_grad():
        model.explaining = True
        out = model(x_cpu, ei_cpu)
        model.explaining = False
        logits, emb = out if isinstance(out, (tuple, list)) else (out, None)
        gnn_pred = logits.argmax(dim=-1).numpy()
        node_emb = emb.numpy() if emb is not None else logits.numpy()

    # Return a clean CPU data object
    from torch_geometric.data import Data as PyGData
    data_cpu = PyGData(
        x=x_cpu,
        edge_index=ei_cpu,
        y=data_biased.y.cpu(),
        train_mask=data_biased.train_mask.cpu(),
        val_mask=data_biased.val_mask.cpu(),
        test_mask=data_biased.test_mask.cpu(),
    )
    return model, gnn_pred, node_emb, data_cpu


# ---------------------------------------------------------------------------
# Detection check
# ---------------------------------------------------------------------------

def check_bias_detected(
    profiles_serial: Dict[str, list],
    injected_index: int,
    target_class: int = 0,
    top_k: int = 20,
) -> Dict[int, Dict]:
    """Return per-class detection results."""
    results: Dict[int, Dict] = {}
    for cls_str, feats in profiles_serial.items():
        cls = int(cls_str)
        top_indices = []
        for name, _ in feats[:top_k]:
            try:
                top_indices.append(int(name.rsplit("_", 1)[-1]))
            except ValueError:
                pass
        rank = next((i for i, idx in enumerate(top_indices) if idx == injected_index), -1)
        results[cls] = {
            "bias_detected": injected_index in top_indices,
            "bias_rank": rank,          # 0-indexed; -1 if not in top_k
        }
    target = results.get(target_class, {"bias_detected": False, "bias_rank": -1})
    print(f"  Class {target_class}: bias detected = {target['bias_detected']}, "
          f"rank = {target['bias_rank']}")
    return results


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_bias_detection(
    dataset: str = "cora",
    model: str = "gcn",
    target_class: int = 0,
    noise: float = 0.05,
    top_k: int = 20,
    k_exemplars: int = 10,
    n_steps: int = 50,
    device: str = "cpu",
    seed: int = 42,
    data_root: str = "data",
    results_root: str = "results",
    epochs: int = 200,
    llm_audit: bool = False,
    llm_backend: str = "anthropic",
    llm_api_key: str = None,
) -> Dict:
    """End-to-end bias injection + detection experiment."""
    from data.datasets import load_dataset
    from data.feature_names import get_vocabulary
    from explainer.exemplar import select_exemplars
    from explainer.attribution import compute_ig_attributions
    from explainer.aggregation import build_class_profiles

    print(f"\n[bias_detection] {dataset}/{model}  target_class={target_class}  noise={noise}")

    # 1. Load original data
    data, _, _, _ = load_dataset(
        dataset, data_root=data_root, model_type=model, device="cpu", seed=seed
    )

    # 2. Inject bias feature
    data_biased, injected_index = inject_bias_feature(
        data, target_class=target_class, noise=noise, seed=seed
    )

    # 3. Retrain GNN on biased data (always on CPU to avoid CUDA state leakage issues)
    print(f"  Training {model} on biased dataset for {epochs} epochs ...")
    model_obj, gnn_pred, node_emb, data_cpu = _train_gnn_on_biased(
        data_biased, model_type=model, device="cpu", seed=seed, epochs=epochs
    )

    # 4. Exemplar selection
    num_classes = int(data.y.max().item()) + 1
    exemplars = select_exemplars(
        node_embeddings=node_emb,
        gnn_pred=gnn_pred,
        num_classes=num_classes,
        target_size=k_exemplars,
    )
    all_exemplar_indices = [idx for v in exemplars.values() for idx in v]

    # 5. IG attribution on biased data
    print(f"  Computing IG for {len(all_exemplar_indices)} exemplars ...")
    attr = compute_ig_attributions(
        model=model_obj,
        data=data_cpu,
        exemplar_indices=all_exemplar_indices,
        n_steps=n_steps,
        device="cpu",
    )

    # 6. Build class profiles with extended vocabulary
    vocabulary = get_vocabulary(dataset, data_root=data_root)
    vocab_extended = dict(vocabulary)
    vocab_extended[injected_index] = f"INJECTED_BIAS_{injected_index}"

    profiles = build_class_profiles(
        attributions=attr,
        exemplars_per_class=exemplars,
        vocabulary=vocab_extended,
        k=top_k,
    )
    profiles_serial = {
        str(cls): [[name, score] for name, score in feats]
        for cls, feats in profiles.items()
    }

    # 7. Detection check
    detection = check_bias_detected(profiles_serial, injected_index, target_class, top_k)

    # 8. Optional LLM audit
    llm_flagged = None
    llm_audit_result = None
    if llm_audit:
        from evaluation.llm_judge import audit_features
        from data.feature_names import get_class_names
        class_names = get_class_names(dataset)
        audit = audit_features(
            profiles={int(cls): [(n, s) for n, s in feats]
                      for cls, feats in profiles_serial.items()},
            class_names=class_names,
            dataset=dataset,
            backend=llm_backend,
            api_key=llm_api_key,
            top_k=top_k,
        )
        injected_name = f"INJECTED_BIAS_{injected_index}"
        llm_flagged = injected_name in audit.get(target_class, {}).get("flagged_features", [])
        llm_audit_result = {str(cls): v for cls, v in audit.items()}
        print(f"  LLM audit: injected feature flagged = {llm_flagged}")

    result = {
        "dataset": dataset,
        "model": model,
        "injected_index": injected_index,
        "target_class": target_class,
        "noise": noise,
        "bias_detected_target": detection.get(target_class, {}).get("bias_detected", False),
        "bias_rank_target": detection.get(target_class, {}).get("bias_rank", -1),
        "detection_per_class": {str(cls): v for cls, v in detection.items()},
        "llm_flagged": llm_flagged,
        "llm_audit": llm_audit_result,
        "profiles": profiles_serial,
    }

    out_dir = os.path.join(results_root, dataset, model, f"seed_{seed}_bias")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "bias_detection.json")
    with open(out_path, "w") as f:
        json.dump({k: v for k, v in result.items() if k != "profiles"}, f, indent=2)
    with open(os.path.join(out_dir, "feature_profiles.json"), "w") as f:
        json.dump(profiles_serial, f, indent=2)
    print(f"  Saved → {out_dir}/")

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="FeaXemplar bias detection experiment")
    p.add_argument("--dataset", default="cora")
    p.add_argument("--model", default="gcn", choices=["gcn", "gat", "sage", "gin"])
    p.add_argument("--target_class", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--k_exemplars", type=int, default=10)
    p.add_argument("--n_steps", type=int, default=50)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", default="data")
    p.add_argument("--results_root", default="results")
    args = p.parse_args()

    result = run_bias_detection(
        dataset=args.dataset, model=args.model,
        target_class=args.target_class, noise=args.noise,
        top_k=args.top_k, k_exemplars=args.k_exemplars,
        n_steps=args.n_steps, epochs=args.epochs,
        device=args.device, seed=args.seed,
        data_root=args.data_root, results_root=args.results_root,
    )

    print("\n=== RESULT ===")
    print(f"Bias detected for target class {result['target_class']}: "
          f"{result['bias_detected_target']}  (rank {result['bias_rank_target']})")
