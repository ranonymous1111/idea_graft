"""Cross-architecture consensus profiles.

For each (dataset, class, seed), loads feature profiles from all 4 models
and computes which features are consistently identified across architectures.

Consensus score = |{features in top-K for >= min_agree models}| / K

High consensus score means the explanation is robust to the choice of GNN
architecture — a strong indicator of a dataset-level (not model-specific) signal.
"""

import json
import os
from typing import Dict, List, Optional, Tuple


MODELS = ["gcn", "gat", "sage", "gin"]


def compute_consensus(
    dataset: str,
    seed: int = 0,
    top_k: int = 20,
    min_agree: int = 3,
    results_root: str = "results",
    models: Optional[List[str]] = None,
) -> Dict[int, Dict]:
    """
    Compute cross-architecture consensus profiles.

    Args:
        dataset:      Dataset name.
        seed:         Seed index.
        top_k:        Number of features in each model's profile.
        min_agree:    Min number of models that must select a feature (default 3/4).
        results_root: Root directory for results.
        models:       List of model names to consider (default: all 4).

    Returns:
        {class_idx: {
            "consensus_features": [(name, n_models_agreed), ...],
            "consensus_score": float,   # |consensus| / K
            "consensus_k": int,         # number of consensus features
            "n_models": int,
            "min_agree": int,
            "per_model_features": {model: [feature_names]},
        }}
    """
    if models is None:
        models = MODELS

    per_model: Dict[str, Dict[int, List[str]]] = {}
    for model in models:
        path = os.path.join(results_root, dataset, model, f"seed_{seed}",
                            "feature_profiles.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            raw = json.load(f)
        per_model[model] = {
            int(k): [name for name, _ in v[:top_k]]
            for k, v in raw.items()
        }

    if len(per_model) < 2:
        return {}

    all_classes: set = set()
    for profiles in per_model.values():
        all_classes.update(profiles.keys())

    results: Dict[int, Dict] = {}
    for cls in sorted(all_classes):
        feature_counts: Dict[str, int] = {}
        per_model_feats: Dict[str, List[str]] = {}

        for model, profiles in per_model.items():
            feats = profiles.get(cls, [])
            per_model_feats[model] = feats
            for feat in feats:
                feature_counts[feat] = feature_counts.get(feat, 0) + 1

        # Features selected by >= min_agree models, sorted by agreement count
        consensus_feats = [
            (name, count)
            for name, count in sorted(feature_counts.items(), key=lambda x: -x[1])
            if count >= min_agree
        ]

        results[cls] = {
            "consensus_features": consensus_feats,
            "consensus_score": round(len(consensus_feats) / top_k, 4),
            "consensus_k": len(consensus_feats),
            "n_models": len(per_model),
            "min_agree": min_agree,
            "per_model_features": per_model_feats,
        }

    return results


def run_consensus_analysis(
    datasets: List[str],
    seeds: List[int],
    top_k: int = 20,
    min_agree: int = 3,
    results_root: str = "results",
) -> Dict:
    """Run consensus analysis across all datasets and seeds. Returns summary dict."""
    summary: Dict[str, Dict[int, float]] = {}

    for dataset in datasets:
        summary[dataset] = {}
        for seed in seeds:
            result = compute_consensus(
                dataset=dataset, seed=seed, top_k=top_k,
                min_agree=min_agree, results_root=results_root,
            )
            if not result:
                continue

            out_dir = os.path.join(results_root, dataset, "consensus", f"seed_{seed}")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "consensus_profiles.json")

            serializable = {
                str(cls): {
                    "consensus_features": v["consensus_features"],
                    "consensus_score": v["consensus_score"],
                    "consensus_k": v["consensus_k"],
                    "n_models": v["n_models"],
                    "min_agree": v["min_agree"],
                }
                for cls, v in result.items()
            }
            with open(out_path, "w") as f:
                json.dump(serializable, f, indent=2)
            print(f"  Saved → {out_path}")

            mean_consensus = (
                sum(v["consensus_score"] for v in result.values()) / len(result)
            )
            summary[dataset][seed] = round(mean_consensus, 4)

    return summary
