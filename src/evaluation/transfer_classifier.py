"""Transfer classifier experiment.

Trains logistic regression on the feature subset identified by FeaXemplar
(union of per-class top-K features) and evaluates test accuracy.

Comparisons
-----------
FeaXemplar-LR : LR on union of FeaXemplar top-K features across all classes.
Frequency-LR  : LR on union of frequency-baseline top-K features (if available).
Full-LR       : LR on all features (upper bound).
GNN-acc       : From fidelity.json base_acc.

Interpretation
--------------
If FeaXemplar-LR ≈ GNN-acc using only n_feaxemplar << n_total features, the
explanation captures the model's decision boundary with high compression ratio.
If FeaXemplar-LR >> Frequency-LR, the gradient attribution adds value beyond
simple feature statistics.
"""

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _extract_feature_indices(
    profiles: Dict[int, List],
    top_k: int = 20,
) -> List[int]:
    """Return sorted union of feature indices from all class profiles."""
    indices: set = set()
    for feats in profiles.values():
        for entry in feats[:top_k]:
            name = entry[0] if isinstance(entry, (list, tuple)) else entry
            try:
                indices.add(int(name.rsplit("_", 1)[-1]))
            except ValueError:
                pass
    return sorted(indices)


def run_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_indices: Optional[List[int]] = None,
    max_iter: int = 2000,
    C: float = 1.0,
) -> float:
    """Train logistic regression and return test accuracy (0–1)."""
    if feature_indices is not None:
        x_train = x_train[:, feature_indices]
        x_test = x_test[:, feature_indices]

    scaler = StandardScaler(with_mean=False)  # sparse-safe (BoW / TF-IDF)
    x_tr = scaler.fit_transform(x_train)
    x_te = scaler.transform(x_test)

    clf = LogisticRegression(
        max_iter=max_iter, C=C, solver="lbfgs",
        multi_class="multinomial", random_state=0,
    )
    clf.fit(x_tr, y_train)
    return round(float(accuracy_score(y_test, clf.predict(x_te))), 4)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_transfer_analysis(
    datasets: List[str],
    models: List[str],
    seeds: List[int],
    top_k: int = 20,
    data_root: str = "data",
    results_root: str = "results",
) -> Dict:
    """Run transfer classifier analysis across all (dataset, model, seed) combos.

    Returns nested summary: {dataset: {model: {seed: result_dict}}}.
    """
    src_dir = os.path.join(os.path.dirname(__file__), "..")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from data.datasets import load_dataset

    summary: Dict = {}

    for dataset in datasets:
        print(f"\n[transfer] {dataset}")
        summary[dataset] = {}

        for model in models:
            summary[dataset][model] = {}

            for seed in seeds:
                rdir = os.path.join(results_root, dataset, model, f"seed_{seed}")
                profiles_path = os.path.join(rdir, "feature_profiles.json")
                if not os.path.exists(profiles_path):
                    continue

                try:
                    data, _, _, _ = load_dataset(
                        dataset, data_root=data_root,
                        model_type=model, device="cpu", seed=seed,
                    )
                except Exception as exc:
                    print(f"  Error loading {dataset}/{model}/seed_{seed}: {exc}")
                    continue

                x = data.x.cpu().numpy()
                y = data.y.cpu().numpy()
                train_mask = data.train_mask.cpu().numpy().astype(bool)
                test_mask = data.test_mask.cpu().numpy().astype(bool)

                x_train, y_train = x[train_mask], y[train_mask]
                x_test, y_test = x[test_mask], y[test_mask]

                # FeaXemplar feature indices
                with open(profiles_path) as f:
                    profiles_raw = json.load(f)
                feax_profiles = {int(k): v for k, v in profiles_raw.items()}
                feax_indices = _extract_feature_indices(feax_profiles, top_k)

                result: Dict = {
                    "feaxemplar_lr_acc": run_lr(x_train, y_train, x_test, y_test, feax_indices),
                    "full_lr_acc": run_lr(x_train, y_train, x_test, y_test, None),
                    "n_feaxemplar_features": len(feax_indices),
                    "n_total_features": int(x.shape[1]),
                    "compression_ratio": round(len(feax_indices) / x.shape[1], 4),
                }

                # Frequency baseline
                freq_path = os.path.join(rdir, "baseline_profiles_frequency.json")
                if os.path.exists(freq_path):
                    with open(freq_path) as f:
                        freq_raw = json.load(f)
                    freq_indices = _extract_feature_indices(
                        {int(k): v for k, v in freq_raw.items()}, top_k
                    )
                    result["frequency_lr_acc"] = run_lr(
                        x_train, y_train, x_test, y_test, freq_indices
                    )
                    result["n_frequency_features"] = len(freq_indices)

                # Random baseline
                rand_path = os.path.join(rdir, "baseline_profiles_random.json")
                if os.path.exists(rand_path):
                    with open(rand_path) as f:
                        rand_raw = json.load(f)
                    rand_indices = _extract_feature_indices(
                        {int(k): v for k, v in rand_raw.items()}, top_k
                    )
                    result["random_lr_acc"] = run_lr(
                        x_train, y_train, x_test, y_test, rand_indices
                    )

                # GNN accuracy (from fidelity.json)
                fid_path = os.path.join(rdir, "fidelity.json")
                if os.path.exists(fid_path):
                    with open(fid_path) as f:
                        fid = json.load(f)
                    accs = [v["base_acc"] for v in fid.values() if "base_acc" in v]
                    if accs:
                        result["gnn_acc"] = round(float(np.mean(accs)), 4)

                out_path = os.path.join(rdir, "transfer_classifier.json")
                with open(out_path, "w") as f:
                    json.dump(result, f, indent=2)

                gnn = result.get("gnn_acc", float("nan"))
                freq = result.get("frequency_lr_acc", float("nan"))
                print(
                    f"  {dataset}/{model}/seed_{seed}: "
                    f"FeaX-LR={result['feaxemplar_lr_acc']:.4f}  "
                    f"Freq-LR={freq:.4f}  "
                    f"Full-LR={result['full_lr_acc']:.4f}  "
                    f"GNN={gnn:.4f}  "
                    f"({result['n_feaxemplar_features']}/{result['n_total_features']} feats)"
                )

                summary[dataset][model][seed] = result

    return summary
