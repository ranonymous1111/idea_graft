#!/usr/bin/env python3
"""
FPS vs Random selection ablation.

Compares Jaccard stability and Fid- of profiles built from:
  (a) FPS-selected k=10 exemplars (deterministic)
  (b) Randomly-sampled k=10 nodes per class (5 trials → mean Jaccard)

Datasets: cora, citeseer, wisconsin × GCN × seed 0.
Attribution: Grad×Input (fast).
"""

import os, sys, json, random
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from data.datasets import load_dataset
from data.feature_names import get_vocabulary
from explainer.aggregation import build_class_profiles
from explainer.attribution import compute_grad_times_input
from evaluation.fidelity import compute_fidelity

DATA_ROOT    = os.path.join(PROJECT_ROOT, "data")
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")
DATASETS     = ["cora", "citeseer", "wisconsin"]
K_FEAT       = 20
K_EXPL       = 10
N_RAND_TRIALS = 5


def jaccard_pairwise(sets):
    """Mean pairwise Jaccard of a list of sets."""
    n = len(sets)
    if n < 2:
        return 1.0
    total, count = 0.0, 0
    for i in range(n):
        for j in range(i+1, n):
            u = len(sets[i] | sets[j])
            inter = len(sets[i] & sets[j])
            total += inter / u if u > 0 else 1.0
            count += 1
    return total / count


def jaccard_of_profiles(profiles_list, k=K_FEAT):
    """
    profiles_list: list of {cls: [(feat,score),...]} dicts
    Returns mean Jaccard over classes.
    """
    all_classes = set()
    for p in profiles_list:
        all_classes |= set(p.keys())
    jacs = []
    for cls in all_classes:
        sets = [set(f for f,s in p.get(cls, [])[:k]) for p in profiles_list]
        jacs.append(jaccard_pairwise(sets))
    return float(np.mean(jacs))


def mean_fid(fid_dict):
    fp = np.mean([v["fidelity_plus"]  for v in fid_dict.values()])
    fm = np.mean([v["fidelity_minus"] for v in fid_dict.values()])
    return float(fp), float(fm)


def run(device="cpu"):
    results = {}
    for dataset in DATASETS:
        rdir = os.path.join(RESULTS_ROOT, dataset, "gcn", "seed_0")
        try:
            data, gnn, _, _ = load_dataset(dataset, data_root=DATA_ROOT,
                                           model_type="gcn", device=device, seed=0)
            vocabulary = get_vocabulary(dataset, data_root=DATA_ROOT)
            with open(os.path.join(rdir, "exemplars.json")) as f:
                fps_exemplars = {int(k): v for k, v in json.load(f).items()}
        except Exception as e:
            print(f"SKIP {dataset}: {e}")
            continue

        # Build class node index lists
        labels = data.y.cpu().numpy()
        classes = sorted(set(int(c) for c in labels))
        class_nodes = {c: [int(i) for i in np.where(labels == c)[0]] for c in classes}

        # ---- FPS profiles (5 identical runs → Jaccard=1 unless determinism breaks) ----
        fps_attr = compute_grad_times_input(
            gnn, data,
            exemplar_indices=[idx for idxs in fps_exemplars.values() for idx in idxs],
            abs_value=True, device=device)
        fps_profiles_rep = []
        for _ in range(5):
            p = build_class_profiles(fps_attr, fps_exemplars, vocabulary, k=K_FEAT, method="mean")
            fps_profiles_rep.append(p)
        fps_jac = jaccard_of_profiles(fps_profiles_rep)

        fid_fps = compute_fidelity(gnn, data, fps_profiles_rep[0], top_k=K_FEAT, device=device)
        _, fps_fm = mean_fid(fid_fps)

        # ---- Random selection (N_RAND_TRIALS different random subsets) ----
        rand_profiles = []
        rand_fms = []
        rng = random.Random(42)
        for trial in range(N_RAND_TRIALS):
            rand_exemplars = {c: rng.sample(class_nodes[c], min(K_EXPL, len(class_nodes[c])))
                              for c in classes}
            rand_indices = [idx for idxs in rand_exemplars.values() for idx in idxs]
            rand_attr = compute_grad_times_input(
                gnn, data, exemplar_indices=rand_indices,
                abs_value=True, device=device)
            p = build_class_profiles(rand_attr, rand_exemplars, vocabulary, k=K_FEAT, method="mean")
            rand_profiles.append(p)
            fid_rand = compute_fidelity(gnn, data, p, top_k=K_FEAT, device=device)
            _, fm = mean_fid(fid_rand)
            rand_fms.append(fm)

        rand_jac = jaccard_of_profiles(rand_profiles)
        rand_fm  = float(np.mean(rand_fms))

        results[dataset] = {
            "fps_jaccard": fps_jac, "fps_fid_minus": fps_fm,
            "rand_jaccard": rand_jac, "rand_fid_minus": rand_fm,
        }
        print(f"{dataset:<10}  FPS: Jac={fps_jac:.3f} Fid-={fps_fm:.3f}  |  "
              f"Rand: Jac={rand_jac:.3f} Fid-={rand_fm:.3f}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("  FPS vs Random Selection Ablation")
    print("=" * 60)
    res = run(device="cpu")
    out_path = os.path.join(RESULTS_ROOT, "fps_vs_random_ablation.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved → {out_path}")
