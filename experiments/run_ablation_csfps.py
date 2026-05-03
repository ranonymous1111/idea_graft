"""
Ablation: Confidence-Stratified FPS (CS-FPS) vs baseline FPS.

Compares four conditions on Fid- and Jaccard stability:
  A  fps   + mean          (current default)
  B  cs_fps + mean          (Stage 1 change: confidence-stratified exemplars)
  C  fps   + conf_weighted  (Stage 3 change: confidence-weighted aggregation)
  D  cs_fps + conf_weighted (both Stage 1 + Stage 3)

Datasets: cora (GCN), citeseer (GCN), wisconsin (GCN)
Seeds:    0-4
Output:   LaTeX table rows + plain text summary
"""

import sys
import os
import json
import itertools
import numpy as np

# Make src/ importable
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "src"))

import torch
from data.datasets import load_dataset
from data.feature_names import get_vocabulary, get_class_names
from explainer.exemplar import select_exemplars
from explainer.attribution import compute_ig_attributions
from explainer.aggregation import aggregate_class_importance, get_top_features
from evaluation.fidelity import compute_fidelity


# -------------------------------------------------------------------------
# Config
# -------------------------------------------------------------------------

DATASETS = ["cora", "citeseer", "wisconsin"]
MODEL    = "gcn"
SEEDS    = [0, 1, 2, 3, 4]
K_EX     = 10   # exemplars per class
TOP_K    = 20   # features per class
N_STEPS  = 50   # IG integration steps
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

CONDITIONS = [
    ("A", "fps",    "mean"),
    ("B", "cs_fps", "mean"),
    ("C", "fps",    "conf_weighted"),
    ("D", "cs_fps", "conf_weighted"),
]

DATA_ROOT    = os.path.join(PROJ, "data")
RESULTS_ROOT = os.path.join(PROJ, "results")   # existing checkpoints


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

@torch.no_grad()
def get_confidence_scores(model, data, device):
    model = model.to(device).eval()
    out, _ = model(data.x.to(device), data.edge_index.to(device))
    probs = torch.exp(out).cpu().numpy()
    model.cpu()
    pred = probs.argmax(axis=1)
    return probs[np.arange(len(pred)), pred]


def jaccard(set_a, set_b):
    a, b = set(set_a), set(set_b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_jaccard_stability(profiles_per_seed):
    """profiles_per_seed: list of {cls: [(name, score), ...]} per seed."""
    num_classes = len(profiles_per_seed[0])
    class_jaccards = []
    for cls in profiles_per_seed[0]:
        sets = [set(n for n, _ in p[cls]) for p in profiles_per_seed]
        pairs = [(sets[i], sets[j])
                 for i in range(len(sets)) for j in range(i + 1, len(sets))]
        class_jaccards.append(np.mean([jaccard(a, b) for a, b in pairs]))
    return float(np.mean(class_jaccards))


def run_one(dataset, model_key, seed, ex_method, agg_method):
    """Run one (dataset, model, seed, condition) and return (fid_minus, profiles)."""
    data, model, gnn_pred, node_emb = load_dataset(
        dataset, data_root=DATA_ROOT, model_type=model_key,
        device=DEVICE, seed=seed,
    )
    vocabulary = get_vocabulary(dataset, data_root=DATA_ROOT)
    num_classes = int(data.y.max().item()) + 1

    # Confidence scores
    conf_arr = get_confidence_scores(model, data, DEVICE)

    # Stage 1: exemplar selection
    exemplars = select_exemplars(
        node_embeddings=node_emb,
        gnn_pred=gnn_pred,
        num_classes=num_classes,
        target_size=K_EX,
        method=ex_method,
        seed=seed,
        confidence_scores=conf_arr if ex_method == "cs_fps" else None,
    )

    # Stage 2: Integrated Gradients
    all_ex = [idx for v in exemplars.values() for idx in v]
    attributions = compute_ig_attributions(
        model=model, data=data, exemplar_indices=all_ex,
        n_steps=N_STEPS, device=DEVICE,
    )

    # Stage 3: aggregation
    conf_dict = {i: float(conf_arr[i]) for i in range(len(conf_arr))} \
        if agg_method == "conf_weighted" else None

    class_imp = aggregate_class_importance(
        attributions=attributions,
        exemplars_per_class=exemplars,
        method=agg_method,
        confidence_scores=conf_dict,
    )
    profiles = {cls: get_top_features(imp, vocabulary, k=TOP_K)
                for cls, imp in class_imp.items()}

    # Stage 4: fidelity
    fidelity = compute_fidelity(
        model=model, data=data, profiles=profiles,
        top_k=TOP_K, device=DEVICE,
    )
    fid_minus = np.mean([v["fidelity_minus"] for v in fidelity.values()])
    return fid_minus, profiles


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    # results[dataset][cond_label] = {"fid_minus": [per-seed], "jaccard": [per-seed]}
    results = {ds: {lbl: {"fid_minus": [], "jaccard": []} for lbl, _, _ in CONDITIONS}
               for ds in DATASETS}

    total = len(DATASETS) * len(CONDITIONS) * len(SEEDS)
    done  = 0
    for ds in DATASETS:
        for lbl, ex_method, agg_method in CONDITIONS:
            profiles_seeds = []
            for seed in SEEDS:
                print(f"\n[{done+1}/{total}] {ds}/{MODEL} seed={seed} "
                      f"cond={lbl} ({ex_method}+{agg_method})")
                fid, profiles = run_one(ds, MODEL, seed, ex_method, agg_method)
                results[ds][lbl]["fid_minus"].append(fid)
                profiles_seeds.append(profiles)
                done += 1
            j = mean_jaccard_stability(profiles_seeds)
            results[ds][lbl]["jaccard"] = j   # scalar (across seeds)

    # -------------------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------------------
    print("\n\n" + "="*72)
    print("CS-FPS ABLATION RESULTS")
    print("="*72)
    header = f"{'Dataset':<18} {'Cond':<4} {'Ex-method':<10} {'Agg-method':<14} "
    header += f"{'Fid-':>8}  {'Jaccard':>8}"
    print(header)
    print("-"*72)
    for ds in DATASETS:
        for lbl, ex_method, agg_method in CONDITIONS:
            fd = results[ds][lbl]["fid_minus"]
            jac = results[ds][lbl]["jaccard"]
            print(f"{ds:<18} {lbl:<4} {ex_method:<10} {agg_method:<14} "
                  f"{np.mean(fd):.3f}±{np.std(fd):.3f}  {jac:.3f}")

    # -------------------------------------------------------------------------
    # LaTeX table (delta vs condition A)
    # -------------------------------------------------------------------------
    print("\n\n% --- LaTeX ablation table (CS-FPS) ---")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{CS-FPS ablation: Fidelity$^-$ and Jaccard stability "
          r"(mean\,$\pm$\,std, 5 seeds, GCN). "
          r"\textbf{A}: FPS + Mean (baseline). "
          r"\textbf{B}: CS-FPS + Mean. "
          r"\textbf{C}: FPS + Conf-Weighted. "
          r"\textbf{D}: CS-FPS + Conf-Weighted. "
          r"\textbf{Bold}: improvement over \textbf{A}.}")
    print(r"\label{tab:ablation_csfps}")
    print(r"\small")
    print(r"\begin{tabular}{l cccc cccc}")
    print(r"\toprule")
    print(r"& \multicolumn{4}{c}{Fid$^-$} & \multicolumn{4}{c}{Jaccard} \\")
    print(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    print(r"Dataset & A & B & C & D & A & B & C & D \\")
    print(r"\midrule")
    for ds in DATASETS:
        row_fid = []
        row_jac = []
        for lbl, _, _ in CONDITIONS:
            fd = results[ds][lbl]["fid_minus"]
            jac = results[ds][lbl]["jaccard"]
            row_fid.append((np.mean(fd), np.std(fd)))
            row_jac.append(jac)

        def fmt_fid(mean_val, std_val, is_best):
            s = f"{mean_val:.3f}"
            return r"\textbf{" + s + r"}" if is_best else s

        def fmt_jac(val, is_best):
            s = f"{val:.3f}"
            return r"\textbf{" + s + r"}" if is_best else s

        # Bold if better than A by ≥0.001
        best_fid = max(range(4), key=lambda i: row_fid[i][0])
        best_jac = max(range(4), key=lambda i: row_jac[i])
        a_fid = row_fid[0][0]
        a_jac = row_jac[0]

        fid_strs = [
            fmt_fid(row_fid[i][0], row_fid[i][1],
                    row_fid[i][0] > a_fid + 0.001 and i == best_fid)
            for i in range(4)
        ]
        jac_strs = [
            fmt_jac(row_jac[i],
                    row_jac[i] > a_jac + 0.001 and i == best_jac)
            for i in range(4)
        ]
        ds_label = ds.replace("-", "\\-")
        print(f"{ds_label:<18} & " + " & ".join(fid_strs) + " & " +
              " & ".join(jac_strs) + r" \\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # -------------------------------------------------------------------------
    # Save raw results JSON
    # -------------------------------------------------------------------------
    out_path = os.path.join(PROJ, "results", "ablation_csfps.json")
    import json as _json

    serializable = {}
    for ds in results:
        serializable[ds] = {}
        for lbl in results[ds]:
            serializable[ds][lbl] = {
                "fid_minus": results[ds][lbl]["fid_minus"],
                "jaccard": float(results[ds][lbl]["jaccard"]),
            }
    with open(out_path, "w") as f:
        _json.dump(serializable, f, indent=2)
    print(f"\nRaw results saved to {out_path}")


if __name__ == "__main__":
    main()
