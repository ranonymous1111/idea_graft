"""
Extended ablation: Mean |IG| (A) vs Confidence-Weighted aggregation (C)
across ALL 13 datasets × GCN × 5 seeds.

Conditions:
  A  fps + mean           (default)
  C  fps + conf_weighted  (proposed)

Output: plain text table + LaTeX rows + ablation_csfps_full.json
"""

import sys
import os
import json
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "src"))

import torch
from data.datasets import load_dataset
from data.feature_names import get_vocabulary
from explainer.exemplar import select_exemplars
from explainer.attribution import compute_ig_attributions
from explainer.aggregation import aggregate_class_importance, get_top_features
from evaluation.fidelity import compute_fidelity

DATASETS = [
    "cora", "citeseer", "pubmed",
    "coauthor-cs", "coauthor-physics",
    "computers", "photo",
    "chameleon", "squirrel",
    "actor",
    "wisconsin", "cornell", "texas",
]
MODEL    = "gcn"
SEEDS    = [0, 1, 2, 3, 4]
K_EX     = 10
TOP_K    = 20
N_STEPS  = 50
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

CONDITIONS = [
    ("A", "fps", "mean"),
    ("C", "fps", "conf_weighted"),
]

DATA_ROOT    = os.path.join(PROJ, "data")


@torch.no_grad()
def get_confidence_scores(model, data, device):
    model = model.to(device).eval()
    out, _ = model(data.x.to(device), data.edge_index.to(device))
    probs = torch.exp(out).cpu().numpy()
    model.cpu()
    pred = probs.argmax(axis=1)
    return probs[np.arange(len(pred)), pred]


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_jaccard(profiles_seeds):
    classes = list(profiles_seeds[0].keys())
    jacs = []
    for cls in classes:
        sets = [set(n for n, _ in p[cls]) for p in profiles_seeds]
        pairs = [(sets[i], sets[j])
                 for i in range(len(sets)) for j in range(i+1, len(sets))]
        jacs.append(np.mean([jaccard(a, b) for a, b in pairs]))
    return float(np.mean(jacs))


def run_one(dataset, seed, ex_method, agg_method):
    data, model, gnn_pred, node_emb = load_dataset(
        dataset, data_root=DATA_ROOT, model_type=MODEL,
        device=DEVICE, seed=seed,
    )
    vocabulary = get_vocabulary(dataset, data_root=DATA_ROOT)
    num_classes = int(data.y.max().item()) + 1

    conf_arr = get_confidence_scores(model, data, DEVICE)

    exemplars = select_exemplars(
        node_embeddings=node_emb,
        gnn_pred=gnn_pred,
        num_classes=num_classes,
        target_size=K_EX,
        method=ex_method,
        seed=seed,
        confidence_scores=conf_arr if ex_method == "cs_fps" else None,
    )

    all_ex = [idx for v in exemplars.values() for idx in v]
    attributions = compute_ig_attributions(
        model=model, data=data, exemplar_indices=all_ex,
        n_steps=N_STEPS, device=DEVICE,
    )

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

    fidelity = compute_fidelity(
        model=model, data=data, profiles=profiles,
        top_k=TOP_K, device=DEVICE,
    )
    fid_minus = float(np.mean([v["fidelity_minus"] for v in fidelity.values()]))
    return fid_minus, profiles


def main():
    total = len(DATASETS) * len(CONDITIONS) * len(SEEDS)
    done  = 0

    results = {ds: {lbl: {"fid_minus": [], "jaccard": None}
                    for lbl, _, _ in CONDITIONS}
               for ds in DATASETS}

    for ds in DATASETS:
        for lbl, ex_method, agg_method in CONDITIONS:
            seeds_profiles = []
            for seed in SEEDS:
                print(f"[{done+1}/{total}] {ds}/{MODEL} seed={seed} "
                      f"cond={lbl} ({ex_method}+{agg_method})", flush=True)
                fid, profiles = run_one(ds, seed, ex_method, agg_method)
                results[ds][lbl]["fid_minus"].append(fid)
                seeds_profiles.append(profiles)
                done += 1
            results[ds][lbl]["jaccard"] = mean_jaccard(seeds_profiles)

    # ── Plain text summary ──────────────────────────────────────────────────
    print("\n\n" + "="*72, flush=True)
    print("CONF-WEIGHTED ABLATION  (all 13 datasets, GCN)", flush=True)
    print("="*72, flush=True)
    print(f"{'Dataset':<20} {'Fid-(A)':>10}  {'Fid-(C)':>10}  "
          f"{'Delta':>7}  {'J(A)':>7}  {'J(C)':>7}", flush=True)
    print("-"*72, flush=True)
    for ds in DATASETS:
        fa = results[ds]["A"]["fid_minus"]
        fc = results[ds]["C"]["fid_minus"]
        ja = results[ds]["A"]["jaccard"]
        jc = results[ds]["C"]["jaccard"]
        delta = np.mean(fc) - np.mean(fa)
        print(f"{ds:<20} {np.mean(fa):.3f}±{np.std(fa):.3f}  "
              f"{np.mean(fc):.3f}±{np.std(fc):.3f}  "
              f"{delta:+.3f}  {ja:.3f}  {jc:.3f}", flush=True)

    # ── LaTeX table ─────────────────────────────────────────────────────────
    print("\n% --- LaTeX (conf-weighted full ablation) ---", flush=True)
    print(r"\begin{table}[h]", flush=True)
    print(r"\centering", flush=True)
    print(r"\caption{Confidence-weighted aggregation ablation across all 13 datasets "
          r"(GCN, mean\,$\pm$\,std, 5 seeds). "
          r"\textbf{A}: FPS\,+\,Mean (default). "
          r"\textbf{C}: FPS\,+\,Conf-Weighted. "
          r"$\Delta$: Fid$^-$(C)$-$Fid$^-$(A). "
          r"\textbf{Bold}: C improves on A by $>$0.005.}", flush=True)
    print(r"\label{tab:ablation_cw_full}", flush=True)
    print(r"\small", flush=True)
    print(r"\begin{tabular}{l cc c cc}", flush=True)
    print(r"\toprule", flush=True)
    print(r"Dataset & Fid$^-$(A) & Fid$^-$(C) & $\Delta$ & $J$(A) & $J$(C) \\",
          flush=True)
    print(r"\midrule", flush=True)

    groups = [
        ("Citation", ["cora", "citeseer", "pubmed"]),
        ("Co-authorship", ["coauthor-cs", "coauthor-physics"]),
        ("Amazon", ["computers", "photo"]),
        ("Wikipedia", ["chameleon", "squirrel"]),
        ("WebKB", ["wisconsin", "cornell", "texas"]),
        ("Actor", ["actor"]),
    ]
    for grp_name, grp_ds in groups:
        print(r"\rowcolor{rowgray}\multicolumn{6}{l}{\textit{" +
              grp_name + r"}} \\", flush=True)
        for ds in grp_ds:
            fa = results[ds]["A"]["fid_minus"]
            fc = results[ds]["C"]["fid_minus"]
            ja = results[ds]["A"]["jaccard"]
            jc = results[ds]["C"]["jaccard"]
            delta = np.mean(fc) - np.mean(fa)
            c_wins = delta > 0.005
            fc_str = (r"\textbf{" + f"{np.mean(fc):.3f}" + r"}"
                      if c_wins else f"{np.mean(fc):.3f}")
            jc_str = (r"\textbf{" + f"{jc:.3f}" + r"}"
                      if (jc - ja) > 0.005 else f"{jc:.3f}")
            ds_tex = ds.replace("coauthor-", "Coauthor-").replace(
                "computers", "Computers").replace("photo", "Photo").replace(
                "actor", "Actor").replace("chameleon", "Chameleon").replace(
                "squirrel", "Squirrel").replace("wisconsin", "Wisconsin").replace(
                "cornell", "Cornell").replace("texas", "Texas").replace(
                "cora", "Cora").replace("citeseer", "CiteSeer").replace(
                "pubmed", "PubMed")
            print(f"{ds_tex:<18} & {np.mean(fa):.3f} & {fc_str} & "
                  f"{delta:+.3f} & {ja:.3f} & {jc_str} \\\\", flush=True)
    print(r"\bottomrule", flush=True)
    print(r"\end{tabular}", flush=True)
    print(r"\end{table}", flush=True)

    # ── Save JSON ────────────────────────────────────────────────────────────
    out = {ds: {lbl: {"fid_minus": results[ds][lbl]["fid_minus"],
                      "jaccard": results[ds][lbl]["jaccard"]}
                for lbl, _, _ in CONDITIONS}
           for ds in DATASETS}
    path = os.path.join(PROJ, "results", "ablation_csfps_full.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {path}", flush=True)


if __name__ == "__main__":
    main()
