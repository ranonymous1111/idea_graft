"""
Parallel ablation launcher — splits 130 runs across N GPUs.

Usage (4 GPUs, default):
    python experiments/run_ablation_parallel.py

Usage (custom GPU count / subset):
    python experiments/run_ablation_parallel.py --n_gpus 2
    python experiments/run_ablation_parallel.py --gpus 0,2

Worker mode (called internally, do not invoke directly):
    CUDA_VISIBLE_DEVICES=0 python experiments/run_ablation_parallel.py \
        --worker --runs /tmp/chunk_0.json --out /tmp/partial_0.json

Output:
    results/ablation_csfps_full.json   (same schema as sequential version)
    plain-text table + LaTeX rows printed to stdout
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable  # same interpreter / venv that launched us

# ── Experiment config ─────────────────────────────────────────────────────────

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

CONDITIONS = [
    ("A", "fps", "mean"),
    ("C", "fps", "conf_weighted"),
]

DATA_ROOT = os.path.join(PROJ, "data")


# ═════════════════════════════════════════════════════════════════════════════
# WORKER — runs a list of (dataset, cond_label, ex_method, agg_method, seed)
# ═════════════════════════════════════════════════════════════════════════════

def _worker_main(runs_path: str, out_path: str) -> None:
    """Execute a chunk of runs and save per-run results to out_path."""
    sys.path.insert(0, os.path.join(PROJ, "src"))

    import torch
    from data.datasets import load_dataset
    from data.feature_names import get_vocabulary
    from explainer.exemplar import select_exemplars
    from explainer.attribution import compute_ig_attributions
    from explainer.aggregation import aggregate_class_importance, get_top_features
    from evaluation.fidelity import compute_fidelity

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[worker] device={device}  pid={os.getpid()}", flush=True)

    with open(runs_path) as f:
        runs = json.load(f)

    @torch.no_grad()
    def get_confidence(model, data):
        model = model.to(device).eval()
        out, _ = model(data.x.to(device), data.edge_index.to(device))
        probs = torch.exp(out).cpu().numpy()
        model.cpu()
        pred = probs.argmax(axis=1)
        return probs[np.arange(len(pred)), pred]

    def jaccard(a, b):
        a, b = set(a), set(b)
        return len(a & b) / len(a | b) if (a or b) else 1.0

    results = []
    for i, run in enumerate(runs):
        ds       = run["dataset"]
        cond     = run["cond"]
        ex_meth  = run["ex_method"]
        agg_meth = run["agg_method"]
        seed     = run["seed"]
        total    = len(runs)

        print(f"[worker pid={os.getpid()}] [{i+1}/{total}] "
              f"{ds}/{MODEL} seed={seed} cond={cond} "
              f"({ex_meth}+{agg_meth})", flush=True)

        data, model, gnn_pred, node_emb = load_dataset(
            ds, data_root=DATA_ROOT, model_type=MODEL,
            device=device, seed=seed,
        )
        vocab       = get_vocabulary(ds, data_root=DATA_ROOT)
        num_classes = int(data.y.max().item()) + 1
        conf_arr    = get_confidence(model, data)

        exemplars = select_exemplars(
            node_embeddings=node_emb,
            gnn_pred=gnn_pred,
            num_classes=num_classes,
            target_size=K_EX,
            method=ex_meth,
            seed=seed,
            confidence_scores=conf_arr if ex_meth == "cs_fps" else None,
        )

        all_ex = [idx for v in exemplars.values() for idx in v]
        attributions = compute_ig_attributions(
            model=model, data=data, exemplar_indices=all_ex,
            n_steps=N_STEPS, device=device,
        )

        conf_dict = {int(i): float(conf_arr[i]) for i in range(len(conf_arr))} \
            if agg_meth == "conf_weighted" else None

        class_imp = aggregate_class_importance(
            attributions=attributions,
            exemplars_per_class=exemplars,
            method=agg_meth,
            confidence_scores=conf_dict,
        )
        profiles = {cls: get_top_features(imp, vocab, k=TOP_K)
                    for cls, imp in class_imp.items()}

        fidelity  = compute_fidelity(
            model=model, data=data, profiles=profiles,
            top_k=TOP_K, device=device,
        )
        fid_minus = float(np.mean([v["fidelity_minus"] for v in fidelity.values()]))

        # Store only feature names (not scores) for jaccard — keeps file small
        top_names = {cls: [n for n, _ in feat_list]
                     for cls, feat_list in profiles.items()}

        results.append({
            "dataset":   ds,
            "cond":      cond,
            "seed":      seed,
            "fid_minus": fid_minus,
            "top_names": top_names,
        })

    with open(out_path, "w") as f:
        json.dump(results, f)
    print(f"[worker pid={os.getpid()}] saved {len(results)} results → {out_path}",
          flush=True)


# ═════════════════════════════════════════════════════════════════════════════
# MERGER — combines partial JSONs into final table
# ═════════════════════════════════════════════════════════════════════════════

def _jaccard_across_seeds(seed_profiles: list[dict]) -> float:
    """seed_profiles: list of {cls: [feat_name, ...]}"""
    classes = list(seed_profiles[0].keys())
    jacs = []
    for cls in classes:
        sets = [set(p[cls]) for p in seed_profiles]
        pairs = [(sets[i], sets[j])
                 for i in range(len(sets)) for j in range(i+1, len(sets))]
        pair_j = []
        for a, b in pairs:
            pair_j.append(len(a & b) / len(a | b) if (a or b) else 1.0)
        jacs.append(float(np.mean(pair_j)))
    return float(np.mean(jacs))


def _merge_and_report(partial_paths: list[str]) -> None:
    # Collect all run records
    all_records = []
    for p in partial_paths:
        with open(p) as f:
            all_records.extend(json.load(f))

    # Group by (dataset, cond)
    from collections import defaultdict
    grouped = defaultdict(lambda: defaultdict(list))  # [ds][cond] = [records]
    for rec in all_records:
        grouped[rec["dataset"]][rec["cond"]].append(rec)

    # Build summary
    summary = {}
    for ds in DATASETS:
        summary[ds] = {}
        for lbl, _, _ in CONDITIONS:
            recs = sorted(grouped[ds][lbl], key=lambda r: r["seed"])
            fid_list   = [r["fid_minus"] for r in recs]
            seed_profs = [r["top_names"] for r in recs]
            jac        = _jaccard_across_seeds(seed_profs)
            summary[ds][lbl] = {"fid_minus": fid_list, "jaccard": jac}

    # ── Plain text ────────────────────────────────────────────────────────────
    sep = "=" * 72
    print(f"\n\n{sep}", flush=True)
    print("CONF-WEIGHTED ABLATION  (all 13 datasets, GCN)", flush=True)
    print(sep, flush=True)
    print(f"{'Dataset':<20} {'Fid-(A)':>12}  {'Fid-(C)':>12}  "
          f"{'Delta':>7}  {'J(A)':>7}  {'J(C)':>7}", flush=True)
    print("-" * 72, flush=True)
    for ds in DATASETS:
        fa = summary[ds]["A"]["fid_minus"]
        fc = summary[ds]["C"]["fid_minus"]
        ja = summary[ds]["A"]["jaccard"]
        jc = summary[ds]["C"]["jaccard"]
        delta = np.mean(fc) - np.mean(fa)
        print(f"{ds:<20} {np.mean(fa):.3f}±{np.std(fa):.3f}  "
              f"{np.mean(fc):.3f}±{np.std(fc):.3f}  "
              f"{delta:+.3f}  {ja:.3f}  {jc:.3f}", flush=True)

    # ── LaTeX ─────────────────────────────────────────────────────────────────
    def ds_tex(ds):
        return {
            "cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed",
            "coauthor-cs": "Coauthor-CS", "coauthor-physics": "Coauthor-Physics",
            "computers": "Computers", "photo": "Photo",
            "chameleon": "Chameleon", "squirrel": "Squirrel",
            "actor": "Actor",
            "wisconsin": "Wisconsin", "cornell": "Cornell", "texas": "Texas",
        }[ds]

    groups = [
        ("Citation",     ["cora", "citeseer", "pubmed"]),
        ("Co-authorship",["coauthor-cs", "coauthor-physics"]),
        ("Amazon",       ["computers", "photo"]),
        ("Wikipedia",    ["chameleon", "squirrel"]),
        ("WebKB",        ["wisconsin", "cornell", "texas"]),
        ("Actor",        ["actor"]),
    ]

    print("\n% --- LaTeX (conf-weighted full ablation) ---", flush=True)
    print(r"\begin{table}[h]", flush=True)
    print(r"\centering", flush=True)
    print(r"\caption{Confidence-weighted aggregation ablation across all 13 "
          r"datasets (GCN, mean\,$\pm$\,std, 5 seeds). "
          r"\textbf{A}: FPS\,+\,Mean. "
          r"\textbf{C}: FPS\,+\,Conf-Weighted. "
          r"$\Delta$: Fid$^-$(C)$-$Fid$^-$(A). "
          r"\textbf{Bold}: C $>$ A by $>$0.005.}", flush=True)
    print(r"\label{tab:ablation_cw_full}", flush=True)
    print(r"\small", flush=True)
    print(r"\begin{tabular}{l cc c cc}", flush=True)
    print(r"\toprule", flush=True)
    print(r"Dataset & Fid$^-$(A) & Fid$^-$(C) & $\Delta$ & $J$(A) & $J$(C) \\",
          flush=True)
    print(r"\midrule", flush=True)
    for grp_name, grp_ds in groups:
        print(r"\rowcolor{rowgray}\multicolumn{6}{l}{\textit{" +
              grp_name + r"}} \\", flush=True)
        for ds in grp_ds:
            fa = summary[ds]["A"]["fid_minus"]
            fc = summary[ds]["C"]["fid_minus"]
            ja = summary[ds]["A"]["jaccard"]
            jc = summary[ds]["C"]["jaccard"]
            delta  = np.mean(fc) - np.mean(fa)
            c_wins = delta > 0.005
            fc_str = (r"\textbf{" + f"{np.mean(fc):.3f}" + r"}"
                      if c_wins else f"{np.mean(fc):.3f}")
            jc_str = (r"\textbf{" + f"{jc:.3f}" + r"}"
                      if (jc - ja) > 0.005 else f"{jc:.3f}")
            print(f"{ds_tex(ds):<18} & {np.mean(fa):.3f} & {fc_str} & "
                  f"{delta:+.3f} & {ja:.3f} & {jc_str} \\\\", flush=True)
    print(r"\bottomrule", flush=True)
    print(r"\end{tabular}", flush=True)
    print(r"\end{table}", flush=True)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out = {ds: {lbl: {"fid_minus": summary[ds][lbl]["fid_minus"],
                       "jaccard":   summary[ds][lbl]["jaccard"]}
                for lbl, _, _ in CONDITIONS}
           for ds in DATASETS}
    path = os.path.join(PROJ, "results", "ablation_csfps_full.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {path}", flush=True)


# ═════════════════════════════════════════════════════════════════════════════
# LAUNCHER — splits runs and spawns one subprocess per GPU
# ═════════════════════════════════════════════════════════════════════════════

def _launcher_main(gpu_ids: list[int]) -> None:
    n_gpus = len(gpu_ids)

    # Build flat run list — interleave datasets so each GPU gets a mix
    all_runs = []
    for ds in DATASETS:
        for lbl, ex_method, agg_method in CONDITIONS:
            for seed in SEEDS:
                all_runs.append({
                    "dataset":   ds,
                    "cond":      lbl,
                    "ex_method": ex_method,
                    "agg_method": agg_method,
                    "seed":      seed,
                })
    # Round-robin assignment → interleaves datasets evenly across GPUs
    chunks = [[] for _ in range(n_gpus)]
    for i, run in enumerate(all_runs):
        chunks[i % n_gpus].append(run)

    print(f"[launcher] {len(all_runs)} total runs → {n_gpus} GPUs "
          f"({[len(c) for c in chunks]} runs each)", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="ablation_")
    chunk_paths   = [os.path.join(tmpdir, f"chunk_{i}.json")   for i in range(n_gpus)]
    partial_paths = [os.path.join(tmpdir, f"partial_{i}.json") for i in range(n_gpus)]
    log_paths     = [os.path.join(tmpdir, f"gpu_{i}.log")      for i in range(n_gpus)]

    for i, chunk in enumerate(chunks):
        with open(chunk_paths[i], "w") as f:
            json.dump(chunk, f)

    # Launch one subprocess per GPU
    procs = []
    for i, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            PYTHON, "-u", __file__,
            "--worker",
            "--runs",   chunk_paths[i],
            "--out",    partial_paths[i],
        ]
        log_f = open(log_paths[i], "w")
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((p, log_f, gpu_id))
        print(f"[launcher] GPU {gpu_id}: pid={p.pid}  log={log_paths[i]}", flush=True)

    print(f"[launcher] All workers launched. Waiting...", flush=True)
    start = time.time()

    # Monitor and wait
    while True:
        time.sleep(30)
        alive = [p for p, _, _ in procs if p.poll() is None]
        elapsed = (time.time() - start) / 60
        done_counts = []
        for i in range(n_gpus):
            if os.path.exists(log_paths[i]):
                with open(log_paths[i]) as lf:
                    lines = lf.readlines()
                worker_done = sum(1 for l in lines if "[worker pid=" in l and "/" in l)
                done_counts.append(worker_done)
            else:
                done_counts.append(0)
        print(f"[launcher] {elapsed:.1f}min elapsed | "
              f"{len(alive)}/{n_gpus} workers alive | "
              f"runs done per GPU: {done_counts}", flush=True)
        if not alive:
            break

    # Check for failures
    failed = [(i, p.returncode) for i, (p, _, _) in enumerate(procs)
              if p.returncode != 0]
    for _, lf, _ in procs:
        lf.close()

    if failed:
        print(f"[launcher] ERROR: workers {[i for i,_ in failed]} failed "
              f"(exit codes {[c for _,c in failed]})", flush=True)
        for i, _ in failed:
            print(f"\n--- GPU {i} log ---", flush=True)
            with open(log_paths[i]) as lf:
                print(lf.read(), flush=True)
        sys.exit(1)

    elapsed = (time.time() - start) / 60
    print(f"[launcher] All workers finished in {elapsed:.1f} min. Merging...",
          flush=True)

    _merge_and_report(partial_paths)


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    # Launcher args
    parser.add_argument("--n_gpus", type=int, default=4,
                        help="Number of GPUs to use (default: 4)")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs, e.g. '0,1,2,3' "
                             "(overrides --n_gpus)")
    # Worker args (internal)
    parser.add_argument("--worker", action="store_true",
                        help="Run in worker mode (internal use)")
    parser.add_argument("--runs", type=str, default=None,
                        help="[worker] path to chunk JSON")
    parser.add_argument("--out", type=str, default=None,
                        help="[worker] path to write partial results JSON")
    args = parser.parse_args()

    if args.worker:
        if not args.runs or not args.out:
            parser.error("--worker requires --runs and --out")
        _worker_main(args.runs, args.out)
    else:
        if args.gpus:
            gpu_ids = [int(g) for g in args.gpus.split(",")]
        else:
            gpu_ids = list(range(args.n_gpus))
        _launcher_main(gpu_ids)


if __name__ == "__main__":
    main()
