#!/usr/bin/env python3
"""
GRAFT — parallel experiment runner.

Runs all (dataset × model) combinations across multiple GPUs.
Experiments never stop the queue on failure; each gets its own log file.

Usage:
    # 1 job per GPU (default) — safe for large datasets
    python experiments/run_all.py

    # 2 jobs per GPU simultaneously — good for small datasets
    python experiments/run_all.py --jobs-per-gpu 2

    # Run only specific datasets / models
    python experiments/run_all.py --datasets cora,citeseer,pubmed --models gcn,gat

    # Skip LLM rules (faster, for ablation/fidelity only)
    python experiments/run_all.py --stage train,exemplar,attribution,aggregate

    # Use specific GPUs only
    python experiments/run_all.py --gpus 0,1

    # Dry-run: print commands without executing
    python experiments/run_all.py --dry-run

Total experiments: 13 datasets × 4 models = 52
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime

# -------------------------------------------------------------------------
# Experiment matrix
# -------------------------------------------------------------------------

ALL_DATASETS = [
    # Homophilic — citation networks (BoW features → interpretable NL rules)
    "cora", "citeseer", "pubmed",
    # Homophilic — product / co-authorship
    "computers", "photo", "coauthor-cs", "coauthor-physics",
    # Heterophilic
    "actor", "chameleon", "squirrel", "wisconsin", "cornell", "texas",
]

ALL_MODELS = ["gcn", "gat", "sage", "gin"]

# Stages ordered for a complete run
STAGE_ORDER = ["train", "exemplar", "attribution", "aggregate", "rules", "eval"]

# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

# Resolve project root (this file lives in experiments/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(PROJECT_ROOT, "experiments", "logs")


def _log_path(dataset: str, model: str, seed: int) -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(LOG_DIR, f"{dataset}_{model}_seed{seed}_{ts}.log")


def _build_cmd(dataset: str, model: str, gpu_id: int, args) -> list:
    """Build the subprocess command for one experiment."""
    cmd = [
        sys.executable, "-m", "conda", "run", "--no-capture-output",
        "-n", args.conda_env,
        sys.executable,
        os.path.join(PROJECT_ROOT, "src", "pipeline.py"),
        "--dataset",  dataset,
        "--model",    model,
        "--device",   f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu",
        "--data_root",    os.path.join(PROJECT_ROOT, "data"),
        "--results_root", os.path.join(PROJECT_ROOT, "results"),
    ]

    # Stage handling: run stages sequentially inside one process
    if len(args.stages) == len(STAGE_ORDER):
        cmd += ["--stage", "all"]
    else:
        # We'll append stage flag once and pass a single stage per subprocess call
        # (handled in run_experiment by looping stages)
        cmd += ["--stage", "all"]   # overridden in run_experiment

    # LLM args (only relevant for 'rules' stage)
    cmd += ["--llm_backend", args.llm_backend]
    if args.llm_model:
        cmd += ["--llm_model", args.llm_model]

    return cmd


def run_experiment(dataset: str, model: str, seed: int, gpu_id: int, args) -> tuple:
    """
    Run one (dataset, model, seed) experiment, stage by stage.
    Returns (success: bool, stages_failed: list, log_path: str).
    """
    log = _log_path(dataset, model, seed)
    env = os.environ.copy()
    if gpu_id >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    stages_failed = []

    with open(log, "w") as flog:
        flog.write(f"=== {dataset}/{model}  seed={seed}  GPU={gpu_id} ===\n")
        flog.write(f"Started: {datetime.now()}\n\n")
        flog.flush()

        for stage in args.stages:
            if stage == "rules" and args.llm_backend == "gemini":
                if "GEMINI_API_KEY" not in env:
                    flog.write(f"[SKIP] rules — GEMINI_API_KEY not set\n")
                    continue

            stage_cmd = [
                "conda", "run", "--no-capture-output", "-n", args.conda_env,
                "python", os.path.join(PROJECT_ROOT, "src", "pipeline.py"),
                "--dataset",      dataset,
                "--model",        model,
                "--seed",         str(seed),
                "--device",       "cuda" if gpu_id >= 0 else "cpu",
                "--data_root",    os.path.join(PROJECT_ROOT, "data"),
                "--results_root", os.path.join(PROJECT_ROOT, "results"),
                "--stage",        stage,
                "--llm_backend",  args.llm_backend,
            ]
            if args.llm_model:
                stage_cmd += ["--llm_model", args.llm_model]

            flog.write(f"\n--- Stage: {stage} ---\n")
            flog.write(f"CMD: {' '.join(stage_cmd)}\n\n")
            flog.flush()

            try:
                rc = subprocess.call(stage_cmd, stdout=flog, stderr=flog, env=env)
            except Exception as e:
                flog.write(f"[ERROR] subprocess raised: {e}\n")
                rc = -1

            if rc != 0:
                stages_failed.append(stage)
                flog.write(f"\n[FAILED] Stage '{stage}' exit code {rc}. "
                           f"Continuing with next stage.\n")
            else:
                flog.write(f"\n[OK] Stage '{stage}'\n")
            flog.flush()

        flog.write(f"\nFinished: {datetime.now()}\n")
        if stages_failed:
            flog.write(f"Failed stages: {stages_failed}\n")

    return len(stages_failed) == 0, stages_failed, log


# -------------------------------------------------------------------------
# Worker
# -------------------------------------------------------------------------

def worker(job_queue: queue.Queue, results: list, results_lock: threading.Lock,
           gpu_id: int, args):
    while True:
        try:
            dataset, model, seed = job_queue.get_nowait()
        except queue.Empty:
            return

        tag = f"{dataset}/{model}/seed{seed}"
        print(f"[GPU {gpu_id:>2}] ▶ {tag}", flush=True)

        if args.dry_run:
            print(f"[GPU {gpu_id:>2}]   DRY-RUN: would run {tag}", flush=True)
            with results_lock:
                results.append((dataset, model, seed, gpu_id, "DRY-RUN", None))
            job_queue.task_done()
            continue

        ok, failed_stages, log = run_experiment(dataset, model, seed, gpu_id, args)

        status = "OK" if ok else f"PARTIAL ({','.join(failed_stages)} failed)"
        print(f"[GPU {gpu_id:>2}] {'✓' if ok else '✗'} {tag}  → {status}  log={os.path.relpath(log)}",
              flush=True)

        with results_lock:
            results.append((dataset, model, seed, gpu_id, status, log))

        job_queue.task_done()


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="GRAFT parallel experiment runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--datasets", type=str, default=None,
                   help="Comma-separated subset of datasets. Default: all 13.")
    p.add_argument("--models", type=str, default=None,
                   help="Comma-separated subset of models. Default: gcn,gat,sage,gin.")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4",
                   help="Comma-separated random seeds for mean±std reporting.")
    p.add_argument("--stages", type=str,
                   default="train,exemplar,attribution,aggregate,rules",
                   help="Comma-separated pipeline stages to run.")
    p.add_argument("--gpus", type=str, default="0,1,2,3",
                   help="Comma-separated GPU IDs. Use -1 for CPU-only.")
    p.add_argument("--jobs-per-gpu", type=int, default=1,
                   help="Concurrent jobs per GPU (1–4). Higher = more parallelism.")
    p.add_argument("--conda-env", type=str, default="graft-gnn",
                   help="Conda environment name.")
    p.add_argument("--llm-backend", type=str, default="gemini",
                   choices=["gemini", "ollama", "anthropic"],
                   help="LLM backend for the rules stage.")
    p.add_argument("--llm-model", type=str, default=None,
                   help="Override LLM model name.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print jobs without executing.")
    return p.parse_args()


def main():
    args = parse_args()

    # Normalise attribute names (argparse uses _ for - in dest)
    args.conda_env  = args.conda_env
    args.llm_backend = args.llm_backend
    args.llm_model  = args.llm_model

    datasets = args.datasets.split(",") if args.datasets else ALL_DATASETS
    models   = args.models.split(",")   if args.models   else ALL_MODELS
    seeds    = [int(s) for s in args.seeds.split(",")]
    args.stages = [s.strip() for s in args.stages.split(",")]

    gpu_ids = [int(g) for g in args.gpus.split(",")]
    n_slots = len(gpu_ids) * args.jobs_per_gpu

    # (dataset, model, seed) triples
    experiments = [(d, m, s) for d in datasets for m in models for s in seeds]

    print(f"\n{'='*60}")
    print(f"  GRAFT Experiment Runner")
    print(f"{'='*60}")
    print(f"  Datasets  : {datasets}")
    print(f"  Models    : {models}")
    print(f"  Seeds     : {seeds}")
    print(f"  Stages    : {args.stages}")
    print(f"  GPUs      : {gpu_ids}  ({args.jobs_per_gpu} job/GPU)")
    print(f"  Slots     : {n_slots} parallel")
    print(f"  Experiments: {len(experiments)}  ({len(datasets)}d × {len(models)}m × {len(seeds)}s, ~{len(experiments)//n_slots + 1} rounds)")
    print(f"  LLM       : {args.llm_backend}")
    if args.dry_run:
        print(f"  *** DRY RUN — no commands will execute ***")
    print(f"  Logs      : {os.path.relpath(LOG_DIR)}/")
    print(f"{'='*60}\n")

    # Check GEMINI_API_KEY if needed
    if "rules" in args.stages and args.llm_backend == "gemini":
        if "GEMINI_API_KEY" not in os.environ:
            print("[WARNING] GEMINI_API_KEY not set — rules stage will be skipped.")
            print("          Set it with:  export GEMINI_API_KEY=AIza...\n")

    # Build job queue
    job_q = queue.Queue()
    for exp in experiments:
        job_q.put(exp)

    results = []
    results_lock = threading.Lock()

    # Launch worker threads: one per GPU slot
    threads = []
    for gpu_id in gpu_ids:
        for _ in range(args.jobs_per_gpu):
            t = threading.Thread(
                target=worker,
                args=(job_q, results, results_lock, gpu_id, args),
                daemon=True,
            )
            threads.append(t)
            t.start()

    # Wait for all jobs
    for t in threads:
        t.join()

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  RESULTS SUMMARY")
    print(f"{'='*60}")
    ok      = [r for r in results if r[4] in ("OK", "DRY-RUN")]
    partial = [r for r in results if r[4] not in ("OK", "DRY-RUN")]

    print(f"  Total     : {len(results)}")
    print(f"  Succeeded : {len(ok)}")
    print(f"  Partial   : {len(partial)}")

    if partial:
        print("\n  Failed / Partial experiments:")
        for r in partial:
            logpath = os.path.relpath(r[5]) if r[5] else "—"
            print(f"    {r[0]}/{r[1]}/seed{r[2]}  GPU={r[3]}  → {r[4]}")
            print(f"      log: {logpath}")

    print(f"\n  Logs saved to: {os.path.relpath(LOG_DIR)}/")
    print(f"{'='*60}\n")

    sys.exit(0 if not partial else 1)


if __name__ == "__main__":
    main()
