"""
Run LLM-based evaluation tiers for GRAFT.

Tiers:
  1  judge       -- LLM-as-judge scores (faithfulness / specificity / coherence)
  2  contrastive -- Contrastive rule generation (verbalises δ_c, not just µ_c)
  3  audit       -- Feature audit co-pilot (flags spurious/shortcut features)
  4  narrate     -- Consensus narrative (explains cross-architecture agreement)

Reads from existing results files; does NOT re-run the GNN pipeline.

Usage:
    python experiments/run_llm_evals.py --backend anthropic
    python experiments/run_llm_evals.py --backend gemini --tier 1,2
    python experiments/run_llm_evals.py --backend ollama --tier 3
    python experiments/run_llm_evals.py --backend gemini --tier 4 --datasets cora,citeseer
"""

import argparse
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "src"))

from data.feature_names import get_class_names
from evaluation.consensus import compute_consensus
from evaluation.contrastive import compute_contrastive_profiles
from evaluation.llm_judge import audit_features, judge_rules
from explainer.llm_rules import generate_contrastive_rules, narrate_consensus

EVAL_TARGETS = [
    ("cora",      "gcn",  0),
    ("citeseer",  "gcn",  0),
    ("pubmed",    "gcn",  0),
    ("photo",     "sage", 0),
    ("computers", "sage", 0),
]

RESULTS_ROOT = os.path.join(PROJ, "results")


# -------------------------------------------------------------------------
# I/O helpers
# -------------------------------------------------------------------------

def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _save(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  Saved → {path}")


def _rdir(dataset: str, model: str, seed: int) -> str:
    return os.path.join(RESULTS_ROOT, dataset, model, f"seed_{seed}")


# -------------------------------------------------------------------------
# Tier runners
# -------------------------------------------------------------------------

def _rules_from_eval_package(dataset: str, model: str) -> dict:
    """Extract rules from eval_package.json for dataset/model. Returns {int: rule_str}."""
    pkg_path = os.path.join(RESULTS_ROOT, "eval_package.json")
    if not os.path.exists(pkg_path):
        return {}
    package = _load(pkg_path)
    rules = {}
    for entry in package:
        if entry.get("dataset") == dataset and entry.get("arch") == model:
            rules[entry["class_idx"]] = entry["rule"]
    return rules


def run_tier1(dataset: str, model: str, seed: int, backend: str, llm_kwargs: dict) -> None:
    """Tier 1: LLM-as-judge scores for each NL rule."""
    rdir = _rdir(dataset, model, seed)
    rules_path = os.path.join(rdir, "rules.json")
    if os.path.exists(rules_path):
        rules = {int(k): v for k, v in _load(rules_path).items()}
    else:
        rules = _rules_from_eval_package(dataset, model)
        if not rules:
            print(f"  [T1] SKIP {dataset}/{model}/seed_{seed}: no rules.json or eval_package.json entry")
            return
        print(f"  [T1] Loaded {len(rules)} rules from eval_package.json")
    profiles = {int(k): v for k, v in _load(os.path.join(rdir, "feature_profiles.json")).items()}

    contrastive_path = os.path.join(rdir, "contrastive_profiles.json")
    contrastive = (
        {int(k): v for k, v in _load(contrastive_path).items()}
        if os.path.exists(contrastive_path) else None
    )

    class_names = get_class_names(dataset)
    scores = judge_rules(
        rules=rules,
        profiles=profiles,
        class_names=class_names,
        contrastive_profiles=contrastive,
        backend=backend,
        temperature=0.0,
        **llm_kwargs,
    )
    _save({str(k): v for k, v in scores.items()},
          os.path.join(rdir, "rule_scores.json"))


def run_tier2(dataset: str, model: str, seed: int, backend: str, llm_kwargs: dict) -> None:
    """Tier 2: Contrastive rule generation."""
    rdir = _rdir(dataset, model, seed)
    profiles_raw = _load(os.path.join(rdir, "feature_profiles.json"))
    profiles = {int(k): v for k, v in profiles_raw.items()}

    contrastive_path = os.path.join(rdir, "contrastive_profiles.json")
    if os.path.exists(contrastive_path):
        contrastive = {int(k): v for k, v in _load(contrastive_path).items()}
    else:
        print(f"  [T2] contrastive_profiles.json missing for {dataset}/{model}/seed_{seed} "
              "— computing on the fly ...")
        contrastive = compute_contrastive_profiles(profiles_raw, top_k=20)

    class_names = get_class_names(dataset)
    rules = generate_contrastive_rules(
        contrastive_profiles=contrastive,
        profiles=profiles,
        class_names=class_names,
        dataset=dataset,
        backend=backend,
        **llm_kwargs,
    )
    _save(rules, os.path.join(rdir, "rules_contrastive.json"))


def run_tier3(dataset: str, model: str, seed: int, backend: str, llm_kwargs: dict) -> None:
    """Tier 3: Feature audit co-pilot."""
    rdir = _rdir(dataset, model, seed)
    profiles = {int(k): v for k, v in _load(os.path.join(rdir, "feature_profiles.json")).items()}
    class_names = get_class_names(dataset)
    audit = audit_features(
        profiles=profiles,
        class_names=class_names,
        dataset=dataset,
        backend=backend,
        temperature=0.0,
        **llm_kwargs,
    )
    _save({str(k): v for k, v in audit.items()},
          os.path.join(rdir, "feature_audit.json"))


def run_tier4(dataset: str, model: str, seed: int, backend: str, llm_kwargs: dict) -> None:
    """Tier 4: Consensus narrative generation."""
    # compute_consensus() returns per_model_features; loading from file strips it
    consensus_result = compute_consensus(
        dataset=dataset,
        seed=seed,
        results_root=RESULTS_ROOT,
    )
    if not consensus_result:
        print(f"  [T4] SKIP {dataset}: no consensus data "
              "(need feature_profiles.json for all 4 architectures)")
        return

    class_names = get_class_names(dataset)
    narratives = narrate_consensus(
        consensus_result=consensus_result,
        class_names=class_names,
        dataset=dataset,
        backend=backend,
        **llm_kwargs,
    )
    out_dir = os.path.join(RESULTS_ROOT, dataset, "consensus", f"seed_{seed}")
    _save({str(k): v for k, v in narratives.items()},
          os.path.join(out_dir, "consensus_narratives.json"))


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

TIER_FNS = {1: run_tier1, 2: run_tier2, 3: run_tier3, 4: run_tier4}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run LLM evaluation tiers for GRAFT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--backend", default="anthropic",
        choices=["anthropic", "gemini", "groq", "ollama"],
        help="LLM backend to use.",
    )
    p.add_argument(
        "--tier", default="1,2,3,4",
        help="Comma-separated tier numbers to run (e.g. '1,2' or '3').",
    )
    p.add_argument(
        "--datasets", default=None,
        help="Comma-separated dataset names to restrict to (e.g. 'cora,citeseer'). "
             "Default: all 5 eval targets.",
    )
    p.add_argument(
        "--ollama_host", default="http://localhost:11434",
        help="Ollama server URL (only used with --backend ollama).",
    )
    p.add_argument(
        "--ollama_model", default="llama3",
        help="Ollama model name (only used with --backend ollama).",
    )
    p.add_argument(
        "--model_name", default=None,
        help="Override the default LLM model name for the chosen backend.",
    )
    args = p.parse_args()

    tiers = {int(t.strip()) for t in args.tier.split(",") if t.strip()}
    dataset_filter = (
        {d.strip() for d in args.datasets.split(",")} if args.datasets else None
    )

    llm_kwargs: dict = {
        "ollama_host": args.ollama_host,
        "ollama_model": args.ollama_model,
    }
    if args.model_name:
        llm_kwargs["model_name"] = args.model_name

    targets = [
        (ds, mdl, seed)
        for ds, mdl, seed in EVAL_TARGETS
        if dataset_filter is None or ds in dataset_filter
    ]

    for dataset, model, seed in targets:
        print(f"\n{'='*60}")
        print(f"  {dataset} / {model} / seed_{seed}")
        print(f"{'='*60}")
        for t in sorted(tiers):
            print(f"\n--- Tier {t} ---")
            try:
                TIER_FNS[t](dataset, model, seed, args.backend, llm_kwargs)
            except Exception as exc:
                print(f"  ERROR in Tier {t} for {dataset}/{model}/seed_{seed}: {exc}")

    print("\nDone.")


if __name__ == "__main__":
    main()
