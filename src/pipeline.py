"""
FeaXemplar — end-to-end pipeline.

Stages (run with --stage <name>):
  train      Train GNN and save checkpoint.
  exemplar   Select exemplar nodes per class (coverage maximization).
  attribution  Compute Integrated Gradients for each exemplar.
  aggregate  Aggregate attributions into class-level feature profiles.
  rules      Call LLM to generate natural-language rules from profiles.
  eval       Evaluate fidelity of the feature rules.

Example (full run):
  python src/pipeline.py --dataset cora --model gcn --stage all

Example (multi-dataset, multi-model):
  python src/pipeline.py --dataset chameleon --model gat --stage all
  python src/pipeline.py --dataset wisconsin --model gin --stage all

Supported datasets: cora, citeseer, pubmed,
                    computers, photo, coauthor-cs, coauthor-physics,
                    actor, chameleon, squirrel, wisconsin, cornell, texas
Supported models:   gcn, gat, sage, gin
"""

import argparse
import json
import os
import random
import sys
import numpy as np
import torch

# Make src/ importable
sys.path.insert(0, os.path.dirname(__file__))


def _set_seed(seed: int):
    """Fix all RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from data.datasets import load_dataset, ALL_DATASETS
from data.feature_names import get_vocabulary, get_class_names
from explainer.exemplar import select_exemplars, coverage_fraction
from explainer.attribution import compute_ig_attributions, compute_grad_times_input
from explainer.aggregation import build_class_profiles, aggregate_class_importance


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def _results_dir(dataset: str, results_root: str, model: str = "gcn",
                 seed: int = 0) -> str:
    d = os.path.join(results_root, dataset, model, f"seed_{seed}")
    os.makedirs(d, exist_ok=True)
    return d


def _save_json(obj, path: str):
    with open(path, "w") as fp:
        json.dump(obj, fp, indent=2)
    print(f"  Saved → {path}")


def _load_json(path: str):
    with open(path) as fp:
        return json.load(fp)


def _load_rules_from_eval_package(
    dataset: str, model: str, results_root: str
) -> dict:
    """
    Fallback: extract rules from results/eval_package.json for a given dataset/model.
    Returns {class_idx_str: rule_str} or empty dict if not found.
    """
    pkg_path = os.path.join(results_root, "eval_package.json")
    if not os.path.exists(pkg_path):
        return {}
    with open(pkg_path) as f:
        package = json.load(f)
    rules = {}
    for entry in package:
        if entry.get("dataset") == dataset and entry.get("arch") == model:
            cls = str(entry["class_idx"])
            rules[cls] = entry["rule"]
    return rules


# -------------------------------------------------------------------------
# Stage: train
# -------------------------------------------------------------------------

def stage_train(args):
    print(f"\n=== STAGE: train  [{args.dataset}/{args.model}] ===")
    load_dataset(args.dataset, data_root=args.data_root,
                 model_type=args.model, force_retrain=args.force_retrain,
                 device=args.device, seed=args.seed)
    print("Done.")


# -------------------------------------------------------------------------
# Stage: exemplar
# -------------------------------------------------------------------------

def _get_confidence_scores(model, data, device: str = "cpu") -> np.ndarray:
    """Return per-node softmax probability of the predicted class [N]."""
    import torch
    model = model.to(device).eval()
    with torch.no_grad():
        out, _ = model(data.x.to(device), data.edge_index.to(device))
        probs = torch.exp(out).cpu().numpy()   # log_softmax → softmax  [N, C]
    model.cpu()
    pred = probs.argmax(axis=1)
    return probs[np.arange(len(pred)), pred]   # confidence of predicted class [N]


def stage_exemplar(args):
    print(f"\n=== STAGE: exemplar  [{args.dataset}/{args.model}] ===")
    data, model, gnn_pred, node_emb = load_dataset(args.dataset, data_root=args.data_root,
                                                    model_type=args.model, device=args.device, seed=args.seed)

    # Compute confidence scores (needed for cs_fps; harmless otherwise)
    conf_scores = None
    if args.exemplar_method == "cs_fps":
        conf_scores = _get_confidence_scores(model, data, device=args.device)
        print(f"  Confidence scores: mean={conf_scores.mean():.3f}  "
              f"median={np.median(conf_scores):.3f}  min={conf_scores.min():.3f}")

    num_classes = int(data.y.max().item()) + 1
    exemplars = select_exemplars(
        node_embeddings=node_emb,
        gnn_pred=gnn_pred,
        num_classes=num_classes,
        target_size=args.k_exemplars,
        method=args.exemplar_method,
        knn_k=args.knn_k,
        confidence_scores=conf_scores,
    )

    cov = coverage_fraction(exemplars, node_emb, k=args.knn_k)
    print(f"  Coverage fraction: {cov:.3f}")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    path = os.path.join(rdir, "exemplars.json")
    _save_json({str(k): v for k, v in exemplars.items()}, path)


# -------------------------------------------------------------------------
# Stage: attribution
# -------------------------------------------------------------------------

def stage_attribution(args):
    print(f"\n=== STAGE: attribution  [{args.dataset}/{args.model}] ===")
    data, model, gnn_pred, node_emb = load_dataset(args.dataset, data_root=args.data_root,
                                                    model_type=args.model, device=args.device, seed=args.seed)

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    exemplars_path = os.path.join(rdir, "exemplars.json")
    if not os.path.exists(exemplars_path):
        raise FileNotFoundError(f"Run --stage exemplar first. Missing: {exemplars_path}")

    exemplars_raw = _load_json(exemplars_path)
    all_exemplar_indices = [idx for v in exemplars_raw.values() for idx in v]
    print(f"  Computing IG for {len(all_exemplar_indices)} exemplars …")

    if args.attribution_method == "ig":
        attr = compute_ig_attributions(
            model=model,
            data=data,
            exemplar_indices=all_exemplar_indices,
            n_steps=args.n_steps,
            device=args.device,
        )
    elif args.attribution_method == "grad_input":
        attr = compute_grad_times_input(
            model=model,
            data=data,
            exemplar_indices=all_exemplar_indices,
            device=args.device,
        )
    else:
        raise ValueError(f"Unknown attribution method: {args.attribution_method}")

    # Serialise: node_idx (str) -> list of floats
    attr_serial = {str(k): v.tolist() for k, v in attr.items()}
    _save_json(attr_serial, os.path.join(rdir, "attributions.json"))


# -------------------------------------------------------------------------
# Stage: aggregate
# -------------------------------------------------------------------------

def stage_aggregate(args):
    print(f"\n=== STAGE: aggregate  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    exemplars_raw = _load_json(os.path.join(rdir, "exemplars.json"))
    attr_raw = _load_json(os.path.join(rdir, "attributions.json"))

    exemplars = {int(k): v for k, v in exemplars_raw.items()}
    attributions = {int(k): np.array(v) for k, v in attr_raw.items()}
    vocabulary = get_vocabulary(args.dataset, data_root=args.data_root)
    class_names = get_class_names(args.dataset)

    # Confidence scores for conf_weighted aggregation
    conf_scores_dict = None
    if args.aggregation_method == "conf_weighted":
        data, model, gnn_pred, _ = load_dataset(
            args.dataset, data_root=args.data_root,
            model_type=args.model, device=args.device, seed=args.seed,
        )
        conf_arr = _get_confidence_scores(model, data, device=args.device)
        conf_scores_dict = {i: float(conf_arr[i]) for i in range(len(conf_arr))}

    profiles = build_class_profiles(
        attributions=attributions,
        exemplars_per_class=exemplars,
        vocabulary=vocabulary,
        k=args.top_k,
        method=args.aggregation_method,
        confidence_scores=conf_scores_dict,
    )

    # Pretty-print
    for cls, feats in profiles.items():
        name = class_names.get(cls, f"class_{cls}")
        top_str = ", ".join(f"{w}({s:.3f})" for w, s in feats[:5])
        print(f"  Class {cls} [{name}]: {top_str} ...")

    # Save: class_idx (str) -> [(feature_name, score), ...]
    profiles_serial = {
        str(cls): [[name, score] for name, score in feats]
        for cls, feats in profiles.items()
    }
    _save_json(profiles_serial, os.path.join(rdir, "feature_profiles.json"))


# -------------------------------------------------------------------------
# Stage: rules  (LLM)
# -------------------------------------------------------------------------

def stage_rules(args):
    print(f"\n=== STAGE: rules  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    class_names = get_class_names(args.dataset)

    # Lazy import so the rest of the pipeline works without anthropic
    try:
        from explainer.llm_rules import generate_rules
    except ImportError as e:
        print(f"  [rules] anthropic package not installed: {e}")
        print("  Run: pip install anthropic")
        return

    rules = generate_rules(
        profiles={int(k): v for k, v in profiles_raw.items()},
        class_names=class_names,
        dataset=args.dataset,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
    )

    _save_json(rules, os.path.join(rdir, "rules.json"))

    print("\n  Generated rules:")
    for cls, rule in rules.items():
        name = class_names.get(int(cls), f"class_{cls}")
        print(f"  [{name}] {rule}\n")


# -------------------------------------------------------------------------
# Stage: judge  (Tier 1 — LLM-as-judge)
# -------------------------------------------------------------------------

def stage_judge(args):
    """Score each NL rule on faithfulness, specificity, and coherence using an LLM judge."""
    print(f"\n=== STAGE: judge  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    rules_path = os.path.join(rdir, "rules.json")
    if os.path.exists(rules_path):
        rules_raw = _load_json(rules_path)
    else:
        rules_raw = _load_rules_from_eval_package(
            args.dataset, args.model, args.results_root
        )
        if not rules_raw:
            print("  [judge] No rules found. Run --stage rules first, or ensure "
                  "results/eval_package.json contains rules for this dataset/model.")
            return
        print(f"  [judge] rules.json not found — loaded {len(rules_raw)} rules "
              "from eval_package.json")
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    contrastive_path = os.path.join(rdir, "contrastive_profiles.json")
    contrastive_raw = _load_json(contrastive_path) if os.path.exists(contrastive_path) else None
    class_names = get_class_names(args.dataset)

    try:
        from evaluation.llm_judge import judge_rules
    except ImportError as e:
        print(f"  [judge] import error: {e}"); return

    scores = judge_rules(
        rules={int(k): v for k, v in rules_raw.items()},
        profiles={int(k): v for k, v in profiles_raw.items()},
        class_names=class_names,
        contrastive_profiles={int(k): v for k, v in contrastive_raw.items()} if contrastive_raw else None,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        temperature=0.0,
    )
    _save_json({str(k): v for k, v in scores.items()}, os.path.join(rdir, "rule_scores.json"))


# -------------------------------------------------------------------------
# Stage: judge_contrastive  (Tier 1 applied to Tier 2 output — the comparison)
# -------------------------------------------------------------------------

def stage_judge_contrastive(args):
    """Score contrastive rules (rules_contrastive.json) with the same judge as stage_judge.

    Saves rule_scores_contrastive.json alongside rule_scores.json so the two
    can be compared directly to show that δ_c rules score higher on Specificity.
    """
    print(f"\n=== STAGE: judge_contrastive  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    contrastive_rules_path = os.path.join(rdir, "rules_contrastive.json")
    if not os.path.exists(contrastive_rules_path):
        print("  [judge_contrastive] rules_contrastive.json not found. "
              "Run --stage contrastive_rules first.")
        return

    rules_raw = _load_json(contrastive_rules_path)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    contrastive_path = os.path.join(rdir, "contrastive_profiles.json")
    contrastive_raw = _load_json(contrastive_path) if os.path.exists(contrastive_path) else None
    class_names = get_class_names(args.dataset)

    try:
        from evaluation.llm_judge import judge_rules
    except ImportError as e:
        print(f"  [judge_contrastive] import error: {e}"); return

    scores = judge_rules(
        rules={int(k): v for k, v in rules_raw.items()},
        profiles={int(k): v for k, v in profiles_raw.items()},
        class_names=class_names,
        contrastive_profiles={int(k): v for k, v in contrastive_raw.items()} if contrastive_raw else None,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        temperature=0.0,
    )
    out_path = os.path.join(rdir, "rule_scores_contrastive.json")
    _save_json({str(k): v for k, v in scores.items()}, out_path)

    # Print side-by-side summary if plain scores exist
    plain_path = os.path.join(rdir, "rule_scores.json")
    if os.path.exists(plain_path):
        plain = _load_json(plain_path)
        print("\n  --- Plain (µ_c) vs Contrastive (δ_c) ---")
        print(f"  {'Class':<28} {'F':>2} {'S':>2} {'C':>2}  |  {'F':>2} {'S':>2} {'C':>2}")
        print(f"  {'':28} {'plain':>8}      |  {'contrastive':>11}")
        dims = ("faithfulness", "specificity", "coherence")
        for k, cv in sorted(scores.items()):
            name = class_names.get(k, f"class_{k}")
            pv = plain.get(str(k), {})
            p_scores = " ".join(f"{pv.get(d, '-'):>2}" for d in dims)
            c_scores = " ".join(f"{cv.get(d, '-'):>2}" for d in dims)
            print(f"  {name:<28} {p_scores}  |  {c_scores}")
        # means
        def _mean(d, key):
            vals = [d[k].get(key, 0) for k in d if isinstance(d[k].get(key), int)]
            return sum(vals) / len(vals) if vals else 0
        print(f"  {'Mean':<28} "
              f"{_mean(plain,'faithfulness'):>4.2f} {_mean(plain,'specificity'):>4.2f} {_mean(plain,'coherence'):>4.2f}  |  "
              f"{_mean(scores,'faithfulness'):>4.2f} {_mean(scores,'specificity'):>4.2f} {_mean(scores,'coherence'):>4.2f}")


# -------------------------------------------------------------------------
# Stage: contrastive_rules  (Tier 2 — contrastive prompting)
# -------------------------------------------------------------------------

def stage_contrastive_rules(args):
    """Generate NL rules from contrastive profiles (verbalises δ_c, not just µ_c)."""
    print(f"\n=== STAGE: contrastive_rules  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    contrastive_path = os.path.join(rdir, "contrastive_profiles.json")
    if not os.path.exists(contrastive_path):
        print("  [contrastive_rules] contrastive_profiles.json not found. "
              "Run --stage contrastive first.")
        return

    contrastive_raw = _load_json(contrastive_path)
    class_names = get_class_names(args.dataset)

    try:
        from explainer.llm_rules import generate_contrastive_rules
    except ImportError as e:
        print(f"  [contrastive_rules] import error: {e}"); return

    rules = generate_contrastive_rules(
        contrastive_profiles={int(k): v for k, v in contrastive_raw.items()},
        profiles={int(k): v for k, v in profiles_raw.items()},
        class_names=class_names,
        dataset=args.dataset,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
    )
    _save_json(rules, os.path.join(rdir, "rules_contrastive.json"))

    print("\n  Generated contrastive rules:")
    for cls, rule in rules.items():
        name = class_names.get(int(cls), f"class_{cls}")
        print(f"  [{name}] {rule}\n")


# -------------------------------------------------------------------------
# Stage: audit  (Tier 3 — audit co-pilot)
# -------------------------------------------------------------------------

def stage_audit(args):
    """Flag features with no semantic link to the class label (shortcut/artifact detection)."""
    print(f"\n=== STAGE: audit  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    class_names = get_class_names(args.dataset)

    try:
        from evaluation.llm_judge import audit_features
    except ImportError as e:
        print(f"  [audit] import error: {e}"); return

    audit = audit_features(
        profiles={int(k): v for k, v in profiles_raw.items()},
        class_names=class_names,
        dataset=args.dataset,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        temperature=0.0,
    )
    _save_json({str(k): v for k, v in audit.items()}, os.path.join(rdir, "feature_audit.json"))


# -------------------------------------------------------------------------
# Stage: narrate  (Tier 4 — consensus narration)
# -------------------------------------------------------------------------

def stage_narrate(args):
    """Generate LLM narratives explaining cross-architecture consensus patterns."""
    print(f"\n=== STAGE: narrate  [{args.dataset}/{args.model}] ===")

    class_names = get_class_names(args.dataset)

    try:
        from evaluation.consensus import compute_consensus
        from explainer.llm_rules import narrate_consensus
    except ImportError as e:
        print(f"  [narrate] import error: {e}"); return

    # Call compute_consensus() directly — the serialised consensus_profiles.json
    # strips per_model_features which narrate_consensus() needs.
    consensus_result = compute_consensus(
        dataset=args.dataset,
        seed=args.seed,
        results_root=args.results_root,
    )
    if not consensus_result:
        print("  [narrate] No consensus data found. Ensure feature_profiles.json exists "
              "for all 4 architectures.")
        return

    narratives = narrate_consensus(
        consensus_result=consensus_result,
        class_names=class_names,
        dataset=args.dataset,
        backend=args.llm_backend,
        model_name=args.llm_model if args.llm_model != "claude-sonnet-4-6" else None,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
    )

    out_dir = os.path.join(args.results_root, args.dataset, "consensus", f"seed_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    _save_json({str(k): v for k, v in narratives.items()},
               os.path.join(out_dir, "consensus_narratives.json"))


# -------------------------------------------------------------------------
# Stage: eval
# -------------------------------------------------------------------------

def stage_eval(args):
    print(f"\n=== STAGE: eval  [{args.dataset}/{args.model}] ===")

    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))

    try:
        from evaluation.fidelity import compute_fidelity
    except ImportError as e:
        print(f"  [eval] Could not import evaluation module: {e}")
        return

    data, model, gnn_pred, _ = load_dataset(args.dataset, data_root=args.data_root,
                                                    model_type=args.model, device=args.device, seed=args.seed)
    profiles = {int(k): [(name, score) for name, score in v]
                for k, v in profiles_raw.items()}

    results = compute_fidelity(model=model, data=data, profiles=profiles, top_k=args.top_k, device=args.device)

    print("\n  Fidelity results:")
    for cls, scores in results.items():
        print(f"  Class {cls}: Fidelity+ = {scores['fidelity_plus']:.4f}  "
              f"Fidelity- = {scores['fidelity_minus']:.4f}")

    _save_json({str(k): v for k, v in results.items()},
               os.path.join(rdir, "fidelity.json"))


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

def stage_contrastive(args):
    """Compute contrastive class profiles from existing feature_profiles.json."""
    print(f"\n=== STAGE: contrastive  [{args.dataset}/{args.model}] ===")
    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    profiles_raw = _load_json(os.path.join(rdir, "feature_profiles.json"))
    try:
        from evaluation.contrastive import compute_contrastive_profiles
    except ImportError as e:
        print(f"  [contrastive] import error: {e}"); return
    contrastive = compute_contrastive_profiles(profiles_raw, top_k=args.top_k)
    _save_json(
        {str(cls): [[n, s] for n, s in feats] for cls, feats in contrastive.items()},
        os.path.join(rdir, "contrastive_profiles.json"),
    )


def stage_baseline(args):
    """Compute frequency and random baseline profiles."""
    print(f"\n=== STAGE: baseline  [{args.dataset}/{args.model}] ===")
    try:
        from evaluation.baselines import frequency_baseline, random_baseline
    except ImportError as e:
        print(f"  [baseline] import error: {e}"); return
    from data.feature_names import get_vocabulary
    data, _, _, _ = load_dataset(
        args.dataset, data_root=args.data_root,
        model_type=args.model, device="cpu", seed=args.seed,
    )
    vocabulary = get_vocabulary(args.dataset, data_root=args.data_root)
    rdir = _results_dir(args.dataset, args.results_root, args.model, args.seed)
    freq = frequency_baseline(data, top_k=args.top_k, vocabulary=vocabulary)
    _save_json(
        {str(cls): [[n, s] for n, s in feats] for cls, feats in freq.items()},
        os.path.join(rdir, "baseline_profiles_frequency.json"),
    )
    rand = random_baseline(data, top_k=args.top_k, vocabulary=vocabulary, seed=args.seed)
    _save_json(
        {str(cls): [[n, s] for n, s in feats] for cls, feats in rand.items()},
        os.path.join(rdir, "baseline_profiles_random.json"),
    )


def stage_transfer(args):
    """Run transfer classifier experiment."""
    print(f"\n=== STAGE: transfer  [{args.dataset}/{args.model}] ===")
    try:
        from evaluation.transfer_classifier import run_transfer_analysis
    except ImportError as e:
        print(f"  [transfer] import error: {e}"); return
    run_transfer_analysis(
        datasets=[args.dataset],
        models=[args.model],
        seeds=[args.seed],
        top_k=args.top_k,
        data_root=args.data_root,
        results_root=args.results_root,
    )


STAGES = {
    "train": stage_train,
    "exemplar": stage_exemplar,
    "attribution": stage_attribution,
    "aggregate": stage_aggregate,
    "rules": stage_rules,
    "eval": stage_eval,
    "contrastive": stage_contrastive,
    "baseline": stage_baseline,
    "transfer": stage_transfer,
    "judge":             stage_judge,
    "judge_contrastive": stage_judge_contrastive,
    "contrastive_rules": stage_contrastive_rules,
    "audit":             stage_audit,
    "narrate":           stage_narrate,
}

STAGE_ORDER = ["train", "exemplar", "attribution", "aggregate", "rules", "eval"]


def parse_args():
    p = argparse.ArgumentParser(description="FeaXemplar pipeline")
    p.add_argument("-d", "--dataset", type=str, default="cora",
                   choices=ALL_DATASETS,
                   help="Dataset name.")
    p.add_argument("-m", "--model", type=str, default="gcn",
                   choices=["gcn", "gat", "sage", "gin"],
                   help="GNN architecture.")
    p.add_argument("-s", "--stage", type=str, default="all",
                   choices=list(STAGES) + ["all"],
                   help="Pipeline stage to run (or 'all' for the full pipeline). "
                        "Extra stages: contrastive, baseline, transfer.")

    # Reproducibility
    p.add_argument("--seed", type=int, default=0,
                   help="Global RNG seed (controls GNN init, data splits). "
                        "Run with seeds 0-4 and report mean±std.")

    # Data / model
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--results_root", type=str, default="results")
    p.add_argument("--force_retrain", action="store_true")
    p.add_argument("--device", type=str, default="cpu")

    # Exemplar selection
    p.add_argument("--k_exemplars", type=int, default=10,
                   help="Max exemplars per class.")
    p.add_argument("--knn_k", type=int, default=5,
                   help="k for reverse-KNN in coverage maximization.")
    p.add_argument("--exemplar_method", type=str, default="fps",
                   choices=["fps", "cs_fps", "coverage"],
                   help="Exemplar selection method: fps (default), cs_fps "
                        "(confidence-stratified), or coverage.")

    # Attribution
    p.add_argument("--attribution_method", type=str, default="ig",
                   choices=["ig", "grad_input"],
                   help="Feature attribution method.")
    p.add_argument("--n_steps", type=int, default=50,
                   help="Integration steps for Integrated Gradients.")

    # Aggregation
    p.add_argument("--top_k", type=int, default=20,
                   help="Top-k features to select per class.")
    p.add_argument("--aggregation_method", type=str, default="mean",
                   choices=["mean", "median", "max", "conf_weighted"])

    # LLM
    p.add_argument("--llm_backend", type=str, default="ollama",
                   choices=["gemini", "groq", "ollama", "anthropic"],
                   help="LLM backend: ollama (local), gemini (free), or anthropic (paid).")
    p.add_argument("--llm_model", type=str, default=None,
                   help="Override model name for the chosen backend.")
    p.add_argument("--ollama_host", type=str, default="http://localhost:11434",
                   help="Ollama server URL (only used with --llm_backend ollama).")
    p.add_argument("--ollama_model", type=str, default="qwen3.5:9b",
                   help="Ollama model name (only used with --llm_backend ollama).")

    return p.parse_args()


def main():
    args = parse_args()
    _set_seed(args.seed)
    print(f"[pipeline] seed={args.seed}  dataset={args.dataset}  model={args.model}")

    if args.stage == "all":
        for stage_name in STAGE_ORDER:
            STAGES[stage_name](args)
    else:
        STAGES[args.stage](args)


if __name__ == "__main__":
    main()
