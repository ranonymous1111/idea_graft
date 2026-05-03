"""
Generate NL rules for human evaluation study.

Runs Stage 4 (LLM rule generation) for:
  - Cora/GCN/seed_0        (7 classes, CS-paper BoW)
  - CiteSeer/GCN/seed_0    (6 classes, CS-paper BoW)
  - PubMed/GCN/seed_0      (3 classes, biomedical TF-IDF)
  - Photo/SAGE/seed_0      (8 classes, Amazon product reviews)
  - Computers/SAGE/seed_0  (10 classes, Amazon product reviews)

Saves per-dataset rules.json into results/{dataset}/{model}/seed_0/rules.json
Also produces eval_package.json with all rules + feature profiles bundled
for the human evaluation study.

Usage:
    python experiments/generate_rules_eval.py
    python experiments/generate_rules_eval.py --backend gemini
    python experiments/generate_rules_eval.py --backend ollama
"""

import sys
import os
import json
import argparse

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "src"))

from data.feature_names import get_class_names
from explainer.llm_rules import generate_rules

EVAL_TARGETS = [
    ("cora",      "gcn",  0),
    ("citeseer",  "gcn",  0),
    ("pubmed",    "gcn",  0),
    ("photo",     "sage", 0),
    ("computers", "sage", 0),
]

RESULTS_ROOT = os.path.join(PROJ, "results")


def load_profiles(dataset, model, seed):
    path = os.path.join(RESULTS_ROOT, dataset, model, f"seed_{seed}",
                        "feature_profiles.json")
    with open(path) as f:
        raw = json.load(f)
    return {int(k): [(name, score) for name, score in v]
            for k, v in raw.items()}


def save_rules(rules, dataset, model, seed):
    out_dir = os.path.join(RESULTS_ROOT, dataset, model, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "rules.json")
    with open(path, "w") as f:
        json.dump(rules, f, indent=2)
    print(f"  Saved → {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="anthropic",
                        choices=["anthropic", "gemini", "ollama"])
    parser.add_argument("--top_k", type=int, default=15)
    args = parser.parse_args()

    eval_package = []

    for dataset, model, seed in EVAL_TARGETS:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}  Model: {model}  Seed: {seed}")
        print(f"{'='*60}")

        profiles = load_profiles(dataset, model, seed)
        class_names = get_class_names(dataset)

        # Truncate profiles to top_k for the LLM
        profiles_topk = {cls: feats[:args.top_k]
                         for cls, feats in profiles.items()}

        rules = generate_rules(
            profiles=profiles_topk,
            class_names=class_names,
            dataset=dataset,
            backend=args.backend,
        )

        save_rules(rules, dataset, model, seed)

        # Print rules
        for cls_str, rule in rules.items():
            cls = int(cls_str)
            name = class_names.get(cls, f"class_{cls}")
            print(f"\n  [{name}]\n  {rule}")

        # Build eval package entry
        for cls_str, rule in rules.items():
            cls = int(cls_str)
            class_name = class_names.get(cls, f"class_{cls}")
            top5 = [(name, round(score, 4))
                    for name, score in profiles.get(cls, [])[:5]]
            eval_package.append({
                "id":         f"{dataset}__{model}__cls{cls}",
                "dataset":    dataset,
                "model":      model,
                "seed":       seed,
                "class_idx":  cls,
                "class_name": class_name,
                "top5_features": top5,
                "rule":       rule,
            })

    # Save eval package
    pkg_path = os.path.join(PROJ, "results", "eval_package.json")
    with open(pkg_path, "w") as f:
        json.dump(eval_package, f, indent=2)
    print(f"\n\nEval package ({len(eval_package)} items) → {pkg_path}")

    # Print summary table
    print("\n\n=== EVAL PACKAGE SUMMARY ===")
    print(f"{'ID':<40} {'Class':<25} {'Rule (first 80 chars)'}")
    print("-"*120)
    for item in eval_package:
        rule_short = item["rule"][:80].replace("\n", " ") + "..."
        print(f"{item['id']:<40} {item['class_name']:<25} {rule_short}")


if __name__ == "__main__":
    main()
