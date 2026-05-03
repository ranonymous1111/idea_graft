# GRAFT — Global gRaph Attribute Feature aTtribution

**GRAFT** is a post-hoc global GNN explainer for node classification. Given a trained GNN, it produces class-level feature importance profiles and optionally verbalizes them as natural language rules.



## Method

GRAFT runs a 4-stage pipeline:

1. **Exemplar selection** — Farthest Point Sampling (FPS) or confidence-weighted CS-FPS picks diverse, class-representative nodes
2. **Attribution** — Integrated Gradients computed per exemplar
3. **Aggregation** — Mean |IG| scores aggregated into a class-level feature importance profile
4. **Verbalization** (optional) — LLM translates the profile into natural language rules

## Setup

```bash
conda activate graft-gnn
pip install -r requirements.txt
```

## Usage

Run the full pipeline:

```bash
python -u src/pipeline.py [options]
```

Run the 4-GPU parallel ablation:

```bash
python -u experiments/run_ablation_parallel.py --n_gpus 4
```

Generate NL rules for evaluation:

```bash
python -u experiments/generate_rules_eval.py
```

## Repository structure

```
src/
  explainer/
    exemplar.py       FPS + CS-FPS exemplar selection
    attribution.py    Integrated Gradients
    aggregation.py    Mean / conf-weighted aggregation
    llm_rules.py      LLM backends (anthropic / gemini / ollama)
  pipeline.py         Full pipeline CLI
  data/
    feature_names.py  Class names + vocabulary helpers
experiments/
  run_ablation_parallel.py   4-GPU parallel ablation launcher
  generate_rules_eval.py     NL rules generation
results/
  ablation_csfps_full.json   13-dataset conf-weighted ablation results
  eval_package.json          34 NL rules ready for human evaluation
  human_eval_template.csv    Pre-filled CSV for annotators
latex/
  main.tex                   Paper (NeurIPS 2026)
nl-rules.md                  Human evaluation protocol
```

## Key results

| Experiment | Result |
|---|---|
| Bias detection (11 pairs) | rank ≤ 3 in all 11; rank = 1 in 9/11 |
| Fidelity (Fid-) | up to 0.90 (Coauthor-CS/SAGE); J=1.00 (Squirrel/GIN) |
| Transfer (GRAFT-LR vs Freq-LR) | beats frequency baseline on 4/6 benchmarks |
| Conf-weighted ablation | improves Fid- by >0.005 on 9/13 datasets |

## Human evaluation

See `nl-rules.md` for the full protocol (~30 min for Cora + CiteSeer, 13 rules).
Cora and CiteSeer support all 4 evaluation dimensions; PubMed/Photo/Computers support Accuracy + Actionability only.

## Requirements

- Python 3.x, PyTorch 2.7, PyTorch Geometric ≥ 2.5
- Captum ≥ 0.7 (Integrated Gradients)
- anthropic ≥ 0.25 (LLM verbalization)
- 4× NVIDIA RTX 6000 Ada (48 GB) recommended for full ablation runs
