"""
LLM-based natural language rule generation for GRAFT.

Supports three backends:
  - 'anthropic' Anthropic Claude API (recommended)
                Get key at https://console.anthropic.com  →  ANTHROPIC_API_KEY
  - 'gemini'    Google Gemini API (FREE tier: 15 req/min, 1M tokens/month)
                Get key at https://aistudio.google.com/  →  GEMINI_API_KEY
  - 'ollama'    Local Ollama server (completely free, no account needed)
                Install: https://ollama.com  then: ollama pull llama3

Usage:
    rules = generate_rules(
        profiles,       # {class_idx: [(feature_name, score), ...]}
        class_names,    # {class_idx: "Neural Networks", ...}
        dataset="cora",
        backend="anthropic",
    )
"""

import os
import json
import time
from typing import Dict, List, Tuple


# -------------------------------------------------------------------------
# Prompt templates  (backend-agnostic)
# -------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are an expert in graph neural networks and scientific literature analysis. "
    "Your task is to generate concise, accurate natural language rules that describe "
    "what characterises a class of nodes in a citation network, based on the most "
    "discriminative input features identified by a GNN explainer."
)

_DATASET_CONTEXT = {
    "cora": (
        "The graph is a citation network (Cora) where nodes are research papers and "
        "edges are citations. Each paper is represented by a binary bag-of-words feature "
        "vector over a 1433-word vocabulary. The GNN classifies papers into 7 research topics."
    ),
    "citeseer": (
        "The graph is a citation network (CiteSeer) where nodes are research papers and "
        "edges are citations. Each paper is represented by a binary bag-of-words feature "
        "vector. The GNN classifies papers into 6 research areas."
    ),
}

_RULE_PROMPT = """\
{dataset_context}

Using Integrated Gradients, the following features (words) are the most important \
for classifying nodes into class "{class_name}":

{feature_list}

Generate a concise natural language rule (2-3 sentences) describing what characterises \
papers in the "{class_name}" class. Mention the key themes suggested by the top features. \
Write a global description of the class, not of a single paper.

Rule:"""

_REFINE_PROMPT = """\
Here is a natural language rule describing the "{class_name}" class:

"{current_rule}"

Review it against the top discriminative features:
{feature_list}

If it is already accurate and complete, return it unchanged. \
Otherwise, improve it to better reflect the features (2-3 sentences).

Refined rule:"""

# -------------------------------------------------------------------------
# Tier 2 — Contrastive prompting
# -------------------------------------------------------------------------

_CONTRASTIVE_RULE_PROMPT = """\
{dataset_context}

You are explaining what makes class "{class_name}" UNIQUE compared to all other classes.

TOP CONTRASTIVE FEATURES for "{class_name}" \
(δ = importance for this class minus max importance for any other class):
{contrastive_features}

FOR CONTEXT — top features for the other classes:
{other_classes_block}

Generate a concise natural language rule (2-3 sentences) that explains what is \
DISTINCTIVE about "{class_name}" relative to the other classes. Focus on what makes \
this class different, not just what it contains. Do not list feature names verbatim.

Rule:"""

# -------------------------------------------------------------------------
# Tier 4 — Consensus narration
# -------------------------------------------------------------------------

_CONSENSUS_NARRATIVE_PROMPT = """\
{dataset_context}

You are explaining cross-architecture consensus for class "{class_name}".

CONSENSUS SCORE: {consensus_score:.3f}  \
({consensus_k} / {top_k} features agreed by >= {min_agree}/{n_models} architectures)

FEATURES AGREED BY >= {min_agree} ARCHITECTURES:
{consensus_features}

PER-ARCHITECTURE FEATURE LISTS:
{per_model_block}

Write 2-3 sentences explaining:
1. Why do the architectures agree on the consensus features?
2. If any architecture has unique features, why might that be?

Write in plain English for a researcher. Do not list feature names verbatim.

Narrative:"""


def _format_features(top_features: List[Tuple[str, float]], n: int = 15) -> str:
    return "\n".join(
        f"  {i+1}. {name} (importance: {score:.4f})"
        for i, (name, score) in enumerate(top_features[:n])
    )


def _format_other_classes_block(
    profiles: Dict[int, List[Tuple[str, float]]],
    class_names: Dict[int, str],
    focus_cls: int,
    top_k: int = 5,
) -> str:
    """Format top features for all classes except focus_cls (context for contrastive prompt)."""
    lines = []
    for cls, feats in sorted(profiles.items()):
        if cls == focus_cls:
            continue
        name = class_names.get(cls, f"class_{cls}")
        feat_str = ", ".join(f"{f}({s:.4f})" for f, s in feats[:top_k])
        lines.append(f'  Class "{name}": {feat_str}')
    return "\n".join(lines)


def _format_per_model_block(
    per_model_features: Dict[str, List[str]],
    consensus_set: set,
    top_k: int = 10,
) -> str:
    """Format per-architecture feature lists showing shared vs unique features."""
    lines = []
    for model, feats in sorted(per_model_features.items()):
        unique = [f for f in feats[:top_k] if f not in consensus_set]
        shared = [f for f in feats[:top_k] if f in consensus_set]
        lines.append(
            f"  {model.upper()}: shared={len(shared)}, "
            f"unique=[{', '.join(unique[:5])}]"
        )
    return "\n".join(lines)


# -------------------------------------------------------------------------
# Backend: Google Gemini  (free tier)
# -------------------------------------------------------------------------

def _gemini_call(prompt: str, model_name: str, temperature: float, api_key: str,
                 max_tokens: int = 256) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    # Retry up to 3 times on rate-limit (429 / ResourceExhausted)
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return response.text.strip()
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = ("429" in msg or "RESOURCE_EXHAUSTED" in msg
                             or "ResourceExhausted" in type(exc).__name__)
            # limit: 0 means zero quota allocated — retrying won't help
            is_zero_quota = "limit: 0" in msg or '"limit": 0' in msg
            if is_rate_limit and is_zero_quota:
                raise RuntimeError(
                    "Gemini free tier quota is 0 for this account/project. "
                    "This won't resolve with retries. Options:\n"
                    "  1. Enable billing at console.cloud.google.com\n"
                    "  2. Try a personal Gmail account at aistudio.google.com\n"
                    "  3. Use Ollama:  --llm_backend ollama"
                ) from exc
            if attempt < 2 and is_rate_limit:
                wait = 60 * (attempt + 1)
                print(f"  [gemini] Rate limited — waiting {wait}s before retry "
                      f"(attempt {attempt + 1}/3) ...")
                time.sleep(wait)
            else:
                raise


# -------------------------------------------------------------------------
# Backend: Groq  (free tier: 14,400 req/day, no credit card)
#                Get key at https://console.groq.com  →  GROQ_API_KEY
# -------------------------------------------------------------------------

def _groq_call(prompt: str, model_name: str, temperature: float, api_key: str,
               max_tokens: int = 256) -> str:
    from groq import Groq
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# -------------------------------------------------------------------------
# Backend: Ollama  (local, completely free)
# -------------------------------------------------------------------------

def _ollama_call(prompt: str, model_name: str, temperature: float, host: str) -> str:
    import urllib.request
    payload = json.dumps({
        "model": model_name,
        "prompt": f"{_SYSTEM_PROMPT}\n\n{prompt}",
        "stream": False,
        "options": {"temperature": temperature},
        "think": False,
    }).encode()
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        result = json.loads(r.read())
    return result["response"].strip()


# -------------------------------------------------------------------------
# Backend: Anthropic Claude  (paid)
# -------------------------------------------------------------------------

def _anthropic_call(prompt: str, model_name: str, temperature: float, api_key: str,
                    max_tokens: int = 256) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


# -------------------------------------------------------------------------
# Backend dispatch
# -------------------------------------------------------------------------

def _call_llm(prompt: str, backend: str, cfg: dict) -> str:
    max_tokens = cfg.get("max_tokens", 256)
    if backend == "gemini":
        return _gemini_call(prompt, cfg["model"], cfg["temperature"], cfg["api_key"],
                            max_tokens=max_tokens)
    elif backend == "groq":
        return _groq_call(prompt, cfg["model"], cfg["temperature"], cfg["api_key"],
                          max_tokens=max_tokens)
    elif backend == "ollama":
        return _ollama_call(prompt, cfg["model"], cfg["temperature"], cfg["host"])
    elif backend == "anthropic":
        return _anthropic_call(prompt, cfg["model"], cfg["temperature"], cfg["api_key"],
                               max_tokens=max_tokens)
    else:
        raise ValueError(f"Unknown backend: {backend!r}. Use 'gemini', 'groq', 'ollama', or 'anthropic'.")


# -------------------------------------------------------------------------
# Config resolution (shared by all public functions)
# -------------------------------------------------------------------------

def _resolve_cfg(
    backend: str,
    temperature: float,
    model_name: str = None,
    api_key: str = None,
    ollama_host: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:9b",
) -> dict:
    """Resolve backend configuration dict from keyword arguments."""
    if backend == "groq":
        resolved_key = api_key or os.environ.get("GROQ_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "Groq API key not found.\n"
                "  1. Get a FREE key at https://console.groq.com\n"
                "  2. Set it:  export GROQ_API_KEY=your_key_here"
            )
        try:
            from groq import Groq  # noqa
        except ImportError:
            raise ImportError("groq not installed. Run:  pip install groq")
        return {
            "model": model_name or "llama-3.1-8b-instant",
            "temperature": temperature,
            "api_key": resolved_key,
        }
    elif backend == "gemini":
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "Gemini API key not found.\n"
                "  1. Get a FREE key at https://aistudio.google.com/\n"
                "  2. Set it:  export GEMINI_API_KEY=your_key_here"
            )
        try:
            from google import genai  # noqa
        except ImportError:
            raise ImportError(
                "google-genai not installed. Run:\n"
                "  pip install google-genai"
            )
        return {
            "model": model_name or "gemini-2.0-flash",
            "temperature": temperature,
            "api_key": resolved_key,
        }
    elif backend == "ollama":
        cfg = {
            "model": model_name or ollama_model,
            "temperature": temperature,
            "host": ollama_host,
        }
        print(f"[llm_rules] Using Ollama ({cfg['model']}) at {ollama_host}")
        return cfg
    elif backend == "anthropic":
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY."
            )
        try:
            import anthropic  # noqa
        except ImportError:
            raise ImportError("anthropic not installed. Run:  pip install anthropic")
        return {
            "model": model_name or "claude-sonnet-4-6",
            "temperature": temperature,
            "api_key": resolved_key,
        }
    else:
        raise ValueError(f"Unknown backend: {backend!r}. Use 'gemini', 'ollama', or 'anthropic'.")


# -------------------------------------------------------------------------
# Single-class rule generation with optional self-refinement
# -------------------------------------------------------------------------

def _generate_single_rule(
    class_name: str,
    top_features: List[Tuple[str, float]],
    dataset: str,
    backend: str,
    cfg: dict,
    n_refine: int = 1,
) -> str:
    context = _DATASET_CONTEXT.get(dataset.lower(), "")
    feat_str = _format_features(top_features)

    # Phase 1: initial rule
    prompt = _RULE_PROMPT.format(
        dataset_context=context,
        class_name=class_name,
        feature_list=feat_str,
    )
    rule = _call_llm(prompt, backend, cfg)

    # Phase 2: self-refinement passes
    for _ in range(n_refine):
        refine = _REFINE_PROMPT.format(
            class_name=class_name,
            current_rule=rule,
            feature_list=feat_str,
        )
        rule = _call_llm(refine, backend, cfg)

    return rule


# -------------------------------------------------------------------------
# Public API — Tier 1 (plain rules)
# -------------------------------------------------------------------------

def generate_rules(
    profiles: Dict[int, List[Tuple[str, float]]],
    class_names: Dict[int, str],
    dataset: str = "cora",
    backend: str = "anthropic",
    model_name: str = None,
    n_refine: int = 1,
    temperature: float = 0.2,
    api_key: str = None,
    ollama_host: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:9b",
) -> Dict[int, str]:
    """
    Generate one natural language rule per class.

    Args:
        profiles:      {class_idx: [(feature_name, score), ...]}
        class_names:   {class_idx: class_name_str}
        dataset:       "cora" or "citeseer"
        backend:       'gemini' | 'ollama' | 'anthropic'
        model_name:    override default model for the chosen backend
        n_refine:      self-refinement passes (0 = no refinement)
        temperature:   LLM sampling temperature
        api_key:       API key (for gemini/anthropic; falls back to env vars)
        ollama_host:   Ollama server URL (default: http://localhost:11434)
        ollama_model:  Ollama model name (default: llama3)

    Returns:
        {class_idx: rule_string}

    Environment variables:
        GEMINI_API_KEY       for backend='gemini'
        ANTHROPIC_API_KEY    for backend='anthropic'
    """
    cfg = _resolve_cfg(backend, temperature, model_name, api_key, ollama_host, ollama_model)

    rules = {}
    for cls, top_features in profiles.items():
        class_name = class_names.get(cls, f"class_{cls}")
        print(f"  [{backend}] Generating rule for class {cls} [{class_name}] ...")
        rule = _generate_single_rule(
            class_name=class_name,
            top_features=top_features,
            dataset=dataset,
            backend=backend,
            cfg=cfg,
            n_refine=n_refine,
        )
        rules[cls] = rule
        print(f"    → {rule[:100]}...")

    return rules


# -------------------------------------------------------------------------
# Public API — Tier 2 (contrastive rules)
# -------------------------------------------------------------------------

def generate_contrastive_rules(
    contrastive_profiles: Dict[int, List[Tuple[str, float]]],
    profiles: Dict[int, List[Tuple[str, float]]],
    class_names: Dict[int, str],
    dataset: str = "cora",
    backend: str = "anthropic",
    model_name: str = None,
    n_refine: int = 0,
    temperature: float = 0.2,
    api_key: str = None,
    ollama_host: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:9b",
    top_k: int = 15,
    top_k_context: int = 5,
) -> Dict[int, str]:
    """
    Generate contrastive natural language rules — each rule explains what is
    *unique* to a class (verbalising δ_c) rather than just what it contains.

    Args:
        contrastive_profiles: {class_idx: [(feat_name, delta_score), ...]}
                               from compute_contrastive_profiles()
        profiles:             {class_idx: [(feat_name, score), ...]}
                               plain mean-IG profiles (for other-class context)
        class_names:          {class_idx: class_name_str}
        dataset:              dataset name for context
        backend:              'gemini' | 'ollama' | 'anthropic'
        model_name:           override default model
        n_refine:             self-refinement passes (default 0 — contrastive
                              prompt is already information-rich)
        temperature:          LLM sampling temperature
        api_key:              API key (falls back to env vars)
        ollama_host:          Ollama server URL
        ollama_model:         Ollama model name
        top_k:                number of contrastive features to show for focus class
        top_k_context:        number of plain features to show for each rival class

    Returns:
        {class_idx: contrastive_rule_string}
    """
    cfg = _resolve_cfg(backend, temperature, model_name, api_key, ollama_host, ollama_model)
    context = _DATASET_CONTEXT.get(dataset.lower(), "")

    rules = {}
    for cls, contrastive_feats in contrastive_profiles.items():
        class_name = class_names.get(cls, f"class_{cls}")
        print(f"  [{backend}] Generating contrastive rule for class {cls} [{class_name}] ...")

        contrastive_feat_str = _format_features(contrastive_feats, n=top_k)
        other_block = _format_other_classes_block(
            profiles, class_names, focus_cls=cls, top_k=top_k_context
        )

        prompt = _CONTRASTIVE_RULE_PROMPT.format(
            dataset_context=context,
            class_name=class_name,
            contrastive_features=contrastive_feat_str,
            other_classes_block=other_block,
        )
        rule = _call_llm(prompt, backend, cfg)

        # Optional self-refinement using the existing _REFINE_PROMPT
        for _ in range(n_refine):
            refine = _REFINE_PROMPT.format(
                class_name=class_name,
                current_rule=rule,
                feature_list=contrastive_feat_str,
            )
            rule = _call_llm(refine, backend, cfg)

        rules[cls] = rule
        print(f"    → {rule[:100]}...")

    return rules


# -------------------------------------------------------------------------
# Public API — Tier 4 (consensus narration)
# -------------------------------------------------------------------------

def narrate_consensus(
    consensus_result: Dict[int, Dict],
    class_names: Dict[int, str],
    dataset: str = "cora",
    backend: str = "anthropic",
    model_name: str = None,
    temperature: float = 0.2,
    api_key: str = None,
    ollama_host: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:9b",
    top_k_display: int = 10,
) -> Dict[int, Dict]:
    """
    Generate LLM narratives explaining cross-architecture consensus patterns.

    Args:
        consensus_result: output of compute_consensus() — must include
                          per_model_features (call compute_consensus() directly,
                          not load from consensus_profiles.json which strips it)
        class_names:      {class_idx: class_name_str}
        dataset:          dataset name for context
        backend:          'gemini' | 'ollama' | 'anthropic'
        model_name:       override default model
        temperature:      LLM sampling temperature
        api_key:          API key (falls back to env vars)
        ollama_host:      Ollama server URL
        ollama_model:     Ollama model name
        top_k_display:    max features to show per architecture in prompt

    Returns:
        {class_idx: {"narrative": str, "consensus_score": float}}
    """
    cfg = _resolve_cfg(backend, temperature, model_name, api_key, ollama_host, ollama_model)
    context = _DATASET_CONTEXT.get(dataset.lower(), "")

    narratives = {}
    for cls, data in consensus_result.items():
        class_name = class_names.get(cls, f"class_{cls}")
        consensus_score = data.get("consensus_score", 0.0)
        consensus_k = data.get("consensus_k", 0)
        n_models = data.get("n_models", 4)
        min_agree = data.get("min_agree", 3)
        consensus_feats = data.get("consensus_features", [])
        per_model_features = data.get("per_model_features", {})

        # Top-K used to compute consensus_score (infer from consensus_score and consensus_k)
        # consensus_score = consensus_k / top_k  →  top_k = consensus_k / consensus_score
        if consensus_score > 0:
            top_k = round(consensus_k / consensus_score)
        else:
            top_k = 20  # fallback

        print(f"  [{backend}] Narrating consensus for class {cls} [{class_name}] "
              f"(score={consensus_score:.3f}) ...")

        consensus_feat_str = "\n".join(
            f"  {i+1}. {name} (agreed by {count}/{n_models} architectures)"
            for i, (name, count) in enumerate(consensus_feats[:top_k_display])
        )
        if not consensus_feat_str:
            consensus_feat_str = "  (no features agreed by the minimum threshold)"

        consensus_set = {name for name, _ in consensus_feats}
        per_model_block = _format_per_model_block(per_model_features, consensus_set,
                                                   top_k=top_k_display)

        prompt = _CONSENSUS_NARRATIVE_PROMPT.format(
            dataset_context=context,
            class_name=class_name,
            consensus_score=consensus_score,
            consensus_k=consensus_k,
            top_k=top_k,
            min_agree=min_agree,
            n_models=n_models,
            consensus_features=consensus_feat_str,
            per_model_block=per_model_block,
        )
        narrative = _call_llm(prompt, backend, cfg)
        narratives[cls] = {
            "narrative": narrative,
            "consensus_score": consensus_score,
        }
        print(f"    → {narrative[:100]}...")

    return narratives
