"""
Utility to map dataset feature indices to human-readable names,
and dataset class indices to class name strings.

Supported datasets: cora, citeseer, pubmed, computers, photo,
                    coauthor-cs, coauthor-physics,
                    actor, chameleon, squirrel,
                    wisconsin, cornell, texas
"""

import os
import json


# =========================================================================
# Class name registries
# =========================================================================

CORA_CLASS_NAMES = {
    0: "Theory",
    1: "Reinforcement Learning",
    2: "Genetic Algorithms",
    3: "Neural Networks",
    4: "Probabilistic Methods",
    5: "Case Based",
    6: "Rule Learning",
}

CITESEER_CLASS_NAMES = {
    0: "Agents",
    1: "AI",
    2: "DB",
    3: "IR",
    4: "ML",
    5: "HCI",
}

PUBMED_CLASS_NAMES = {
    0: "Experimental Diabetes",
    1: "Type 1 Diabetes",
    2: "Type 2 Diabetes",
}

# Amazon product categories — ordering follows PyG's Amazon dataset
COMPUTERS_CLASS_NAMES = {
    0: "Desktops",
    1: "Data Storage",
    2: "Laptops",
    3: "Monitors",
    4: "Computer Components",
    5: "Video Projectors",
    6: "Routers",
    7: "Tablets",
    8: "Networking Products",
    9: "Webcams",
}

PHOTO_CLASS_NAMES = {
    0: "Digital Cameras",
    1: "Lenses",
    2: "Tripods & Supports",
    3: "Flashes",
    4: "Bags & Cases",
    5: "Lighting & Studio",
    6: "Darkroom",
    7: "Film Photography",
}

# Coauthor CS — 15 research areas (ordering matches PyG dataset)
COAUTHOR_CS_CLASS_NAMES = {i: f"CS Research Area {i}" for i in range(15)}

COAUTHOR_PHYSICS_CLASS_NAMES = {i: f"Physics Research Area {i}" for i in range(5)}

# Actor co-occurrence Wikipedia (Geom-GCN dataset)
ACTOR_CLASS_NAMES = {
    0: "Actor Type 0",
    1: "Actor Type 1",
    2: "Actor Type 2",
    3: "Actor Type 3",
    4: "Actor Type 4",
}

# Wikipedia page networks — 5 traffic-level classes
WIKIPEDIA_CLASS_NAMES = {
    0: "Traffic Level 0",
    1: "Traffic Level 1",
    2: "Traffic Level 2",
    3: "Traffic Level 3",
    4: "Traffic Level 4",
}

# WebKB webpage categories
WEBKB_CLASS_NAMES = {
    0: "Student",
    1: "Project",
    2: "Course",
    3: "Staff",
    4: "Faculty",
}

_CLASS_REGISTRY = {
    "cora":             CORA_CLASS_NAMES,
    "citeseer":         CITESEER_CLASS_NAMES,
    "pubmed":           PUBMED_CLASS_NAMES,
    "computers":        COMPUTERS_CLASS_NAMES,
    "photo":            PHOTO_CLASS_NAMES,
    "coauthor-cs":      COAUTHOR_CS_CLASS_NAMES,
    "coauthor-physics": COAUTHOR_PHYSICS_CLASS_NAMES,
    "actor":            ACTOR_CLASS_NAMES,
    "chameleon":        WIKIPEDIA_CLASS_NAMES,
    "squirrel":         WIKIPEDIA_CLASS_NAMES,
    "wisconsin":        WEBKB_CLASS_NAMES,
    "cornell":          WEBKB_CLASS_NAMES,
    "texas":            WEBKB_CLASS_NAMES,
}


def get_class_names(dataset: str) -> dict:
    """Return dict {class_idx: class_name_str} for the given dataset."""
    key = dataset.lower()
    if key not in _CLASS_REGISTRY:
        raise ValueError(f"No class names for '{dataset}'. "
                         f"Supported: {list(_CLASS_REGISTRY)}")
    return _CLASS_REGISTRY[key]


# =========================================================================
# Vocabulary (feature index → name) helpers
# =========================================================================

def _vocab_cache_path(dataset: str, data_root: str) -> str:
    # Normalise compound names to a filesystem-safe dir
    dir_map = {
        "cora":             "Cora",
        "citeseer":         "Citeseer",
        "pubmed":           "Pubmed",
        "computers":        "Computers",
        "photo":            "Photo",
        "coauthor-cs":      "Coauthor-CS",
        "coauthor-physics": "Coauthor-Physics",
        "actor":            "Actor",
        "chameleon":        "Chameleon",
        "squirrel":         "Squirrel",
        "wisconsin":        "Wisconsin",
        "cornell":          "Cornell",
        "texas":            "Texas",
    }
    d = dir_map.get(dataset, dataset.capitalize())
    return os.path.join(data_root, d, "raw", "vocab.json")


def _build_generic_vocab(cache_path: str, n_features: int,
                         prefix: str = "feat") -> dict:
    """Fallback: integer-indexed feature names."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    vocab = {i: f"{prefix}_{i}" for i in range(n_features)}
    with open(cache_path, "w") as fp:
        json.dump({str(k): v for k, v in vocab.items()}, fp)
    return vocab


def _build_cora_vocab(cache_path: str, data_root: str) -> dict:
    """
    Cora 1433-word vocabulary.
    Priority:
      1. User-placed file at {data_root}/Cora/raw/cora_words.txt (1433 words, one per line)
      2. Generic 'word_{i}' labels.
    """
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    user_vocab = os.path.join(os.path.dirname(cache_path), "cora_words.txt")
    if os.path.exists(user_vocab):
        with open(user_vocab) as f:
            words = [line.strip() for line in f if line.strip()]
        if len(words) == 1433:
            print(f"[feature_names] Loaded Cora vocabulary from {user_vocab}")
            vocab = {i: w for i, w in enumerate(words)}
            with open(cache_path, "w") as fp:
                json.dump({str(k): v for k, v in vocab.items()}, fp)
            return vocab
        print(f"[feature_names] {user_vocab} has {len(words)} words (expected 1433). Ignoring.")

    print("[feature_names] No Cora word list found. Using 'word_{i}' labels.")
    print(f"[feature_names] Place a 1433-line vocab file at:\n  {user_vocab}")
    return _build_generic_vocab(cache_path, 1433, "word")


# Feature dimension lookup (used when cache doesn't exist yet)
_FEATURE_DIMS = {
    "cora":             1433,
    "citeseer":         3703,
    "pubmed":           500,
    "computers":        767,
    "photo":            745,
    "coauthor-cs":      6805,
    "coauthor-physics": 8415,
    "actor":            931,
    "chameleon":        2325,
    "squirrel":         2089,
    "wisconsin":        1703,
    "cornell":          1703,
    "texas":            1703,
}

# Feature name prefix per dataset
_FEAT_PREFIX = {
    "cora":             "word",
    "citeseer":         "word",
    "pubmed":           "tfidf",
    "computers":        "word",
    "photo":            "word",
    "coauthor-cs":      "word",
    "coauthor-physics": "word",
    "actor":            "word",
    "chameleon":        "feat",
    "squirrel":         "feat",
    "wisconsin":        "word",
    "cornell":          "word",
    "texas":            "word",
}


def get_vocabulary(dataset: str, data_root: str = "data") -> dict:
    """
    Return {feature_index (int): feature_name (str)} for a dataset.

    Args:
        dataset:   one of ALL_DATASETS
        data_root: root directory where PyG datasets are stored

    Returns:
        dict {int: str}
    """
    dataset = dataset.lower()
    cache_path = _vocab_cache_path(dataset, data_root)

    if os.path.exists(cache_path):
        with open(cache_path) as fp:
            raw = json.load(fp)
        return {int(k): v for k, v in raw.items()}

    if dataset == "cora":
        return _build_cora_vocab(cache_path, data_root)

    n = _FEATURE_DIMS.get(dataset)
    if n is None:
        raise ValueError(f"Unknown dataset: '{dataset}'. "
                         f"Supported: {list(_FEATURE_DIMS)}")

    prefix = _FEAT_PREFIX.get(dataset, "feat")
    return _build_generic_vocab(cache_path, n, prefix)
