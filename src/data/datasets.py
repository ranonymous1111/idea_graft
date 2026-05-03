"""
Dataset loaders for FeaXemplar.

Each loader returns the 4-tuple expected by the exemplar selection and
attribution pipeline:

    (data, model, gnn_pred, node_embeddings)

where
    data            : torch_geometric.data.Data  (on CPU)
    model           : trained nn.Module           (on CPU, eval mode)
    gnn_pred        : np.ndarray  [N]  argmax class predictions
    node_embeddings : np.ndarray  [N, d]  penultimate-layer embeddings

Supported datasets
------------------
Homophilic (citation / co-purchase / co-authorship):
  cora, citeseer, pubmed          — Planetoid splits
  computers, photo                — Amazon product networks
  coauthor-cs, coauthor-physics   — Coauthor networks

Heterophilic:
  actor                           — Actor co-occurrence (Wikipedia)
  chameleon, squirrel             — Wikipedia page networks
  wisconsin, cornell, texas       — WebKB webpage networks
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import (
    Planetoid, Amazon, Coauthor, Actor,
    WikipediaNetwork, WebKB,
)

# Make src/ importable for get_model
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gnn import get_model, _GnnX_GCN, _GnnX_CiteseerGCN


# -------------------------------------------------------------------------
# Split helpers
# -------------------------------------------------------------------------

def _fix_multisplit_masks(data, split_idx: int = 0):
    """For datasets with 10 random splits (shape [N, 10]), select one."""
    for attr in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, attr, None)
        if mask is not None and mask.dim() == 2:
            setattr(data, attr, mask[:, split_idx])
    return data


def _make_random_splits(data, train_per_class: int = 20,
                        val_ratio: float = 0.1, seed: int = 0):
    """
    Create train/val/test masks for datasets without built-in splits.
    Training: train_per_class nodes per class.
    Val:      val_ratio * remaining nodes.
    Test:     the rest.
    """
    num_nodes = data.num_nodes
    num_classes = int(data.y.max().item()) + 1
    g = torch.Generator().manual_seed(seed)

    train_idx = []
    for c in range(num_classes):
        class_nodes = (data.y == c).nonzero(as_tuple=True)[0]
        perm = torch.randperm(class_nodes.size(0), generator=g)
        train_idx.append(class_nodes[perm[:train_per_class]])
    train_idx = torch.cat(train_idx)

    all_idx = torch.arange(num_nodes)
    is_train = torch.zeros(num_nodes, dtype=torch.bool)
    is_train[train_idx] = True
    remaining = all_idx[~is_train]

    perm = torch.randperm(remaining.size(0), generator=g)
    n_val = int(val_ratio * num_nodes)
    val_idx = remaining[perm[:n_val]]
    test_idx = remaining[perm[n_val:]]

    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
    data.train_mask[train_idx] = True
    data.val_mask[val_idx]     = True
    data.test_mask[test_idx]   = True
    return data


# -------------------------------------------------------------------------
# Training helper
# -------------------------------------------------------------------------

def _train(model, data, epochs: int = 200, lr: float = 0.01,
           weight_decay: float = 5e-4, device: str = "cpu"):
    dev = torch.device(device)
    model = model.to(dev)
    x           = data.x.to(dev)
    edge_index  = data.edge_index.to(dev)
    y           = data.y.to(dev)
    train_mask  = data.train_mask.to(dev)
    val_mask    = data.val_mask.to(dev)
    test_mask   = data.test_mask.to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_acc, best_state = 0.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out, _ = model(x, edge_index)
        loss = F.nll_loss(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                out, _ = model(x, edge_index)
            val_acc = (out.argmax(-1)[val_mask] == y[val_mask]).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if epoch % 50 == 0:
                print(f"  Epoch {epoch:3d}  val_acc={val_acc:.4f}  best={best_val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        out, _ = model(x, edge_index)
    test_acc = (out.argmax(-1)[test_mask] == y[test_mask]).float().mean().item()
    print(f"  Test accuracy: {test_acc*100:.2f}%")
    return model.cpu()


# -------------------------------------------------------------------------
# Inference helper
# -------------------------------------------------------------------------

@torch.no_grad()
def _inference(model, data, device: str = "cpu"):
    dev = torch.device(device)
    model = model.to(dev).eval()
    out, node_embeddings = model(data.x.to(dev), data.edge_index.to(dev))
    gnn_pred = out.argmax(dim=-1).cpu().numpy()
    node_embeddings = node_embeddings.cpu().numpy()
    model.cpu()
    return gnn_pred, node_embeddings


# -------------------------------------------------------------------------
# Checkpoint helpers
# -------------------------------------------------------------------------

def _ckpt_path(data_root: str, dataset_dir: str, model_type: str,
               seed: int = 0) -> str:
    return os.path.join(data_root, dataset_dir, f"model_{model_type}_seed{seed}.pt")


def _load_or_train(model, ckpt_path: str, data, label: str,
                   force_retrain: bool, epochs: int, lr: float,
                   weight_decay: float = 5e-4, device: str = "cpu",
                   legacy_ckpt: str = None):
    """Load checkpoint if it exists, otherwise train and save."""
    if os.path.exists(ckpt_path) and not force_retrain:
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        print(f"[datasets] Loaded {label} checkpoint from {ckpt_path}")
        return model

    # Backward compat: legacy model.pt for GCN on Cora/CiteSeer
    if legacy_ckpt and os.path.exists(legacy_ckpt) and not force_retrain:
        try:
            model.load_state_dict(torch.load(legacy_ckpt, map_location="cpu"))
            print(f"[datasets] Loaded {label} checkpoint from {legacy_ckpt}")
            return model
        except Exception:
            pass

    print(f"[datasets] Training {label} on {device} ...")
    model = _train(model, data, epochs=epochs, lr=lr,
                   weight_decay=weight_decay, device=device)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"[datasets] Saved checkpoint to {ckpt_path}")
    return model


# -------------------------------------------------------------------------
# Generic loader skeleton used by most datasets
# -------------------------------------------------------------------------

def _load_generic(
    dataset_obj,          # already-constructed PyG dataset
    dataset_dir: str,     # subdir name under data_root for checkpoint
    label: str,           # human label for logging
    data_root: str,
    model_type: str,
    force_retrain: bool,
    epochs: int,
    lr: float,
    weight_decay: float = 5e-4,
    device: str = "cpu",
    seed: int = 0,
    split_idx: int = None,   # for multi-split heterophilic datasets
    random_split: bool = False,
    legacy_ckpt: str = None,
    **model_kwargs,
):
    data = dataset_obj[0]

    if split_idx is not None:
        data = _fix_multisplit_masks(data, split_idx=split_idx)
    elif random_split:
        data = _make_random_splits(data, seed=seed)

    model = get_model(model_type, dataset_obj.num_features,
                      dataset_obj.num_classes, **model_kwargs)

    ckpt = _ckpt_path(data_root, dataset_dir, model_type, seed)
    model = _load_or_train(model, ckpt, data, label, force_retrain,
                           epochs, lr, weight_decay, device, legacy_ckpt)
    gnn_pred, node_embeddings = _inference(model, data, device)
    return data, model, gnn_pred, node_embeddings


# =========================================================================
# Dataset loaders
# =========================================================================

# -------------------------------------------------------------------------
# Cora
# -------------------------------------------------------------------------

def load_cora(data_root="data", model_type="gcn", force_retrain=False,
              epochs=400, lr=0.005, device="cpu", **model_kwargs):
    dataset = Planetoid(root=os.path.join(data_root, "Cora"), name="Cora",
                        transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    legacy = os.path.join(data_root, "Cora", "model.pt") if model_type == "gcn" else None
    return _load_generic(dataset, "Cora", f"Cora/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr,
                         device=device, legacy_ckpt=legacy, **kw)


# -------------------------------------------------------------------------
# CiteSeer
# -------------------------------------------------------------------------

def load_citeseer(data_root="data", model_type="gcn", force_retrain=False,
                  epochs=300, lr=0.01, device="cpu", **model_kwargs):
    dataset = Planetoid(root=os.path.join(data_root, "Citeseer"), name="CiteSeer",
                        transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    legacy = os.path.join(data_root, "Citeseer", "model.pt") if model_type == "gcn" else None
    return _load_generic(dataset, "Citeseer", f"CiteSeer/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr,
                         device=device, legacy_ckpt=legacy, **kw)


# -------------------------------------------------------------------------
# PubMed
# -------------------------------------------------------------------------

def load_pubmed(data_root="data", model_type="gcn", force_retrain=False,
                epochs=300, lr=0.01, device="cpu", **model_kwargs):
    dataset = Planetoid(root=os.path.join(data_root, "Pubmed"), name="PubMed",
                        transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, "Pubmed", f"PubMed/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr, device=device, **kw)


# -------------------------------------------------------------------------
# Amazon (Computers / Photo)
# -------------------------------------------------------------------------

def load_amazon(name: str, data_root="data", model_type="gcn", force_retrain=False,
                epochs=300, lr=0.01, device="cpu", **model_kwargs):
    """name: 'computers' or 'photo'"""
    pyg_name = name.capitalize()
    dataset = Amazon(root=os.path.join(data_root, pyg_name), name=pyg_name,
                     transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 256, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, pyg_name, f"Amazon-{pyg_name}/{model_type.upper()}",
                         data_root, model_type, force_retrain, epochs, lr,
                         device=device, random_split=True, **kw)


def load_computers(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_amazon("computers", data_root=data_root, model_type=model_type,
                       force_retrain=force_retrain, **kw)


def load_photo(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_amazon("photo", data_root=data_root, model_type=model_type,
                       force_retrain=force_retrain, **kw)


# -------------------------------------------------------------------------
# Coauthor (CS / Physics)
# -------------------------------------------------------------------------

def load_coauthor(name: str, data_root="data", model_type="gcn", force_retrain=False,
                  epochs=300, lr=0.01, device="cpu", **model_kwargs):
    """name: 'CS' or 'Physics'"""
    pyg_name = name.upper() if name.lower() == "cs" else name.capitalize()
    dir_name = f"Coauthor-{pyg_name}"
    dataset = Coauthor(root=os.path.join(data_root, dir_name), name=pyg_name,
                       transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 256, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, dir_name, f"Coauthor-{pyg_name}/{model_type.upper()}",
                         data_root, model_type, force_retrain, epochs, lr,
                         device=device, random_split=True, **kw)


def load_coauthor_cs(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_coauthor("CS", data_root=data_root, model_type=model_type,
                         force_retrain=force_retrain, **kw)


def load_coauthor_physics(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_coauthor("Physics", data_root=data_root, model_type=model_type,
                         force_retrain=force_retrain, **kw)


# -------------------------------------------------------------------------
# Actor  (heterophilic)
# -------------------------------------------------------------------------

def load_actor(data_root="data", model_type="gcn", force_retrain=False,
               epochs=300, lr=0.01, device="cpu", split_idx=0, **model_kwargs):
    dataset = Actor(root=os.path.join(data_root, "Actor"),
                    transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, "Actor", f"Actor/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr,
                         device=device, split_idx=split_idx, **kw)


# -------------------------------------------------------------------------
# Wikipedia Networks: Chameleon / Squirrel  (heterophilic)
# -------------------------------------------------------------------------

def load_wikipedia(name: str, data_root="data", model_type="gcn", force_retrain=False,
                   epochs=300, lr=0.01, device="cpu", split_idx=0, **model_kwargs):
    """name: 'chameleon' or 'squirrel'"""
    dir_name = name.capitalize()
    dataset = WikipediaNetwork(root=os.path.join(data_root, dir_name), name=name,
                               transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, dir_name, f"{dir_name}/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr,
                         device=device, split_idx=split_idx, **kw)


def load_chameleon(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_wikipedia("chameleon", data_root=data_root, model_type=model_type,
                          force_retrain=force_retrain, **kw)


def load_squirrel(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_wikipedia("squirrel", data_root=data_root, model_type=model_type,
                          force_retrain=force_retrain, **kw)


# -------------------------------------------------------------------------
# WebKB: Wisconsin / Cornell / Texas  (heterophilic)
# -------------------------------------------------------------------------

def load_webkb(name: str, data_root="data", model_type="gcn", force_retrain=False,
               epochs=300, lr=0.01, device="cpu", split_idx=0, **model_kwargs):
    """name: 'wisconsin', 'cornell', or 'texas'"""
    dir_name = name.capitalize()
    dataset = WebKB(root=os.path.join(data_root, dir_name), name=dir_name,
                    transform=T.NormalizeFeatures())
    kw = {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5}
    kw.update(model_kwargs)
    return _load_generic(dataset, dir_name, f"{dir_name}/{model_type.upper()}", data_root,
                         model_type, force_retrain, epochs, lr,
                         device=device, split_idx=split_idx, **kw)


def load_wisconsin(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_webkb("wisconsin", data_root=data_root, model_type=model_type,
                      force_retrain=force_retrain, **kw)


def load_cornell(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_webkb("cornell", data_root=data_root, model_type=model_type,
                      force_retrain=force_retrain, **kw)


def load_texas(data_root="data", model_type="gcn", force_retrain=False, **kw):
    return load_webkb("texas", data_root=data_root, model_type=model_type,
                      force_retrain=force_retrain, **kw)


# =========================================================================
# Registry
# =========================================================================

LOADERS = {
    # Homophilic — citation networks
    "cora":             load_cora,
    "citeseer":         load_citeseer,
    "pubmed":           load_pubmed,
    # Homophilic — product/co-authorship
    "computers":        load_computers,
    "photo":            load_photo,
    "coauthor-cs":      load_coauthor_cs,
    "coauthor-physics": load_coauthor_physics,
    # Heterophilic
    "actor":            load_actor,
    "chameleon":        load_chameleon,
    "squirrel":         load_squirrel,
    "wisconsin":        load_wisconsin,
    "cornell":          load_cornell,
    "texas":            load_texas,
}

ALL_DATASETS = list(LOADERS.keys())


def load_dataset(name: str, data_root: str = "data", **kwargs):
    """
    Unified entry point.

    Args:
        name:       dataset name (see ALL_DATASETS)
        data_root:  root directory for datasets and checkpoints
        model_type: "gcn" | "gat" | "sage" | "gin"  (default: "gcn")
        **kwargs:   forwarded to the dataset-specific loader

    Returns:
        (data, model, gnn_pred, node_embeddings)
    """
    name = name.lower()
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {ALL_DATASETS}")
    return LOADERS[name](data_root=data_root, **kwargs)
