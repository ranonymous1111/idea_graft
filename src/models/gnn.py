"""
GNN model registry for FeaXemplar.

All models follow a uniform interface:
    forward(x, edge_index) -> (log_softmax_logits, node_embeddings)

Supported architectures: GCN, GAT, SAGE, GIN
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv

# GnnXemplar models (kept for checkpoint compatibility with existing Cora/CiteSeer ckpts)
_GNNX_SRC = os.path.join(os.path.dirname(__file__), "../../gnnxemplar/src")
if _GNNX_SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_GNNX_SRC))

from gnns import GCN as _GnnX_GCN, Citeseer_GCN as _GnnX_CiteseerGCN  # noqa: F401


# -------------------------------------------------------------------------
# GCN  (identical structure to GnnXemplar's GCN — checkpoints interchangeable)
# -------------------------------------------------------------------------

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=True))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels, cached=True))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        node_embeddings = x.clone()
        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1), node_embeddings


# -------------------------------------------------------------------------
# GAT
# -------------------------------------------------------------------------

class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, dropout=0.6, heads=8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        self.bns.append(nn.BatchNorm1d(hidden_channels * heads))

        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels,
                                      heads=heads, dropout=dropout))
            self.bns.append(nn.BatchNorm1d(hidden_channels * heads))

        # Final layer: single head, no concat
        self.convs.append(GATConv(hidden_channels * heads, out_channels,
                                  heads=1, concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.elu(x)
        node_embeddings = x.clone()
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1), node_embeddings


# -------------------------------------------------------------------------
# GraphSAGE
# -------------------------------------------------------------------------

class SAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        node_embeddings = x.clone()
        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1), node_embeddings


# -------------------------------------------------------------------------
# GIN
# -------------------------------------------------------------------------

class GIN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        def _mlp(in_c, out_c):
            return nn.Sequential(
                nn.Linear(in_c, out_c), nn.ReLU(), nn.Linear(out_c, out_c)
            )

        self.convs.append(GINConv(_mlp(in_channels, hidden_channels), train_eps=True))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GINConv(_mlp(hidden_channels, hidden_channels), train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(GINConv(_mlp(hidden_channels, out_channels), train_eps=True))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        node_embeddings = x.clone()
        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1), node_embeddings


# -------------------------------------------------------------------------
# Registry
# -------------------------------------------------------------------------

MODEL_CLASSES = {
    "gcn":  GCN,
    "gat":  GAT,
    "sage": SAGE,
    "gin":  GIN,
}

_MODEL_DEFAULTS = {
    "gcn":  {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5},
    "gat":  {"hidden_channels": 8,  "num_layers": 2, "dropout": 0.6, "heads": 8},
    "sage": {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5},
    "gin":  {"hidden_channels": 64, "num_layers": 2, "dropout": 0.5},
}


def get_model(model_type: str, num_features: int, num_classes: int, **kwargs):
    """
    Instantiate a GNN model.

    Args:
        model_type:   "gcn" | "gat" | "sage" | "gin"
        num_features: input feature dimension
        num_classes:  number of output classes
        **kwargs:     override default hyperparameters (hidden_channels, num_layers, dropout, ...)

    Returns:
        nn.Module (untrained), follows (x, edge_index) -> (log_softmax, embeddings)
    """
    model_type = model_type.lower()
    if model_type not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{model_type}'. Choose from: {list(MODEL_CLASSES)}")
    cfg = dict(_MODEL_DEFAULTS[model_type])
    cfg.update(kwargs)
    return MODEL_CLASSES[model_type](
        in_channels=num_features,
        out_channels=num_classes,
        **cfg,
    )
