"""GraphSAGE, BWGNN, GPR-GNN, GCN, and MLP models for Interbank rating evaluation."""
from __future__ import annotations

import math

import numpy as np
import scipy.special
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


def seed_everything(seed: int) -> None:
    """Matches upstream utils.preprocess() deterministic seeding."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def calculate_theta2(d: int = 2) -> list[list[float]]:
    """Exact Beta wavelet polynomial coefficients matching upstream BWGNN.py calculate_theta2(d).

    For filter i in 0..d, expands (x/2)^i * (1 - x/2)^(d-i) / Beta(i+1, d+1-i)
    in ascending powers x^0, x^1, ..., x^d.
    """
    thetas: list[list[float]] = []
    for i in range(d + 1):
        denom = float(scipy.special.beta(i + 1, d + 1 - i))
        coeffs = [0.0] * (d + 1)
        for m in range(d - i + 1):
            k = i + m
            val = ((-1.0) ** m) * math.comb(d - i, m) / ((2.0 ** k) * denom)
            coeffs[k] = float(val)
        thetas.append(coeffs)
    return thetas


def _simple_undirected_edges(edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple symmetric directed pairs (u, v) without self-loops or duplicate edges."""
    if edge_index.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=edge_index.device)
        return empty, empty
    src, dst = edge_index[0], edge_index[1]
    keep = src != dst
    src, dst = src[keep], dst[keep]
    if src.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=edge_index.device)
        return empty, empty
    u = torch.cat([src, dst], dim=0)
    v = torch.cat([dst, src], dim=0)
    pairs = torch.unique(torch.stack([u, v], dim=1), dim=0)
    return pairs[:, 0], pairs[:, 1]


def get_sym_laplacian_cache(data, num_nodes: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached (u, v, D^{-1/2}) for L_sym = I - D^{-1/2} A D^{-1/2} with deg.clamp(min=1)."""
    edge_index = data.edge_index
    key = (id(edge_index), int(edge_index._version), int(edge_index.data_ptr()), int(edge_index.numel()), num_nodes, dtype, edge_index.device)
    cache = getattr(data, "_bwgnn_lap_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2], cache[3]
    u, v = _simple_undirected_edges(edge_index)
    deg = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    if v.numel() > 0:
        deg.scatter_add_(0, v, torch.ones(v.numel(), dtype=dtype, device=edge_index.device))
    d_invsqrt = deg.clamp(min=1.0).pow(-0.5).unsqueeze(-1)
    data._bwgnn_lap_cache = (key, u, v, d_invsqrt)
    return u, v, d_invsqrt


def unn_laplacian(feat: torch.Tensor, u: torch.Tensor, v: torch.Tensor, d_invsqrt: torch.Tensor) -> torch.Tensor:
    """Applies (I - D^{-1/2} A D^{-1/2}) feat; isolated nodes satisfy L_sym feat_i = feat_i."""
    if u.numel() == 0:
        return feat
    scaled = feat * d_invsqrt
    agg = torch.zeros_like(feat)
    agg.index_add_(0, v, scaled[u])
    return feat - agg * d_invsqrt


def get_gpr_norm_cache(data, num_nodes: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached (u, v, D_tilde^{-1/2}) for symmetric normalized adjacency with self-loops A + I."""
    edge_index = data.edge_index
    key = (id(edge_index), int(edge_index._version), int(edge_index.data_ptr()), int(edge_index.numel()), num_nodes, dtype, edge_index.device)
    cache = getattr(data, "_gpr_norm_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2], cache[3]
    u_no_loop, v_no_loop = _simple_undirected_edges(edge_index)
    loops = torch.arange(num_nodes, dtype=torch.long, device=edge_index.device)
    u = torch.cat([u_no_loop, loops], dim=0)
    v = torch.cat([v_no_loop, loops], dim=0)
    deg_tilde = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    deg_tilde.scatter_add_(0, v, torch.ones(v.numel(), dtype=dtype, device=edge_index.device))
    d_tilde_invsqrt = deg_tilde.pow(-0.5).unsqueeze(-1)
    data._gpr_norm_cache = (key, u, v, d_tilde_invsqrt)
    return u, v, d_tilde_invsqrt


class MLP(nn.Module):
    """Graph-free 2-layer MLP matched in width and dropout to GCN / GraphSAGE."""

    def __init__(self, num_feature: int, num_label: int = 4, hiddim: int = 256, droprate: float = 0.5):
        super().__init__()
        self.model_name = "MLP"
        self.lin1 = nn.Linear(num_feature, hiddim)
        self.lin2 = nn.Linear(hiddim, num_label)
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, data) -> torch.Tensor:
        x = data.x.view(-1, data.x.size(-1))
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        x = self.lin2(x)
        return F.log_softmax(x, dim=-1)


class GCN(nn.Module):
    """Upstream 2-layer GCN (verbatim architecture from scripts/tgar/upstream/GCN.py)."""

    def __init__(self, num_feature: int, num_label: int = 4, hiddim: int = 256, droprate: float = 0.5):
        super().__init__()
        self.model_name = "GCN"
        self.GCN1 = GCNConv(num_feature, hiddim)
        self.GCN2 = GCNConv(hiddim, num_label)
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, data) -> torch.Tensor:
        x, edge_index = data.x.view(-1, data.x.size(-1)), data.edge_index
        x = self.GCN1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.GCN2(x, edge_index)
        return F.log_softmax(x, dim=-1)


class GraphSAGE(nn.Module):
    """2-layer GraphSAGE (Hamilton et al., NeurIPS 2017) with explicit ego weight and mean aggregation."""

    def __init__(self, num_feature: int, num_label: int = 4, hiddim: int = 256, droprate: float = 0.5):
        super().__init__()
        self.model_name = "GraphSAGE"
        self.conv1 = SAGEConv(num_feature, hiddim, aggr="mean", root_weight=True)
        self.conv2 = SAGEConv(hiddim, num_label, aggr="mean", root_weight=True)
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, data) -> torch.Tensor:
        x, edge_index = data.x.view(-1, data.x.size(-1)), data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=-1)


class PolyConv(nn.Module):
    """Beta wavelet polynomial filter matching upstream BWGNN.py PolyConv (lin=False in upstream BWGNN)."""

    def __init__(self, in_feats: int, out_feats: int, theta: list[float], lin: bool = False, bias: bool = False):
        super().__init__()
        self.theta = [float(v) for v in theta]
        self.lin = lin
        self.linear = nn.Linear(in_feats, out_feats, bias=bias) if lin else None

    def forward(self, feat: torch.Tensor, u: torch.Tensor, v: torch.Tensor, d_invsqrt: torch.Tensor) -> torch.Tensor:
        h = self.theta[0] * feat
        cur = feat
        for k in range(1, len(self.theta)):
            cur = unn_laplacian(cur, u, v, d_invsqrt)
            h = h + self.theta[k] * cur
        if self.lin and self.linear is not None:
            h = F.leaky_relu(self.linear(h))
        return h


class BWGNN(nn.Module):
    """Homogeneous Beta Wavelet GNN (Tang et al., ICML 2022; verified against upstream BWGNN.py de0631f).

    Upstream homogeneous BWGNN uses h_feats=64, order d=2 (3 filters), and PolyConv(..., lin=False).
    Dropout(0.5) before the post-concatenation classifier aligns regularization with the 2000-epoch protocol.
    """

    def __init__(
        self,
        num_feature: int,
        num_label: int = 4,
        hiddim: int = 64,
        d: int = 2,
        droprate: float = 0.5,
        lin: bool = False,
    ):
        super().__init__()
        self.model_name = "BWGNN"
        self.hiddim = hiddim
        self.d = d
        self.lin = lin
        self.thetas = calculate_theta2(d=d)
        self.linear1 = nn.Linear(num_feature, hiddim)
        self.linear2 = nn.Linear(hiddim, hiddim)
        self.convs = nn.ModuleList([PolyConv(hiddim, hiddim, theta, lin=lin) for theta in self.thetas])
        self.dropout = nn.Dropout(p=droprate)
        self.linear3 = nn.Linear(hiddim * len(self.thetas), hiddim)
        self.linear4 = nn.Linear(hiddim, num_label)

    def forward(self, data) -> torch.Tensor:
        x = data.x.view(-1, data.x.size(-1))
        u, v, d_invsqrt = get_sym_laplacian_cache(data, x.size(0), x.dtype)
        h = F.leaky_relu(self.linear1(x))
        h = F.leaky_relu(self.linear2(h))
        channels = [conv(h, u, v, d_invsqrt) for conv in self.convs]
        h_cat = torch.cat(channels, dim=-1)
        h_cat = self.dropout(h_cat)
        out = F.leaky_relu(self.linear3(h_cat))
        out = self.linear4(out)
        return F.log_softmax(out, dim=-1)


class GPRGNN(nn.Module):
    """Adaptive Universal Generalized PageRank GNN (Chien et al., ICLR 2021).

    2-layer MLP producing H^(0), followed by K=10 symmetric normalized adjacency steps
    aggregated with unconstrained learnable signed weights gamma_0..gamma_K (PPR alpha=0.1 init).
    """

    def __init__(
        self,
        num_feature: int,
        num_label: int = 4,
        hiddim: int = 256,
        K: int = 10,
        alpha: float = 0.1,
        droprate: float = 0.5,
        dprate: float = 0.5,
    ):
        super().__init__()
        self.model_name = "GPRGNN"
        self.hiddim = hiddim
        self.K = K
        self.alpha = alpha
        self.droprate = droprate
        self.dprate = dprate
        self.lin1 = nn.Linear(num_feature, hiddim)
        self.lin2 = nn.Linear(hiddim, num_label)
        init_gamma = alpha * ((1.0 - alpha) ** np.arange(K + 1, dtype=np.float32))
        init_gamma[-1] = (1.0 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, data) -> torch.Tensor:
        x = data.x.view(-1, data.x.size(-1))
        u, v, d_tilde_invsqrt = get_gpr_norm_cache(data, x.size(0), x.dtype)
        x = F.dropout(x, p=self.droprate, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.droprate, training=self.training)
        h0 = self.lin2(x)
        h = F.dropout(h0, p=self.dprate, training=self.training) if self.dprate > 0.0 else h0
        out = self.gamma[0] * h
        cur = h
        for k in range(1, self.K + 1):
            scaled = cur * d_tilde_invsqrt
            agg = torch.zeros_like(cur)
            agg.index_add_(0, v, scaled[u])
            cur = agg * d_tilde_invsqrt
            out = out + self.gamma[k] * cur
        return F.log_softmax(out, dim=-1)


class UpstreamTrainer:
    """Matches Model in scripts/tgar/upstream/GCN.py (Adam lr=1e-2, weight_decay=5e-4, F.nll_loss)."""

    def __init__(self, net: nn.Module, device: torch.device, lr: float = 1e-2, weight_decay: float = 5e-4):
        self.device = device
        self.model = net.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def fit(self, batch) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(batch)
        n_seed = int(batch.batch_size)
        loss = F.nll_loss(out[:n_seed], batch.y[:n_seed])
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())


def make_model(name: str, num_feature: int, num_label: int = 4) -> nn.Module:
    """Fixed architecture factory across Protocol 1 and Protocol 2."""
    if name == "MLP":
        return MLP(num_feature, num_label, hiddim=256, droprate=0.5)
    if name == "GCN":
        return GCN(num_feature, num_label, hiddim=256, droprate=0.5)
    if name == "GraphSAGE":
        return GraphSAGE(num_feature, num_label, hiddim=256, droprate=0.5)
    if name == "BWGNN":
        return BWGNN(num_feature, num_label, hiddim=64, d=2, droprate=0.5, lin=False)
    if name == "GPRGNN":
        return GPRGNN(num_feature, num_label, hiddim=256, K=10, alpha=0.1, droprate=0.5, dprate=0.5)
    raise ValueError(f"unknown model: {name}")
