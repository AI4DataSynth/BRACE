"""One-layer DGL baselines with the predeclared architecture diagnostics."""

from torch import nn
from torch.nn import functional as F


MODEL_NAMES = ("MLP", "GCN", "GraphSAGE", "GAT", "GIN", "GATv2")


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, blocks):
        block = blocks[0]
        features = block.srcdata["feature"][:block.num_dst_nodes()]
        return self.layers(features).log_softmax(dim=-1)


class GraphBaseline(nn.Module):
    def __init__(self, name, input_dim, mean_heads=False, input_projection=False):
        super().__init__()
        from dgl.nn.pytorch import GATConv, GATv2Conv, GINConv, GraphConv, SAGEConv

        self.name = name
        self.mean_heads = mean_heads
        self.input_projection = (
            nn.Sequential(nn.Linear(input_dim, 64), nn.SELU()) if input_projection else nn.Identity()
        )
        conv_dim = 64 if input_projection else input_dim
        if name == "GCN":
            self.conv = GraphConv(conv_dim, 64)
        elif name == "GraphSAGE":
            self.conv = SAGEConv(conv_dim, 64, "mean")
        elif name == "GAT":
            self.conv = GATConv(conv_dim, 64, 2)
        elif name == "GATv2":
            self.conv = GATv2Conv(conv_dim, 64, 2)
        elif name == "GIN":
            update = nn.Sequential(nn.Linear(conv_dim, 64), nn.ReLU(), nn.Linear(64, 64))
            self.conv = GINConv(update, "sum", init_eps=0, learn_eps=False)
        else:
            raise ValueError("Unknown graph baseline: {}".format(name))
        output_dim = 128 if name in ("GAT", "GATv2") and not mean_heads else 64
        self.classifier = nn.Linear(output_dim, 2)

    def forward(self, blocks):
        block = blocks[0]
        features = self.input_projection(block.srcdata["feature"])
        hidden = self.conv(block, features)
        if self.name in ("GAT", "GATv2"):
            hidden = hidden.mean(dim=1) if self.mean_heads else hidden.flatten(start_dim=1)
        return self.classifier(F.selu(hidden)).log_softmax(dim=-1)


def make_model(name, input_dim, mean_heads=False, input_projection=False):
    """Build a fixed baseline; optional diagnostics are disabled for primary runs."""
    aliases = {key.lower(): key for key in MODEL_NAMES}
    aliases["sage"] = "GraphSAGE"
    canonical = aliases.get(name.lower())
    if canonical is None:
        raise ValueError("Unknown model: {}. Choose from {}".format(name, ", ".join(MODEL_NAMES)))
    if canonical == "MLP":
        if mean_heads or input_projection:
            raise ValueError("MLP does not support graph architecture diagnostics")
        return MLP(input_dim)
    if mean_heads and canonical not in ("GAT", "GATv2"):
        raise ValueError("mean_heads is only applicable to GAT and GATv2")
    return GraphBaseline(canonical, input_dim, mean_heads, input_projection)
