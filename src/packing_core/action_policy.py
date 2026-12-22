"""The placement models: a graph attention network that scores whole placements.

Inference part of the training repository's action_policy.py, for one load at a time.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from .action_graph import ACTION_DIM, EDGE_KINDS, GLOBAL_DIM, NODE_DIM

# What the models were trained on. A checkpoint made for anything else is refused.
INPUT_LAYOUT = {
    "graph_schema_version": 4,
    "node_feature_dim": NODE_DIM,
    "action_feature_dim": ACTION_DIM,
    "global_feature_dim": GLOBAL_DIM,
    "normalization": "layernorm",
}


class GraphEncoder(nn.Module):
    def __init__(self, hidden_dim, layers, heads=4):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(NODE_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.global_in = nn.Linear(GLOBAL_DIM, hidden_dim)
        self.edge_in = nn.Embedding(EDGE_KINDS, 16)
        self.attention_norm = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers))
        self.attention = nn.ModuleList(
            GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=16, add_self_loops=False)
            for _ in range(layers)
        )
        self.mixer = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(),
                          nn.Linear(2 * hidden_dim, hidden_dim))
            for _ in range(layers)
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, state):
        x = self.node_in(state["x"]) + self.global_in(state["global_attr"])
        edge = self.edge_in(state["edge_kind"])
        for norm, attention, mixer in zip(self.attention_norm, self.attention, self.mixer):
            x = x + attention(norm(x), state["edge_index"], edge)
            x = x + mixer(x)
        return self.out_norm(x)


class PlacementActor(nn.Module):
    def __init__(self, hidden_dim=128, layers=3):
        super().__init__()
        self.encoder = GraphEncoder(hidden_dim, layers)
        self.action_in = nn.Linear(ACTION_DIM, hidden_dim)
        self.context = nn.ModuleDict({
            name: nn.Linear(hidden_dim, hidden_dim, bias=False) for name in ("item", "mer", "grid", "graph")
        })
        self.mix = nn.Sequential(nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, state):
        """Score every placement listed in the state."""
        x = self.encoder(state)
        action = self.action_in(state["action_attr"]) + self.context["graph"](x.mean(0, keepdim=True))
        for name in ("item", "mer", "grid"):
            action = action + self.context[name](x)[state[f"action_{name}"]]
        action = self.mix(action)
        # Each placement also sees the average alternative it competes with.
        rivals = action.mean(0, keepdim=True).expand_as(action)
        return self.head(torch.cat([action, rivals], dim=1)).squeeze(1)

    def choose(self, state):
        """Row number of the best placement in a state from build_action_graph."""
        device = self.head[-1].weight.device
        tensors = {name: torch.from_numpy(array).to(device) for name, array in state.items() if name != "placement"}
        for name in ("edge_index", "edge_kind", "action_item", "action_mer", "action_grid"):
            tensors[name] = tensors[name].long()
        return int(self(tensors).argmax())


def load_placement_actor(checkpoint):
    """Rebuild the network exactly as trained, or raise."""
    config = checkpoint["model_config"]
    different = [name for name, value in INPUT_LAYOUT.items() if config.get(name) != value]
    if different:
        raise ValueError("model was trained on other inputs than this app provides: " + ", ".join(
            f"{name} is {config.get(name)}, not {INPUT_LAYOUT[name]}" for name in different))
    actor = PlacementActor(config["hidden_dim"], config["layers"])
    actor.load_state_dict(checkpoint["actor_state_dict"])
    return actor
