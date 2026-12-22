"""Actor network for inference. Training lives in the 3d-Bin-packing-StarCitizen repository."""
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

# Node type constants (must match DRLBinPackingEnv)
NODE_TYPE_CONTAINER = 0
NODE_TYPE_PLACED = 1
NODE_TYPE_ITEM = 2
NODE_TYPE_MER = 3
NODE_TYPE_SHIP = 4

# _incoming_edges always builds valid CSR data, so PyTorch's per-call checks aren't needed.
warnings.filterwarnings(
    "ignore", message="Sparse (CSR tensor support is in beta|invariant checks are implicitly disabled)")


def _incoming_edges(edge_index, num_nodes):
    """Sort edges by receiving node, adding the one self-loop per node that GATConv adds."""
    source, target = edge_index.numpy()
    keep = source != target
    edge_keys = np.sort(np.concatenate((
        target[keep] * num_nodes + source[keep],
        np.arange(num_nodes) * (num_nodes + 1),
    )))
    target, source = np.divmod(edge_keys, num_nodes)
    row_start = np.concatenate(([0], np.cumsum(np.bincount(target, minlength=num_nodes))))
    return (
        torch.from_numpy(source),
        torch.from_numpy(target),
        # PyTorch only uses its fast MKL sparse kernels with 32-bit indices.
        torch.from_numpy(row_start.astype(np.int32)),
        torch.from_numpy(source.astype(np.int32)),
    )


def _sparse_gat(conv, x, edges):
    """GATConv.forward for CPU inference, summing neighbours with a sparse matrix product."""
    source, target, row_start, columns = edges
    num_nodes, heads = x.size(0), conv.heads
    hidden = conv.lin(x).view(num_nodes, heads, conv.out_channels)

    scores = (hidden * conv.att_src).sum(-1)[source] + (hidden * conv.att_dst).sum(-1)[target]
    scores = F.leaky_relu(scores, conv.negative_slope)

    # Softmax over each node's incoming edges, matching torch_geometric.utils.softmax.
    highest = scores.new_full((num_nodes, heads), float("-inf")).scatter_reduce_(
        0, target.unsqueeze(-1).expand_as(scores), scores, "amax")
    weights = (scores - highest[target]).exp()
    totals = weights.new_zeros((num_nodes, heads)).index_add_(0, target, weights)
    weights = weights / (totals[target] + 1e-16)

    outputs = [
        torch.sparse_csr_tensor(
            row_start, columns, weights[:, head].contiguous(),
            size=(num_nodes, num_nodes), check_invariants=False,
        ) @ hidden[:, head].contiguous()
        for head in range(heads)
    ]
    return torch.stack(outputs, dim=1).reshape(num_nodes, -1) + conv.bias


class SharedGNNBackbone(nn.Module):
    """3-layer GAT backbone."""

    def __init__(self, node_feature_dim, hidden_dim=128):
        super().__init__()
        self.conv1 = GATConv(node_feature_dim, hidden_dim // 4, heads=4)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim // 4, heads=4)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=1)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index):
        on_cpu = x.device.type == "cpu"
        edges = _incoming_edges(edge_index, x.size(0)) if on_cpu else edge_index
        for conv, norm in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = _sparse_gat(conv, x, edges) if on_cpu else conv(x, edges)
            x = F.relu(norm(x))
        return x


class ActorGNN(nn.Module):
    def __init__(self, node_feature_dim, hidden_dim=128):
        super().__init__()
        self.backbone = SharedGNNBackbone(node_feature_dim, hidden_dim)
        self.hidden_dim = hidden_dim

        # Cross-attention: item embedding queries MER embeddings
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)

        # Score head: outputs 2 logits per MER (one per rotation)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Identity(),  # stands in for training dropout so checkpoint keys still line up
            nn.Linear(hidden_dim, 2),
        )

    def action_logits(self, data, feasibility_mask=None):
        model_device = next(self.parameters()).device
        if data.x.device != model_device:
            data = data.to(model_device)
        x = self.backbone(data.x, data.edge_index)
        node_type = data.node_type

        mer_mask = (node_type == NODE_TYPE_MER)
        item_mask = (node_type == NODE_TYPE_ITEM)

        mer_embeddings = x[mer_mask]  # [num_mers, H]
        if mer_embeddings.size(0) == 0:
            return torch.zeros(1, device=x.device)

        item_embeddings = x[item_mask]
        if item_embeddings.size(0) > 0:
            # Cross-attention: item queries, MER keys
            item_embed = item_embeddings.mean(dim=0, keepdim=True)  # [1, H]
            query = self.query_proj(item_embed)   # [1, H]
            keys = self.key_proj(mer_embeddings)  # [num_mers, H]

            # Attention-weighted MER embeddings
            attn_weights = torch.matmul(query, keys.T) / (self.hidden_dim ** 0.5)  # [1, num_mers]
            attn_weights = F.softmax(attn_weights, dim=-1)
            # Modulate MER embeddings with attention
            attended = mer_embeddings * attn_weights.T  # [num_mers, H] element-wise scaling
            mer_scores = self.score_head(mer_embeddings + attended)  # residual
        else:
            mer_scores = self.score_head(mer_embeddings)

        mer_scores = mer_scores.view(-1)  # [num_mers * 2]

        if feasibility_mask is not None:
            mask_tensor = torch.as_tensor(feasibility_mask, dtype=torch.bool, device=mer_scores.device)
            mer_scores = mer_scores.masked_fill(~mask_tensor, float('-inf'))

        return mer_scores
