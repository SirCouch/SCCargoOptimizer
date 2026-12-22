"""The older models, which the app can still load. Their training checkpoints stand in for them."""
from pathlib import Path

import pytest
import torch
from torch_geometric.utils import add_self_loops, remove_self_loops

from packing_core.drl_env import DRLBinPackingEnv
from packing_core.models import _incoming_edges, _sparse_gat
from packing_core.utils import load_trained_model, pack_single_manifest
from scu_manifest_generator import manifest_to_item_list

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = [
    {"scu_type": "8 SCU", "quantity": 4, "priority": 1},
    {"scu_type": "2 SCU", "quantity": 6, "priority": 2},
    {"scu_type": "1 SCU", "quantity": 9, "priority": 3},
]


@pytest.fixture
def graph(ships):
    """A half-packed ship, as the model sees it."""
    env = DRLBinPackingEnv(ships["Constellation Taurus"])
    env.reset(manifest_to_item_list(MANIFEST))
    for _ in range(12):
        mask = env.get_feasibility_mask()
        env.commit_action(int(mask.nonzero()[0][0]))
    return env._build_graph_state()


@pytest.mark.parametrize("tier", ["small", "medium", "large"])
def test_sparse_attention_matches_torch_geometric(tier, graph):
    actor, _checkpoint = load_trained_model(ROOT / f"{tier}_gnn_model.pt")
    conv = actor.backbone.conv1

    with torch.inference_mode():
        fast = _sparse_gat(conv, graph.x, _incoming_edges(graph.edge_index, graph.num_nodes))
        reference = conv(graph.x, graph.edge_index)

    torch.testing.assert_close(fast, reference, rtol=1e-5, atol=1e-4)


def test_incoming_edges_is_valid_csr_with_the_same_edges(graph):
    source, target, row_start, columns = _incoming_edges(graph.edge_index, graph.num_nodes)
    size = (graph.num_nodes, graph.num_nodes)
    torch.sparse_csr_tensor(
        row_start, columns, torch.ones(len(columns)), size=size, check_invariants=True)

    expected, _ = add_self_loops(remove_self_loops(graph.edge_index)[0], num_nodes=graph.num_nodes)
    assert set(zip(source.tolist(), target.tolist())) == set(zip(*expected.tolist()))
    assert len(source) == expected.size(1)


def _changed_checkpoint(tmp_path, change):
    checkpoint = torch.load(ROOT / "small_gnn_model.pt", weights_only=True)
    change(checkpoint)
    path = tmp_path / "changed.pt"
    torch.save(checkpoint, path)
    return path


def test_checkpoint_with_a_missing_weight_is_refused(tmp_path):
    path = _changed_checkpoint(
        tmp_path, lambda ckpt: ckpt["actor_state_dict"].pop("query_proj.weight"))

    with pytest.raises(RuntimeError, match="query_proj.weight"):
        load_trained_model(path)


def test_checkpoint_for_other_input_features_is_refused(tmp_path):
    def widen(checkpoint):
        weights = checkpoint["actor_state_dict"]
        key = "backbone.conv1.lin.weight"
        weights[key] = torch.cat((weights[key], weights[key]), dim=1)

    with pytest.raises(ValueError, match="expects 26 input features"):
        load_trained_model(_changed_checkpoint(tmp_path, widen))


@pytest.mark.parametrize("checkpoint", ["medium_actor_model.pt", "medium_gnn_model.pt"])
def test_same_manifest_always_gives_the_same_layout(checkpoint, ships):
    actor, _checkpoint = load_trained_model(ROOT / checkpoint)
    layouts = [
        pack_single_manifest(actor, ships["Constellation Taurus"], MANIFEST)["placements"]
        for _ in range(2)
    ]

    assert layouts[0] == layouts[1]
