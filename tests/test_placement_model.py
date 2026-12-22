"""The placement models that pick both the next box and its position."""
import json
from pathlib import Path

import pytest
import torch
from test_packing import random_manifest

from packing_core.action_policy import PlacementActor
from packing_core.placement_env import PlacementEnv
from packing_core.utils import _place_with_model, _split_by_capacity, load_trained_model, pack_single_manifest
from scu_manifest_generator import manifest_to_item_list

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("small", "medium", "large")
# Layouts made by the training repository's own code with the same three models. Two of the
# loads are bigger than the ship. Each placement: priority, grid, x, y, z, width, length, height.
REFERENCE = json.loads((ROOT / "tests/data/placement_model_layouts.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def actors():
    return {tier: load_trained_model(ROOT / f"{tier}_actor_model.pt")[0] for tier in TIERS}


def test_bundled_models_are_placement_models(actors):
    assert all(isinstance(actor, PlacementActor) for actor in actors.values())


@pytest.mark.parametrize("reference", REFERENCE, ids=lambda reference: reference["tier"])
def test_layouts_match_the_training_repository(reference, actors, ships):
    env = PlacementEnv(ships[reference["ship"]])
    env.reset(manifest_to_item_list(reference["manifest"]))
    with torch.inference_mode():
        _place_with_model(actors[reference["tier"]], env, on_step=None)

    assert [
        [placed["priority"], placed["grid_idx"], *placed["box"].position, *placed["box"].dimensions]
        for placed in env.placed_items if not placed["is_blocker"]
    ] == reference["placements"]


def test_only_marked_boxes_break_delivery_order(ships, router):
    for seed, (name, grids) in enumerate(ships.items()):
        result = router.route_manifest(grids, random_manifest(grids, seed), diagnose=True)
        repaired = result["diagnostics"]["repaired_placements"]
        marked = {(box["grid_idx"], *box["feasible_position"]) for box in repaired}
        in_order = [box for box in result["placements"] if (box["grid_idx"], *box["position"]) not in marked]

        assert all(box["priority_relaxed"] for box in repaired), name
        assert len(in_order) == len(result["placements"]) - len(repaired), name
        for grid_idx in range(len(grids)):
            boxes = sorted((box["priority"], box["position"][1]) for box in in_order if box["grid_idx"] == grid_idx)
            for priority, y in boxes:
                assert all(other_y >= y for other, other_y in boxes if other > priority), name


def test_boxes_beyond_capacity_wait_until_the_rest_is_placed():
    env = PlacementEnv([((2, 2, 2), "Main")])
    env.reset([(2, 2, 1, 40, 1), (2, 2, 2, 80, 2), (1, 1, 1, 10, 2), (2, 2, 1, 40, 3), (1, 1, 1, 10, 3)])

    assert _split_by_capacity(env) == ([0, 2, 4], [1, 3])


def test_search_replaces_the_model_only_when_it_does_better(actors, ships, monkeypatch):
    # The ship can't take all seven in delivery order. The model packs the big last box and two
    # of the first six, the search all of the first six: equal volume, so the first delivery wins.
    # The big box still fits beside them, out of order, so it is placed there and marked.
    manifest = [
        {"scu_type": "32 SCU", "quantity": 1, "priority": 5},
        {"scu_type": "8 SCU", "quantity": 6, "priority": 1},
    ]
    grids = ships["Asgard"]
    result = pack_single_manifest(actors["medium"], grids, manifest, diagnose=True)
    assert result["packed_by"] == "search"
    assert sum(box["priority"] == 1 for box in result["placements"]) == 6
    assert [box["priority"] for box in result["diagnostics"]["priority_relaxed_placements"]] == [5]

    def not_needed(*_args):
        raise AssertionError("the search ran although the model packed everything")

    monkeypatch.setattr("packing_core.utils._pack_one_by_one", not_needed)
    result = pack_single_manifest(actors["medium"], grids, manifest[1:])
    assert (result["packed_by"], len(result["placements"])) == ("model", 6)


def test_first_delivery_is_not_left_behind_when_the_search_takes_it(actors, ships):
    # In delivery order the model packs more, but then one P1 box fits nowhere. The search takes
    # everything, with two boxes out of order.
    manifest = [
        {"scu_type": "8 SCU", "quantity": 10, "priority": 1},
        {"scu_type": "16 SCU", "quantity": 2, "priority": 2},
        {"scu_type": "1 SCU", "quantity": 12, "priority": 3},
    ]
    result = pack_single_manifest(actors["medium"], ships["Constellation Taurus"], manifest, diagnose=True)

    assert result["packed_by"] == "search"
    assert result["unplaced_items"] == []
    assert len(result["diagnostics"]["priority_relaxed_placements"]) == 2


def test_on_step_counts_every_box_and_can_stop_the_model(actors, ships):
    manifest = [{"scu_type": "1 SCU", "quantity": 100, "priority": 1}]
    grids = ships["Freelancer DUR/MIS"]
    steps = []
    result = pack_single_manifest(actors["small"], grids, manifest, on_step=lambda *step: steps.append(step))

    assert result["unplaced_items"]
    assert [done for done, _total in steps] == sorted(done for done, _total in steps)
    assert {done for done, _total in steps} == set(range(100))
    assert {total for _done, total in steps} == {100}

    class Stop(Exception):
        pass

    def stop(done, _total):
        if done == 5:
            raise Stop

    with pytest.raises(Stop):
        pack_single_manifest(actors["small"], grids, manifest, on_step=stop)


def _changed_checkpoint(tmp_path, change):
    checkpoint = torch.load(ROOT / "small_actor_model.pt", weights_only=True)
    change(checkpoint)
    path = tmp_path / "changed.pt"
    torch.save(checkpoint, path)
    return path


def test_checkpoint_with_a_missing_weight_is_refused(tmp_path):
    path = _changed_checkpoint(tmp_path, lambda ckpt: ckpt["actor_state_dict"].pop("head.2.weight"))

    with pytest.raises(RuntimeError, match="head.2.weight"):
        load_trained_model(path)


def test_checkpoint_for_other_inputs_is_refused(tmp_path):
    path = _changed_checkpoint(tmp_path, lambda ckpt: ckpt["model_config"].update(node_feature_dim=26))

    with pytest.raises(ValueError, match="node_feature_dim is 26, not 23"):
        load_trained_model(path)
