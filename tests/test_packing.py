import random

import pytest

from packing_core.drl_env import DRLBinPackingEnv
from packing_core.grid_utils import normalize_grids, total_usable_volume
from packing_core.utils import pack_single_manifest
from scu_manifest_generator import SCU_DEFINITIONS, manifest_to_item_list

BIG_LAST = [
    {"scu_type": "32 SCU", "quantity": 1, "priority": 5},
    {"scu_type": "8 SCU", "quantity": 6, "priority": 1},
]


def fits_empty_ship(scu_type, grids):
    width, length, height = SCU_DEFINITIONS[scu_type]["dimensions"]
    return any(
        height <= z and ((width <= x and length <= y) or (length <= x and width <= y))
        for x, y, z in (grid["dimensions"] for grid in grids)
    )


def random_manifest(grids, seed):
    """Mixed boxes and priorities adding up to the ship's capacity."""
    rng = random.Random(seed)
    manifest, remaining = [], int(total_usable_volume(grids))
    while remaining > 0:
        scu_type = rng.choice([
            name for name, definition in SCU_DEFINITIONS.items()
            if definition["volume"] <= remaining and fits_empty_ship(name, grids)
        ])
        volume = SCU_DEFINITIONS[scu_type]["volume"]
        quantity = rng.randint(1, max(1, min(5, remaining // volume)))
        manifest.append({"scu_type": scu_type, "quantity": quantity, "priority": rng.randint(1, 5)})
        remaining -= quantity * volume
    return manifest


def cells(position, dimensions):
    x, y, z = (int(value) for value in position)
    width, length, height = (int(value) for value in dimensions)
    return {
        (i, j, k)
        for i in range(x, x + width) for j in range(y, y + length) for k in range(z, z + height)
    }


def assert_legal(grids, placements):
    """Check placements cell by cell, without using any of the packing code."""
    grids = normalize_grids(grids)
    taken = [set() for _ in grids]
    supporting = [set() for _ in grids]
    for index, grid in enumerate(grids):
        for blocker in grid["blocked"]:
            blocked = cells(blocker["position"], blocker["dimensions"])
            taken[index] |= blocked
            if blocker["supports"]:
                supporting[index] |= blocked
    for placed in placements:
        index = placed["grid_idx"]
        box = cells(placed["position"], placed["dimensions"])
        assert box <= cells((0, 0, 0), grids[index]["dimensions"]), f"outside the grid: {placed}"
        assert not box & taken[index], f"overlapping: {placed}"
        taken[index] |= box
        supporting[index] |= box
    for placed in placements:
        floor = placed["position"][2]
        if floor > 0:
            under = cells((*placed["position"][:2], floor - 1), (*placed["dimensions"][:2], 1))
            assert under <= supporting[placed["grid_idx"]], f"unsupported: {placed}"


def test_priority_decides_packing_order_before_size():
    order = [(item[4], item[0] * item[1] * item[2]) for item in manifest_to_item_list([
        {"scu_type": "32 SCU", "quantity": 1, "priority": 5},
        {"scu_type": "1 SCU", "quantity": 1, "priority": 1},
        {"scu_type": "8 SCU", "quantity": 1, "priority": 1},
        {"scu_type": "32 SCU", "quantity": 1, "priority": 2},
    ])]

    assert order == [(1, 8), (1, 1), (2, 32), (5, 32)]


@pytest.mark.parametrize("ship", [
    "Zeus Mk II CL", "Constellation Taurus", "RAFT", "Freelancer MAX", "A2 Hercules",
    "Constellation Andromeda", "Perseus",  # the Asgard is in test_placement_model.py
])
def test_big_last_box_does_not_push_first_boxes_out_of_order(ship, ships, router):
    result = router.route_manifest(ships[ship], BIG_LAST, diagnose=True)

    assert result["diagnostics"]["priority_relaxed_placements"] == []
    assert sum(placed["priority"] == 1 for placed in result["placements"]) == 6


@pytest.mark.parametrize("use_model", [True, False], ids=["model", "search only"])
def test_every_ship_gets_a_legal_layout(use_model, ships, router):
    for seed, (name, grids) in enumerate(ships.items()):
        manifest = random_manifest(grids, seed)
        if use_model:
            result = router.route_manifest(grids, manifest)
        else:
            result = pack_single_manifest(None, grids, manifest)

        total = sum(row["quantity"] for row in manifest)
        assert result["placements"], name
        assert len(result["placements"]) + len(result["unplaced_items"]) == total, name
        assert_legal(grids, result["placements"])


def test_on_step_reports_each_box_and_can_stop_packing():
    class Stop(Exception):
        pass

    steps = []

    def on_step(done, total):
        steps.append((done, total))
        if done == 2:
            raise Stop

    with pytest.raises(Stop):
        pack_single_manifest(
            None, [((4, 4, 1), "Main")], [{"scu_type": "1 SCU", "quantity": 9, "priority": 1}],
            on_step=on_step)

    assert steps == [(0, 9), (1, 9), (2, 9)]


def test_identical_boxes_are_not_searched_again_once_one_does_not_fit(monkeypatch):
    searches = 0
    original = DRLBinPackingEnv.find_candidate_placement

    def counted(self, *args, **kwargs):
        nonlocal searches
        searches += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DRLBinPackingEnv, "find_candidate_placement", counted)
    result = pack_single_manifest(
        None, [((2, 2, 2), "Main")], [{"scu_type": "8 SCU", "quantity": 500, "priority": 1}])

    assert result["metrics"]["items_placed"] == 1
    assert len(result["unplaced_items"]) == 499
    assert searches == 3  # one placement, then one strict and one relaxed attempt


def test_model_is_not_run_when_only_one_placement_is_possible():
    class UnusedActor:
        def parameters(self):
            return iter(())

        def eval(self):
            pass

        def action_logits(self, *_args):
            raise AssertionError("the model was run")

    result = pack_single_manifest(
        UnusedActor(), [((2, 2, 2), "Main")], [{"scu_type": "8 SCU", "quantity": 1, "priority": 1}])

    assert result["metrics"]["items_placed"] == 1
