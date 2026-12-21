import shutil
from pathlib import Path

import pytest

from ensemble_inference import EnsembleRouter, tier_for_volume

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = [{"scu_type": "4 SCU", "quantity": 4, "priority": 1}]


def router_with(tmp_path, *tiers):
    for tier in tiers:
        shutil.copy(ROOT / f"{tier}_actor_model.pt", tmp_path)
    return EnsembleRouter(base_dir=tmp_path)


@pytest.mark.parametrize("volume, tier", [
    (1, "small"), (64, "small"), (65, "medium"), (256, "medium"), (257, "large"), (4608, "large"),
])
def test_tier_boundaries(volume, tier):
    assert tier_for_volume(volume) == tier


@pytest.mark.parametrize("ship, tier", [
    ("Freelancer DUR/MIS", "small"), ("Constellation Taurus", "medium"), ("Hull-C", "large"),
])
def test_ships_use_the_model_for_their_size(ship, tier, ships, router):
    result = router.route_manifest(ships[ship], MANIFEST)

    assert result["routing"] == {"model": tier, "expected_model": tier, "problem": None}
    assert result["unplaced_items"] == []


def test_missing_model_uses_the_search_and_says_so(tmp_path, ships):
    router = router_with(tmp_path, "small")

    assert set(router.load_models()) == {"medium", "large"}
    result = router.route_manifest(ships["Hull-C"], MANIFEST)

    assert result["routing"]["model"] is None
    assert result["routing"]["expected_model"] == "large"
    assert "large_actor_model.pt" in result["routing"]["problem"]
    assert result["unplaced_items"] == []


def test_packing_works_with_no_models_at_all(tmp_path, ships):
    result = router_with(tmp_path).route_manifest(ships["Constellation Taurus"], MANIFEST)

    assert result["routing"]["model"] is None
    assert result["metrics"]["items_placed"] == 4


def test_corrupt_model_is_reported_not_raised(tmp_path):
    (tmp_path / "small_actor_model.pt").write_bytes(b"not a checkpoint")

    assert "small_actor_model.pt" in router_with(tmp_path).load_models()["small"]
