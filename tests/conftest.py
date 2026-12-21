import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def ships():
    """{ship name: cargo grids} for every ship in the app."""
    data = json.loads((ROOT / "ships_cargo_grids.json").read_text(encoding="utf-8"))
    return {ship["name"]: ship["grids"] for ship in data["ships"]}


@pytest.fixture(scope="session")
def router():
    """The router with the real bundled models."""
    from ensemble_inference import EnsembleRouter

    router = EnsembleRouter(base_dir=ROOT, checkpoint_dir=".")
    assert router.load_models() == {}
    return router
