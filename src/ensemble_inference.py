from pathlib import Path
import os
import torch
from packing_core.grid_utils import total_usable_volume
from packing_core.utils import load_trained_model, pack_single_manifest


CHECKPOINT_DIR = "checkpoints"
TIERS = ("small", "medium", "large")


def tier_for_volume(usable_volume):
    """Name of the model trained for ships of this usable volume, in SCU."""
    if usable_volume <= 64:
        return "small"
    if usable_volume <= 256:
        return "medium"
    return "large"


def _checkpoint_candidates(base_path, checkpoint_dir, checkpoint_name):
    checkpoint_path = Path(checkpoint_name)
    if checkpoint_path.is_absolute():
        return [checkpoint_path]
    return [
        base_path / checkpoint_dir / checkpoint_path,
        base_path / checkpoint_path,
    ]


def _default_base_path(checkpoint_dir, probe_checkpoints):
    cwd = Path.cwd()
    project_root = Path(__file__).resolve().parent.parent
    if isinstance(probe_checkpoints, (str, Path)):
        probe_checkpoints = (probe_checkpoints,)
    for base_path in (cwd, cwd.parent, project_root):
        for probe_checkpoint in probe_checkpoints:
            if any(candidate.exists() for candidate in _checkpoint_candidates(
                    base_path, checkpoint_dir, probe_checkpoint)):
                return base_path
    return cwd


def _resolve_checkpoint(base_path, checkpoint_dir, checkpoint_name):
    candidates = _checkpoint_candidates(base_path, checkpoint_dir, checkpoint_name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class EnsembleRouter:
    """
    Packs each ship with the model trained for its size.

    The built-in placement search packs the ship instead if that model can't be loaded, or if
    the search does better. The search needs no model, and it packs better than a model
    trained for another size.
    """

    def __init__(self, small_ckpt="small_actor_model.pt", medium_ckpt="medium_actor_model.pt",
                 large_ckpt="large_actor_model.pt", base_dir=None, checkpoint_dir=CHECKPOINT_DIR,
                 device=None):
        requested_device = str(device or os.environ.get("SC_CARGO_MODEL_DEVICE", "cpu")).lower()
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            print("CUDA was requested but is unavailable; using CPU inference.")
            requested_device = "cpu"
        self.device = torch.device(requested_device)
        if self.device.type == "cpu":
            default_threads = min(4, os.cpu_count() or 1)
            cpu_threads = max(1, int(os.environ.get("SC_CARGO_CPU_THREADS", default_threads)))
            torch.set_num_threads(cpu_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        self._actors = {}
        self.load_errors = {}

        # Prefer the explicit checkpoints/ folder while keeping root-level
        # checkpoints as a fallback for older source trees and bundles.
        base_path = Path(base_dir) if base_dir is not None else _default_base_path(
            checkpoint_dir, (small_ckpt, medium_ckpt, large_ckpt))
        self.checkpoint_paths = {
            "small": _resolve_checkpoint(base_path, checkpoint_dir, small_ckpt),
            "medium": _resolve_checkpoint(base_path, checkpoint_dir, medium_ckpt),
            "large": _resolve_checkpoint(base_path, checkpoint_dir, large_ckpt),
        }

    def load_models(self):
        """Load every model now. Returns {tier: reason} for any that failed."""
        for tier in TIERS:
            self._load_actor(tier)
        return self.load_errors

    def _load_actor(self, tier):
        if tier not in self._actors and tier not in self.load_errors:
            try:
                self._actors[tier], _checkpoint = load_trained_model(
                    self.checkpoint_paths[tier], device=self.device)
            except Exception as exc:
                self.load_errors[tier] = f"{self.checkpoint_paths[tier].name}: {exc}"
                print(f"Warning: {tier} model unavailable: {self.load_errors[tier]}")
        return self._actors.get(tier)

    def route_manifest(self, ship_grids, manifest, diagnose=False, on_step=None):
        """
        Pack a manifest with the model for this ship's size, or the built-in search without it.

        result["routing"] says whose layout this is: "model" is the tier used (None for the
        search), "expected_model" is the tier for this ship, and "problem" is why that model
        couldn't be used. Without a problem, the search simply did better than the model.
        """
        tier = tier_for_volume(total_usable_volume(ship_grids))
        actor = self._load_actor(tier)
        result = pack_single_manifest(
            actor, ship_grids, manifest, device=self.device, diagnose=diagnose, on_step=on_step)
        result["routing"] = {
            "model": tier if result["packed_by"] == "model" else None,
            "expected_model": tier,
            "problem": self.load_errors.get(tier),
        }
        return result
