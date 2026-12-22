"""Export compact inference-only models from training checkpoints.

usage: python tools/export_actor_checkpoints.py --small A.pt --medium B.pt --large C.pt
Writes {small,medium,large}_actor_model.pt for the tiers given. The checkpoints come from the
3d-Bin-packing-StarCitizen repository. The older *_gnn_model.pt files here also work.
"""

import argparse
import hashlib
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
TIERS = ("small", "medium", "large")


def export_checkpoint(source, destination):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    actor_weights = checkpoint["actor_state_dict"]
    if "model_config" in checkpoint:
        compact = {"format_version": 4, "model_config": checkpoint["model_config"]}
    else:
        compact = {"format_version": 1, "node_feature_dim": 13, "hidden_dim": 128}
        for key, value in actor_weights.items():
            if key.endswith("conv1.lin.weight"):
                compact["node_feature_dim"] = value.shape[1]
            elif key.endswith("score_head.0.weight"):
                compact["hidden_dim"] = value.shape[1]
    compact["actor_state_dict"] = actor_weights
    compact["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    for key in ("episode", "iteration"):
        if key in checkpoint:
            compact[key] = checkpoint[key]
    torch.save(compact, destination)
    print(f"{source.name} -> {destination.name} ({destination.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for tier in TIERS:
        parser.add_argument(f"--{tier}", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    sources = {tier: getattr(args, tier) for tier in TIERS if getattr(args, tier) is not None}
    if not sources:
        parser.error("name at least one checkpoint")
    for tier, source in sources.items():
        export_checkpoint(source, ROOT / f"{tier}_actor_model.pt")


if __name__ == "__main__":
    main()
