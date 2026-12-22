"""Checkpoint loading and the inference packing loop."""
import torch

from scu_manifest_generator import SCU_DEFINITIONS, manifest_to_item_list
from .action_graph import build_action_graph
from .action_policy import PlacementActor, load_placement_actor
from .box3d import Box3D
from .drl_env import NODE_FEATURE_DIM, DRLBinPackingEnv
from .grid_utils import serialize_grids
from .models import ActorGNN
from .placement_env import PlacementEnv


def _actor_shape_from_weights(actor_weights, checkpoint):
    node_feature_dim = int(checkpoint.get("node_feature_dim", 13))
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    for key, value in actor_weights.items():
        if key.endswith("conv1.lin.weight"):
            node_feature_dim = value.shape[1]
        elif key.endswith("score_head.0.weight"):
            hidden_dim = value.shape[1]
    return node_feature_dim, hidden_dim


def load_trained_model(checkpoint_path, device=None):
    """
    Load an actor for inference, refusing any checkpoint that doesn't match it exactly.

    A partial match would leave some weights random, and the app would still appear to work.
    Returns a PlacementActor, or an ActorGNN for the older models.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_config" in checkpoint:
        actor = load_placement_actor(checkpoint)
        actor.to(torch.device(device or "cpu")).eval()
        return actor, checkpoint

    if "actor_state_dict" in checkpoint:
        actor_weights = checkpoint["actor_state_dict"]
    elif "state_dict" in checkpoint:
        actor_weights = checkpoint["state_dict"]
    else:
        actor_weights = checkpoint

    node_feature_dim, hidden_dim = _actor_shape_from_weights(actor_weights, checkpoint)
    if node_feature_dim != NODE_FEATURE_DIM:
        raise ValueError(
            f"model expects {node_feature_dim} input features, but this app provides {NODE_FEATURE_DIM}"
        )
    actor = ActorGNN(node_feature_dim=node_feature_dim, hidden_dim=hidden_dim)
    actor.load_state_dict(actor_weights)
    actor.to(torch.device(device or "cpu")).eval()
    return actor, checkpoint


def _find_repair_placement(env, item_tuple):
    found = env.find_candidate_placement(item_tuple, enforce_priority=True)
    if found is not None:
        return found, False
    found = env.find_candidate_placement(item_tuple, enforce_priority=False)
    return (found, True) if found is not None else (None, False)


def _skipped_item_info(item_idx, item_tuple):
    return {
        "item_idx": item_idx,
        "dims": list(item_tuple[:3]),
        "weight": item_tuple[3],
        "priority": item_tuple[4],
    }


def _apply_repair_placement(env, item_tuple, found):
    grid_idx, x, y, z, rotation, width, length, height = found
    box = Box3D((x, y, z), (width, length, height))
    env._commit_box(
        box,
        weight=item_tuple[3],
        priority=item_tuple[4],
        grid_idx=grid_idx,
    )
    return {
        "grid_idx": grid_idx,
        "grid_name": env.grids[grid_idx]["name"],
        "feasible_position": [x, y, z],
        "rotated_dims": [width, length, height],
        "rotation": rotation,
    }


def _record_repair(diagnostics, skipped_info, repair, reason, priority_relaxed=False):
    record = {
        **skipped_info,
        **repair,
        "reason": "placed_out_of_priority_order" if priority_relaxed else reason,
        "trigger_reason": reason,
        "priority_relaxed": priority_relaxed,
    }
    if priority_relaxed:
        record["note"] = "placed out of priority order"
        diagnostics["priority_relaxed_placements"].append(record)
    diagnostics["repaired_placements"].append(record)
    return record


def _model_device(actor):
    try:
        return next(actor.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _collapse_square_rotation_logits(logits):
    pairs = logits.reshape(-1, 2)
    best = torch.maximum(pairs[:, 0], pairs[:, 1])
    disabled = torch.full_like(best, float("-inf"))
    return torch.stack((best, disabled), dim=1).reshape(-1)


def _choose_action(actor, env):
    """Pick the actor's preferred placement, or None if no free region can take the box."""
    feasibility_mask = env.get_feasibility_mask()
    options = env._resolved_actions
    if not options:
        return None
    placements = {(option.grid_idx, option.position, option.dimensions) for option in options.values()}
    if len(placements) == 1:
        return next(iter(options))  # every choice leads to the same result, so skip the model

    logits = actor.action_logits(env._build_graph_state(), feasibility_mask)
    width, length, _height = env.current_item["dimensions"]
    if width == length:
        logits = _collapse_square_rotation_logits(logits)
    return int(torch.argmax(logits).item())


def _split_by_capacity(env):
    """
    Split the boxes into those the grids have room for, earliest deliveries first, and the rest.

    Shown everything at once, the model leaves a few boxes of nearly every delivery behind when
    a load is too big. Showing it the first part first keeps more deliveries whole.
    """
    first, rest, room = [], [], env.total_ship_volume
    for item_idx, (width, length, height, _weight, _priority) in enumerate(env.cargo_manifest):
        volume = width * length * height
        if volume <= room:
            first.append(item_idx)
            room -= volume
        else:
            rest.append(item_idx)
    return first, rest


def _place_with_model(actor, env, on_step):
    """
    Let a PlacementActor place boxes until no remaining box fits in delivery order.

    Returns True if every box the grids have room for was placed.
    """
    first, rest = _split_by_capacity(env)
    for item_indices in (first, rest):
        env.offer(item_indices)
        while env.remaining:
            if on_step is not None:
                on_step(len(env.placed_indices), env.total_items)
            state = build_action_graph(env)
            options = state["placement"]
            if len(options) == 0:
                break
            env.place(options[0 if len(options) == 1 else actor.choose(state)])
    return set(first).issubset(env.placed_indices)


def _place_rest(actor, env, cargo_manifest, already_placed, on_step):
    """
    Place the boxes that are still left, out of delivery order where nothing else fits.

    An older model picks a spot for each box first. A PlacementActor has already had its turn.
    Returns (diagnostics, indices of the boxes left behind).
    """
    diagnostics = {
        "missed_placements": [],
        "repaired_placements": [],
        "priority_relaxed_placements": [],
        "skipped_items": [],
    }
    skipped_indices = []
    # Boxes that didn't fit. Until something else is placed, an identical box won't fit either.
    no_fit = set()
    picks_spots = actor is not None and not isinstance(actor, PlacementActor)

    boxes_done = len(already_placed)
    for item_idx, item_tuple in enumerate(cargo_manifest):
        if item_idx in already_placed:
            continue
        if on_step is not None:
            on_step(boxes_done, len(cargo_manifest))
        boxes_done += 1

        action = None
        if picks_spots and item_tuple not in no_fit:
            action = _choose_action(actor, env)
        if action is not None:
            _done, info = env.commit_action(action)
            if info["feasible"]:
                no_fit.clear()
                continue

        found, priority_relaxed = None, False
        if item_tuple not in no_fit:
            found, priority_relaxed = _find_repair_placement(env, item_tuple)
        skipped_info = _skipped_item_info(item_idx, item_tuple)
        if found is not None:
            repair = _apply_repair_placement(env, item_tuple, found)
            no_fit.clear()
            if actor is not None or priority_relaxed:
                _record_repair(
                    diagnostics,
                    skipped_info,
                    repair,
                    reason="no_feasible_mer_action" if actor is not None else "search_only",
                    priority_relaxed=priority_relaxed,
                )
        else:
            no_fit.add(item_tuple)
            diagnostics["skipped_items"].append(skipped_info)
            skipped_indices.append(item_idx)
        env._move_to_next_item()
    return diagnostics, skipped_indices


def _layout_score(env, diagnostics):
    """
    Rank a finished layout by cargo volume.

    The first delivery comes first, so none of it stays behind if the other layout takes it. Then
    the layout with more cargo in delivery order wins, and on a tie, more of the earliest delivery.
    Boxes that the model left over don't count as in order.
    """
    aboard = dict.fromkeys(sorted({item[4] for item in env.cargo_manifest}), 0)
    for placed in env.placed_items:
        if not placed["is_blocker"]:
            aboard[placed["priority"]] += placed["box"].volume
    in_order = dict(aboard)
    for box in diagnostics["repaired_placements"]:
        width, length, height = box["dims"]
        in_order[box["priority"]] -= width * length * height
    first_delivery = next(iter(aboard.values()))
    return first_delivery, sum(in_order.values()), *in_order.values(), sum(aboard.values())


def _pack_one_by_one(actor, grids_list, cargo_manifest, on_step):
    """
    Place the boxes in the order of the manifest, with an older model or, with None, the search.

    Returns (environment, diagnostics, indices of the boxes left behind).
    """
    env = DRLBinPackingEnv(grids_list=grids_list)
    env.reset(cargo_manifest=cargo_manifest)
    return env, *_place_rest(actor, env, cargo_manifest, set(), on_step)


def _pack_with_model_or_search(actor, grids_list, cargo_manifest, on_step):
    """
    Pack with a PlacementActor, or with the built-in search if that does better.

    The search only runs when the model leaves out boxes that the grids have room for.
    Returns (environment, diagnostics, indices of the boxes left behind, True for the search).
    """
    env = PlacementEnv(grids_list=grids_list)
    env.reset(cargo_manifest=cargo_manifest)
    placed_all = _place_with_model(actor, env, on_step)
    placed = set(env.placed_indices)

    searched = None
    if not placed_all:
        keep_progress = None if on_step is None else lambda *_step: on_step(len(placed), len(cargo_manifest))
        searched = _pack_one_by_one(None, grids_list, cargo_manifest, keep_progress)
    by_model = env, *_place_rest(actor, env, cargo_manifest, placed, on_step)
    if searched is not None and _layout_score(*searched[:2]) > _layout_score(*by_model[:2]):
        return *searched, True
    return *by_model, False


@torch.inference_mode()
def pack_single_manifest(actor, grids_list, manifest, device=None, diagnose=False, on_step=None):
    """
    Pack a manifest, one box at a time.

    actor: the model that picks each placement. A PlacementActor also picks which box goes
        next, and the built-in search replaces its layout if that does better. The boxes left
        over are then placed out of delivery order where they fit. With None, the search
        places every box, so packing still works without a model.
    on_step: called as on_step(boxes_done, total_boxes) before each box. It can raise to
        stop packing.
    """
    if actor is not None:
        if device is not None and _model_device(actor) != torch.device(device):
            actor.to(device)
        actor.eval()

    cargo_manifest = manifest_to_item_list(manifest)
    if isinstance(actor, PlacementActor):
        env, diagnostics, skipped_indices, packed_by_search = _pack_with_model_or_search(
            actor, grids_list, cargo_manifest, on_step)
    else:
        env, diagnostics, skipped_indices = _pack_one_by_one(actor, grids_list, cargo_manifest, on_step)
        packed_by_search = actor is None

    placements = []
    for cargo_idx, placed in enumerate(
        (item for item in env.placed_items if not item.get("is_blocker")), start=1
    ):
        box = placed["box"]
        dimensions = list(box.dimensions)
        sorted_dimensions = sorted(dimensions, reverse=True)
        scu_type = next(
            (
                scu for scu, info in SCU_DEFINITIONS.items()
                if sorted_dimensions == sorted(info["dimensions"], reverse=True)
            ),
            None,
        )
        placements.append({
            "item_id": f"{scu_type}_{cargo_idx:03d}",
            "scu_type": scu_type or "Unknown",
            "position": list(box.position),
            "dimensions": dimensions,
            "priority": placed["priority"],
            "grid_idx": placed["grid_idx"],
            "grid_name": env.grids[placed["grid_idx"]]["name"],
        })

    unplaced_items = []
    for item_idx in skipped_indices:
        item = cargo_manifest[item_idx]
        sorted_dimensions = sorted(item[:3], reverse=True)
        scu_type = next(
            (
                scu for scu, info in SCU_DEFINITIONS.items()
                if sorted_dimensions == sorted(info["dimensions"], reverse=True)
            ),
            None,
        )
        if scu_type is not None:
            unplaced_items.append({
                "scu_type": scu_type,
                "priority": item[4],
                "item_idx": item_idx,
            })

    total_volume = sum(
        placed["box"].volume
        for placed in env.placed_items
        if not placed.get("is_blocker")
    )
    mer_stats = env.mer_statistics()
    result = {
        "success": True,
        "packed_by": "search" if packed_by_search else "model",
        "ship_grids": serialize_grids(env.grid_defs),
        "placements": placements,
        "unplaced_items": unplaced_items,
        "metrics": {
            "success_rate": env.successful_placements / env.total_items if env.total_items else 0.0,
            "volume_utilization": total_volume / env.total_ship_volume if env.total_ship_volume else 0.0,
            "items_placed": env.successful_placements,
            "total_items": env.total_items,
            "usable_volume": float(env.total_ship_volume),
            "blocked_volume": float(sum(env.grid_blocked_volumes)),
            "max_mer_count": mer_stats["max"],
            "average_mer_count": mer_stats["average"],
        },
    }
    if diagnose:
        result["diagnostics"] = diagnostics
    return result
