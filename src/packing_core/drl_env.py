from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import torch
from torch_geometric.data import Data

from .box3d import Box3D, _integer_triplet
from .grid_utils import grid_blocked_volume, normalize_grids
from .mer_manager import MERManager

NODE_FEATURE_DIM = 13


def _both_ways(pairs):
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return np.concatenate((pairs, pairs[:, ::-1]))


class _RowBuffer:
    """Append-only 2-D array, so each step reuses earlier rows instead of rebuilding them."""

    def __init__(self, columns, dtype):
        self._data = np.empty((256, columns), dtype=dtype)
        self._count = 0

    @property
    def rows(self):
        return self._data[:self._count]

    def extend(self, rows):
        rows = np.asarray(rows, dtype=self._data.dtype).reshape(-1, self._data.shape[1])
        count = self._count + len(rows)
        if count > len(self._data):
            grown = np.empty((max(count, 2 * len(self._data)), self._data.shape[1]), self._data.dtype)
            grown[:self._count] = self.rows
            self._data = grown
        self._data[self._count:count] = rows
        self._count = count


@dataclass(frozen=True, slots=True)
class ResolvedAction:
    action_idx: int
    grid_idx: int
    mer_idx: int
    rotation: int
    position: tuple[int, int, int]
    dimensions: tuple[int, int, int]


class DRLBinPackingEnv:
    NODE_TYPE_CONTAINER = 0
    NODE_TYPE_PLACED = 1
    NODE_TYPE_ITEM = 2
    NODE_TYPE_MER = 3
    NODE_TYPE_SHIP = 4

    def __init__(self, grids_list, max_stack_weight=100000.0):
        self.grid_defs = normalize_grids(grids_list)
        self.grids = [
            {
                "dims": _integer_triplet(grid["dimensions"], "grid dimensions"),
                "name": grid["name"],
                "blocked": grid["blocked"],
            }
            for grid in self.grid_defs
        ]
        self.grids_list = [(grid["dims"], grid["name"]) for grid in self.grids]
        self.grid_bounding_volumes = [
            dims[0] * dims[1] * dims[2]
            for dims, _name in self.grids_list
        ]
        self.grid_blocked_volumes = [grid_blocked_volume(grid) for grid in self.grid_defs]
        self.grid_volumes = [
            max(0.0, bounding - blocked)
            for bounding, blocked in zip(self.grid_bounding_volumes, self.grid_blocked_volumes)
        ]
        self.total_ship_volume = sum(self.grid_volumes)
        self.max_stack_weight = max_stack_weight

        # Graph nodes are ordered: ship, grids, current box, placed boxes, free regions.
        ship_node, item_node = 0, 1 + len(self.grids)
        grid_nodes = range(1, item_node)
        self._placed_start = item_node + 1
        self._fixed_edges = _both_ways(
            [(ship_node, node) for node in grid_nodes]
            + list(combinations(grid_nodes, 2))
            + [(item_node, node) for node in grid_nodes]
        )

        self.cargo_manifest = []
        self.current_item_idx = 0
        self.current_item = None
        self.successful_placements = 0
        self.total_items = 0
        self._initialize_runtime_state()

    def _initialize_runtime_state(self):
        self.placed_items = []
        self.mer_managers = [MERManager(grid["dims"]) for grid in self.grids]
        self._cached_mers = None
        self._resolved_actions = {}
        self._grid_placed_vol = [0.0] * len(self.grids)
        self._grid_placed_count = [0] * len(self.grids)
        self._occupancy = [np.full(grid["dims"], -1, dtype=np.int32) for grid in self.grids]
        self._support_mask = [np.zeros(grid["dims"], dtype=np.bool_) for grid in self.grids]
        self._priority_y_bounds = [dict() for _grid in self.grids]
        self._placed_features = _RowBuffer(NODE_FEATURE_DIM, np.float32)
        self._placed_bounds = _RowBuffer(7, np.int64)  # grid, then low and high corners
        self._placed_edges = _RowBuffer(2, np.int64)

    def reset(self, cargo_manifest):
        self._initialize_runtime_state()
        self._seed_blockers()
        self.cargo_manifest = cargo_manifest
        self.current_item_idx = 0
        self.successful_placements = 0
        self.total_items = len(self.cargo_manifest)
        self.current_item = (
            self._get_item_features(self.cargo_manifest[0])
            if self.cargo_manifest else None
        )

    def _placement_record(self, box, weight, priority, grid_idx, is_blocker=False, supports=True):
        return {
            "box": box,
            "weight": float(weight),
            "priority": int(priority),
            "grid_idx": int(grid_idx),
            "x1": box.x1,
            "y1": box.y1,
            "z1": box.z1,
            "x2": box.x2,
            "y2": box.y2,
            "z2": box.z2,
            "is_blocker": bool(is_blocker),
            "supports": bool(supports),
        }

    def _seed_blockers(self):
        for grid_idx, grid in enumerate(self.grids):
            container = Box3D((0, 0, 0), grid["dims"])
            for blocker in grid.get("blocked", []):
                blocker_box = Box3D(blocker["position"], blocker["dimensions"])
                if not container.contains(blocker_box):
                    raise ValueError(
                        f"Blocked cuboid on grid '{grid['name']}' is outside the grid bounds: {blocker}"
                    )
                self._commit_box(
                    blocker_box,
                    weight=0.0,
                    priority=0,
                    grid_idx=grid_idx,
                    is_blocker=True,
                    supports=blocker.get("supports", True),
                )

    def _get_item_features(self, item_tuple):
        width, length, height, weight, priority = item_tuple
        dimensions = tuple(sorted(_integer_triplet((width, length, height), "item dimensions"), reverse=True))
        return {
            "dimensions": dimensions,
            "weight": float(weight),
            "priority": int(priority),
        }

    def _get_all_mers(self):
        if self._cached_mers is None:
            self._cached_mers = [
                {"grid_idx": grid_idx, "mer_idx": mer_idx, "box": mer}
                for grid_idx, manager in enumerate(self.mer_managers)
                for mer_idx, mer in enumerate(manager.mers)
            ]
        return self._cached_mers

    def _invalidate_action_caches(self):
        self._cached_mers = None
        self._resolved_actions = {}

    def _cache_placed_graph_entry(self, placed_idx):
        placed = self.placed_items[placed_idx]
        grid_idx = placed["grid_idx"]
        low = np.array((placed["x1"], placed["y1"], placed["z1"]))
        high = np.array((placed["x2"], placed["y2"], placed["z2"]))

        # Boxes touch when they meet on one axis and overlap on the other two.
        others = self._placed_bounds.rows
        other_low, other_high = others[:, 1:4], others[:, 4:7]
        overlap = (other_low < high) & (other_high > low)
        meet = (other_low == high) | (other_high == low)
        touching = (others[:, 0] == grid_idx) & (
            meet & overlap[:, [1, 2, 0]] & overlap[:, [2, 0, 1]]).any(axis=1)

        node = self._placed_start + placed_idx
        neighbours = [1 + grid_idx, *(self._placed_start + np.flatnonzero(touching))]
        self._placed_edges.extend(_both_ways([(node, neighbour) for neighbour in neighbours]))
        self._placed_bounds.extend([(grid_idx, *low, *high)])
        self._placed_features.extend([(
            self.NODE_TYPE_PLACED, *(high - low),
            placed["weight"], placed["priority"], grid_idx,
            0, 0, 0, 0, 0, 0,
        )])

    def _commit_box(self, box, weight, priority, grid_idx, is_blocker=False, supports=True):
        occupancy = self._occupancy[grid_idx]
        region = np.s_[box.x1:box.x2, box.y1:box.y2, box.z1:box.z2]
        if np.any(occupancy[region] != -1):
            raise ValueError("attempted to commit overlapping geometry")

        record = self._placement_record(
            box, weight, priority, grid_idx, is_blocker=is_blocker, supports=supports)
        placed_idx = len(self.placed_items)
        self.placed_items.append(record)
        occupancy[region] = placed_idx
        self._support_mask[grid_idx][region] = bool(supports)
        self._cache_placed_graph_entry(placed_idx)
        self.mer_managers[grid_idx].update(box)

        if not is_blocker:
            self.successful_placements += 1
            self._grid_placed_vol[grid_idx] += box.volume
            self._grid_placed_count[grid_idx] += 1
            bounds = self._priority_y_bounds[grid_idx].setdefault(int(priority), [box.y1, box.y1])
            bounds[0] = min(bounds[0], box.y1)
            bounds[1] = max(bounds[1], box.y1)

        self._invalidate_action_caches()
        return record

    def _commit_resolved(self, resolved):
        item = self.current_item
        box = Box3D(resolved.position, resolved.dimensions)
        self._commit_box(
            box,
            weight=item["weight"],
            priority=item["priority"],
            grid_idx=resolved.grid_idx,
        )
        return box

    def commit_action(self, action):
        """Commit a resolved inference action without reward or graph construction."""
        resolved = self._resolved_actions.get(int(action))
        if resolved is None:
            resolved = self._resolve_action(int(action))
        if resolved is None:
            return False, {"feasible": False, "error": "Action is not feasible"}

        self._commit_resolved(resolved)
        self._move_to_next_item()
        return self.current_item is None, {"feasible": True}

    def _move_to_next_item(self):
        self.current_item_idx += 1
        self._resolved_actions = {}
        if self.current_item_idx < len(self.cargo_manifest):
            self.current_item = self._get_item_features(self.cargo_manifest[self.current_item_idx])
        else:
            self.current_item = None

    def _check_priority_fast(self, y, priority, grid_idx):
        for placed_priority, (minimum_y, maximum_y) in self._priority_y_bounds[grid_idx].items():
            if priority < placed_priority and y > minimum_y:
                return False
            if priority > placed_priority and y < maximum_y:
                return False
        return True

    def _check_constraints_fast(
        self,
        position,
        dimensions,
        weight,
        priority,
        grid_idx,
        grid_dims=None,
        grid_items=None,
        enforce_priority=True,
    ):
        x, y, z = _integer_triplet(position, "position")
        width, length, height = _integer_triplet(dimensions, "dimensions")
        grid_width, grid_length, grid_height = self.grids[grid_idx]["dims"]
        x2, y2, z2 = x + width, y + length, z + height
        if x < 0 or y < 0 or z < 0 or x2 > grid_width or y2 > grid_length or z2 > grid_height:
            return False

        occupancy = self._occupancy[grid_idx]
        if np.any(occupancy[x:x2, y:y2, z:z2] != -1):
            return False

        if enforce_priority and not self._check_priority_fast(y, int(priority), grid_idx):
            return False

        if z > 0:
            supporting_cells = self._support_mask[grid_idx][x:x2, y:y2, z - 1]
            if supporting_cells.size == 0 or not bool(np.all(supporting_cells)):
                return False

            below_ids = np.unique(occupancy[x:x2, y:y2, :z])
            for placed_idx in below_ids:
                if placed_idx < 0:
                    continue
                placed = self.placed_items[int(placed_idx)]
                if placed["is_blocker"]:
                    continue
                placed_box = placed["box"]
                if placed_box.z2 <= z:
                    if placed["weight"] + weight > self.max_stack_weight:
                        return False
                    if weight > placed["weight"]:
                        return False
        return True

    def _candidate_anchors(self, bounds, item_dims, grid_idx, include_mers=False):
        width, length, height = item_dims
        xs = {bounds.x1, bounds.x2 - width}
        ys = {bounds.y1, bounds.y2 - length}
        zs = {bounds.z1, bounds.z2 - height, 0}

        for placed in self.placed_items:
            if placed["grid_idx"] != grid_idx:
                continue
            box = placed["box"]
            xs.update((box.x1 - width, box.x1, box.x2 - width, box.x2))
            ys.update((box.y1 - length, box.y1, box.y2 - length, box.y2))
            zs.update((box.z1 - height, box.z2))

        if include_mers:
            for mer in self.mer_managers[grid_idx].mers:
                if mer.can_fit(item_dims):
                    xs.update((mer.x1, mer.x2 - width))
                    ys.update((mer.y1, mer.y2 - length))
                    zs.update((mer.z1, mer.z2 - height))

        xs = sorted(x for x in xs if bounds.x1 <= x <= bounds.x2 - width)
        ys = sorted(y for y in ys if bounds.y1 <= y <= bounds.y2 - length)
        zs = sorted(z for z in zs if bounds.z1 <= z <= bounds.z2 - height)
        return product(xs, ys, zs)

    def _find_valid_anchor_in_mer(
        self,
        mer_box,
        item_dims,
        weight,
        priority,
        grid_idx,
        grid_dims=None,
        grid_items=None,
    ):
        dimensions = _integer_triplet(item_dims, "item dimensions")
        for position in self._candidate_anchors(mer_box, dimensions, grid_idx):
            if self._check_constraints_fast(
                position, dimensions, weight, priority, grid_idx, grid_dims=grid_dims):
                return position
        return None

    def _resolve_action(self, action):
        if self.current_item is None:
            return None
        all_mers = self._get_all_mers()
        action = int(action)
        mer_action, rotation = divmod(action, 2)
        if mer_action >= len(all_mers):
            return None

        mer_info = all_mers[mer_action]
        base_dims = self.current_item["dimensions"]
        dimensions = base_dims if rotation == 0 else (base_dims[1], base_dims[0], base_dims[2])
        mer = mer_info["box"]
        if not mer.can_fit(dimensions):
            return None

        position = mer.position
        if not self._check_constraints_fast(
            position,
            dimensions,
            self.current_item["weight"],
            self.current_item["priority"],
            mer_info["grid_idx"],
        ):
            position = self._find_valid_anchor_in_mer(
                mer,
                dimensions,
                self.current_item["weight"],
                self.current_item["priority"],
                mer_info["grid_idx"],
            )
        if position is None:
            return None
        return ResolvedAction(
            action_idx=action,
            grid_idx=mer_info["grid_idx"],
            mer_idx=mer_info["mer_idx"],
            rotation=rotation,
            position=tuple(position),
            dimensions=dimensions,
        )

    def get_feasibility_mask(self):
        all_mers = self._get_all_mers()
        if self.current_item is None or not all_mers:
            self._resolved_actions = {}
            return np.zeros(max(1, len(all_mers) * 2), dtype=np.bool_)

        mask = np.zeros(len(all_mers) * 2, dtype=np.bool_)
        self._resolved_actions = {}
        square_footprint = self.current_item["dimensions"][0] == self.current_item["dimensions"][1]
        for mer_action in range(len(all_mers)):
            base_action = mer_action * 2
            resolved = self._resolve_action(base_action)
            if resolved is not None:
                mask[base_action] = True
                self._resolved_actions[base_action] = resolved
            if square_footprint:
                if resolved is not None:
                    rotated = ResolvedAction(
                        action_idx=base_action + 1,
                        grid_idx=resolved.grid_idx,
                        mer_idx=resolved.mer_idx,
                        rotation=1,
                        position=resolved.position,
                        dimensions=resolved.dimensions,
                    )
                    mask[base_action + 1] = True
                    self._resolved_actions[base_action + 1] = rotated
                continue
            rotated = self._resolve_action(base_action + 1)
            if rotated is not None:
                mask[base_action + 1] = True
                self._resolved_actions[base_action + 1] = rotated
        return mask

    def find_candidate_placement(self, item_tuple, enforce_priority=True):
        width, length, height, weight, priority = item_tuple
        base = _integer_triplet((width, length, height), "item dimensions")
        rotations = [(base[0], base[1], base[2])]
        if base[0] != base[1]:
            rotations.append((base[1], base[0], base[2]))

        for grid_idx, grid in enumerate(self.grids):
            bounds = Box3D((0, 0, 0), grid["dims"])
            for rotation, dimensions in enumerate(rotations):
                if not bounds.can_fit(dimensions):
                    continue
                for position in self._candidate_anchors(bounds, dimensions, grid_idx, include_mers=True):
                    if self._check_constraints_fast(
                        position,
                        dimensions,
                        weight,
                        priority,
                        grid_idx,
                        enforce_priority=enforce_priority,
                    ):
                        return (
                            grid_idx,
                            position[0], position[1], position[2],
                            rotation,
                            dimensions[0], dimensions[1], dimensions[2],
                        )
        return None

    def _build_graph_state(self):
        """Describe the current step to the actor as a graph."""
        placed = self._placed_features.rows
        all_mers = self._get_all_mers()
        item_node = self._placed_start - 1
        mer_start = self._placed_start + len(placed)
        x = np.zeros((mer_start + len(all_mers), NODE_FEATURE_DIM), dtype=np.float32)

        x[0, 0] = self.NODE_TYPE_SHIP
        for grid_idx, grid in enumerate(self.grids):
            grid_volume = self.grid_volumes[grid_idx]
            width, length, height = grid["dims"]
            x[1 + grid_idx] = (
                self.NODE_TYPE_CONTAINER,
                width, length, height,
                self._grid_placed_count[grid_idx],
                self.total_items,
                self._grid_placed_vol[grid_idx] / grid_volume if grid_volume else 0.0,
                len(self.mer_managers[grid_idx].mers),
                width / length if length else 0.0,
                width / height if height else 0.0,
                length / height if height else 0.0,
                grid_volume / self.total_ship_volume if self.total_ship_volume else 0.0,
                grid_idx,
            )
        x[item_node, :6] = (
            self.NODE_TYPE_ITEM,
            *self.current_item["dimensions"],
            self.current_item["weight"],
            self.current_item["priority"],
        )
        x[self._placed_start:mer_start] = placed

        fitting = [
            set(manager.get_feasible_mers(self.current_item["dimensions"]))
            for manager in self.mer_managers
        ]
        mer_edges = []
        for node, mer_info in enumerate(all_mers, start=mer_start):
            mer, grid_idx = mer_info["box"], mer_info["grid_idx"]
            grid_volume = self.grid_volumes[grid_idx]
            x[node, :7] = (
                self.NODE_TYPE_MER,
                mer.width, mer.length, mer.height,
                mer.volume,
                grid_idx,
                mer.volume / grid_volume if grid_volume else 0.0,
            )
            mer_edges.append((1 + grid_idx, node))
            if mer_info["mer_idx"] in fitting[grid_idx]:
                mer_edges.append((item_node, node))

        edges = np.concatenate((self._fixed_edges, self._placed_edges.rows, _both_ways(mer_edges)))
        return Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edges.T.copy()),
            node_type=torch.from_numpy(x[:, 0].astype(np.int64)),
        )

    def mer_statistics(self):
        updates = sum(manager.update_count + 1 for manager in self.mer_managers)
        total = sum(manager.mer_count_total for manager in self.mer_managers)
        return {
            "max": max((manager.max_mer_count for manager in self.mer_managers), default=0),
            "average": total / updates if updates else 0.0,
            "current": sum(len(manager.mers) for manager in self.mer_managers),
        }
