"""Environment for the placement models, which pick the next box and its exact position.

The base environment fixes the packing order and offers one spot per empty region. Here any
remaining box may go next, at any position where it lines up with a wall or another box. The
packing rules are the base environment's.

Copied from the training repository (3d-Bin-packing-StarCitizen), like action_graph.py. The
models only work as tested if both describe a load exactly as they did in training.
"""

import numpy as np

from .box3d import Box3D
from .drl_env import DRLBinPackingEnv, _RowBuffer
from .mer_manager import MERManager

EPS = 1e-3


def contact_areas(a, b):
    """Shared face area between boxes [x1..z2]: low x, y, z then high x, y, z."""
    overlap = np.minimum(a[:, None, 3:], b[None, :, 3:]) - np.maximum(a[:, None, :3], b[None, :, :3])
    positive = np.clip(overlap, 0.0, None)
    area = positive[..., [1, 0, 0]] * positive[..., [2, 2, 1]]
    low = np.abs(a[:, None, :3] - b[None, :, 3:]) < EPS
    high = np.abs(a[:, None, 3:] - b[None, :, :3]) < EPS
    return overlap, np.concatenate([area * low, area * high], axis=-1)


class GridVoxels:
    """Whole-unit occupancy of one grid, so all positions are checked together."""

    def __init__(self, bounds, boxes, weights, blocker, supports):
        width, length, height = (int(v) for v in bounds)
        self.height = height
        solid = np.zeros((width, length, height), dtype=np.int32)
        tops = np.zeros((width, length, height + 1), dtype=np.int32)
        self.lightest = np.full((width, length, height + 1), np.inf)
        self.heaviest = np.full((width, length, height + 1), -np.inf)
        # A box can line up with where another starts or ends on each axis.
        self.starts = [np.zeros(size + 1, dtype=bool) for size in (width, length)]
        self.ends = [np.zeros(size + 1, dtype=bool) for size in (width, length)]
        for (x1, y1, z1, x2, y2, z2), weight, blocks, holds in zip(
                boxes.astype(int).tolist(), weights.tolist(), blocker.tolist(), supports.tolist()):
            solid[x1:x2, y1:y2, z1:z2] = 1
            if holds:
                tops[x1:x2, y1:y2, z2] = 1
            if not blocks:
                self.lightest[x1:x2, y1:y2, z2] = self.heaviest[x1:x2, y1:y2, z2] = weight
            self.starts[0][x1] = self.starts[1][y1] = self.ends[0][x2] = self.ends[1][y2] = True
        # Lightest and heaviest cargo at or below each height.
        np.minimum.accumulate(self.lightest, axis=2, out=self.lightest)
        np.maximum.accumulate(self.heaviest, axis=2, out=self.heaviest)
        self.solid = np.zeros((width + 1, length + 1, height + 1), dtype=np.int32)
        self.solid[1:, 1:, 1:] = solid.cumsum(0).cumsum(1).cumsum(2)
        self.tops = self._footprint_sums(tops)
        self.unstackable = {}

    @staticmethod
    def _footprint_sums(cells):
        sums = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1, cells.shape[2]), dtype=np.int32)
        sums[1:, 1:] = cells.cumsum(0).cumsum(1)
        return sums

    @staticmethod
    def _faces(slabs, size, wall):
        """Contact on the low and high side of one axis (first); the walls count fully."""
        layers = np.full((len(slabs) + 1, *slabs.shape[1:]), wall, dtype=np.int32)
        layers[1:-1] = slabs[1:] - slabs[:-1]
        return layers[:-size - 1], layers[size + 1:]

    def positions(self, dims, weight, max_stack_weight):
        """Legal positions of one oriented box, priority aside, and how much of each face touches."""
        w, l, h = (int(v) for v in dims)
        lattice = self.height - h + 1
        if weight not in self.unstackable:
            self.unstackable[weight] = self._footprint_sums(
                ((weight > self.lightest) | (weight + self.heaviest > max_stack_weight)).astype(np.int32))

        def footprint(sums):
            across = sums[w:, :, :lattice] - sums[:-w, :, :lattice]
            return across[:, l:] - across[:, :-l]

        across = self.solid[w:] - self.solid[:-w]
        by_height = across[:, l:] - across[:, :-l]
        legal = by_height[:, :, h:] == by_height[:, :, :-h]
        held = footprint(self.tops) >= 0.99 * w * l
        held[:, :, 0] = True
        legal &= held & (footprint(self.unstackable[weight]) == 0)
        for axis, size in enumerate((w, l)):
            aligned = self.ends[axis][:len(legal) if axis == 0 else legal.shape[1]] | self.starts[axis][size:]
            aligned[0] = aligned[-1] = True
            legal &= aligned[:, None, None] if axis == 0 else aligned[None, :, None]
        x, y, z = np.nonzero(legal)
        if not len(x):
            return None
        by_length = across[:, :, h:] - across[:, :, :-h]
        along = self.solid[:, l:] - self.solid[:, :-l]
        by_width = along[:, :, h:] - along[:, :, :-h]
        contact = np.empty((len(x), 6))
        faces = np.asarray([l * h, w * h, w * l] * 2, dtype=float)
        low, high = self._faces(by_width, w, l * h)
        contact[:, 0], contact[:, 3] = low[x, y, z], high[x, y, z]
        low, high = self._faces(by_length.swapaxes(0, 1), l, w * h)
        contact[:, 1], contact[:, 4] = low[y, x, z], high[y, x, z]
        low, high = self._faces(np.moveaxis(by_height, 2, 0), h, w * l)
        contact[:, 2], contact[:, 5] = low[z, x, y], high[z, x, y]
        corner = np.stack([x, y, z], axis=1).astype(float)
        return np.concatenate([corner, corner + np.asarray(dims, dtype=float)], axis=1), contact / faces


class OrderedMERManager(MERManager):
    """Lists the empty regions in the order they appear, as in training, not by size."""

    def _filter_redundant(self, boxes):
        kept = set(super()._filter_redundant(boxes))
        return [box for box in dict.fromkeys(boxes) if box in kept]


class PlacementEnv(DRLBinPackingEnv):
    def _initialize_runtime_state(self):
        super()._initialize_runtime_state()
        self.mer_managers = [OrderedMERManager(grid["dims"]) for grid in self.grids]
        self._touching = _RowBuffer(2, np.int64)

    def _cache_placed_graph_entry(self, placed_idx):
        """Note which boxes touch the new one, so the graph never compares all pairs again."""
        placed = self.placed_items[placed_idx]
        bounds = np.array([[placed[key] for key in ("x1", "y1", "z1", "x2", "y2", "z2")]])
        others = self._placed_bounds.rows
        same_grid = np.flatnonzero(others[:, 0] == placed["grid_idx"])
        contact = contact_areas(bounds, others[same_grid, 1:])[1].sum(-1)[0]
        self._touching.extend([(other, placed_idx) for other in same_grid[contact > 0]])
        self._placed_bounds.extend([(placed["grid_idx"], *bounds[0])])

    @property
    def touching_pairs(self):
        """Indices of placed boxes that share part of a face, sorted, as two arrays."""
        first, second = self._touching.rows.T
        order = np.lexsort((second, first))
        return first[order], second[order]

    def reset(self, cargo_manifest):
        super().reset(cargo_manifest)
        self.remaining = {}  # {box: [indices in the manifest]}, only the boxes offered so far
        self.placed_indices = []
        self._refresh()

    def offer(self, indices):
        """Make these boxes of the manifest available to the model."""
        for index in indices:
            self.remaining.setdefault(tuple(self.cargo_manifest[index]), []).append(index)
        self._refresh()

    def _refresh(self, changed_grid=None):
        # Positions in a grid stay valid until something is placed in it.
        if changed_grid is None:
            self._found, self._listed, self._voxels, self.grid_facts = {}, {}, {}, {}
        else:
            self.grid_facts.pop(changed_grid, None)  # filled by action_graph
            self._found, self._listed = (
                {key: value for key, value in known.items() if key[0] != changed_grid} for known in (self._found, self._listed))
            self._voxels.pop(changed_grid, None)
        records = self.placed_items
        self.boxes = self._placed_bounds.rows[:, 1:].astype(float)
        self.box_grid = self._placed_bounds.rows[:, 0].copy()
        self.box_weight = np.asarray([p["weight"] for p in records], dtype=float)
        self.box_priority = np.asarray([p["priority"] for p in records], dtype=float)
        self.box_blocker = np.asarray([p["is_blocker"] for p in records], dtype=bool)
        self.box_supports = np.asarray([p["supports"] for p in records], dtype=bool)

    def legal_placements(self):
        """Rows of (group, grid, rotated, x1, y1, z1, x2, y2, z2) and face contacts."""
        shapes = {}
        for group, item in enumerate(self.remaining):
            shapes.setdefault(item[:4], []).append((group, item[4]))
        labels, found = [], []
        for grid in range(len(self.grids)):
            for (width, length, height, weight), members in shapes.items():
                long, short = max(width, length), min(width, length)
                for rotated in ((0,) if long == short else (0, 1)):
                    dims = (short, long, height) if rotated else (long, short, height)
                    for group, priority in members:
                        key = (grid, dims, weight, priority)
                        if key not in self._listed:
                            self._listed[key] = self._list(grid, dims, weight, priority)
                        if self._listed[key] is not None:
                            labels.append((group, grid, rotated))
                            found.append(self._listed[key])
        if not found:
            return np.zeros((0, 9)), np.zeros((0, 6))
        rows = np.repeat(np.asarray(labels, dtype=float), [len(boxes) for boxes, _ in found], axis=0)
        return (np.concatenate([rows, np.concatenate([boxes for boxes, _ in found])], axis=1),
                np.concatenate([contact for _, contact in found]))

    def _list(self, grid, dims, weight, priority):
        """Positions offered for one oriented box in one grid, or None."""
        here = self.box_grid == grid
        if (grid, dims, weight) not in self._found:
            self._found[grid, dims, weight] = self._positions(
                grid, np.asarray(self.grids[grid]["dims"], dtype=float), np.asarray(dims, dtype=float), weight,
                self.boxes[here], self.box_weight[here], self.box_blocker[here], self.box_supports[here])
        found = self._found[grid, dims, weight]
        if found is None:
            return None
        boxes, contact, snug = found
        # Lower priority numbers need Y no greater than higher ones.
        cargo = here & ~self.box_blocker
        later, earlier = cargo & (self.box_priority > priority), cargo & (self.box_priority < priority)
        top = self.boxes[later, 1].min(initial=np.inf)
        bottom = self.boxes[earlier, 1].max(initial=-np.inf)
        keep = (boxes[:, 1] <= top) & (boxes[:, 1] >= bottom)
        # Prefer positions held in place on both horizontal axes.
        if (keep & snug).any():
            keep &= snug
        return (boxes[keep], contact[keep]) if keep.any() else None

    def _positions(self, grid, bounds, dims, weight, boxes, weights, blocker, supports):
        """Positions of one oriented shape in one grid that satisfy all but priority."""
        if (dims > bounds).any():
            return None
        if grid not in self._voxels:
            self._voxels[grid] = GridVoxels(bounds, boxes, weights, blocker, supports)
        found = self._voxels[grid].positions(dims, weight, self.max_stack_weight)
        if found is None:
            return None
        candidate, contact = found
        return candidate, contact, (contact[:, [0, 3]].max(1) > 0) & (contact[:, [1, 4]].max(1) > 0)

    def place(self, row):
        """Apply one row returned by legal_placements."""
        item = list(self.remaining)[int(row[0])]
        _width, _length, _height, weight, priority = item
        grid = int(row[1])
        box = Box3D(row[3:6].tolist(), (row[6:9] - row[3:6]).tolist())
        if not self._check_constraints_fast(box.position, box.dimensions, weight, priority, grid):
            raise ValueError("Placement violates the packing rules")
        self._commit_box(box, weight=weight, priority=priority, grid_idx=grid)
        indices = self.remaining[item]
        self.placed_indices.append(indices.pop(0))
        if not indices:
            del self.remaining[item]
        self._refresh(grid)
