"""What the placement models see: a graph of the load plus features of every legal placement.

The older models see free regions only, in raw units, for one preset box. These see where each
possible placement would put which box, because that decides what still fits afterwards. All
inputs are dimensionless and bounded.

Copied from the training repository. Any change here changes what the models see.
"""

from types import SimpleNamespace

import numpy as np

from .placement_env import EPS, contact_areas

NODE_CONTAINER, NODE_PLACED, NODE_ITEM, NODE_MER, NODE_SHIP = range(5)
(EDGE_SHIP_GRID, EDGE_GRID_GRID, EDGE_GRID_PLACED, EDGE_GRID_MER, EDGE_ITEM_GRID,
 EDGE_ITEM_MER, EDGE_PLACED_PLACED, EDGE_MER_PLACED, EDGE_MER_MER) = range(9)
EDGE_KINDS = 9
NODE_DIM = 23
ACTION_DIM = 34
GLOBAL_DIM = 19
SCU_VOLUME_INDEX = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 24: 5, 32: 6}
MAX_WEIGHT = 320.0


def _log_size(values):
    return np.log1p(values) / 3.0


def _grid_facts(env, grid):
    """Regions of one grid and what they touch; kept until the grid changes."""
    if grid not in env.grid_facts:
        placed = np.flatnonzero(env.box_grid == grid)
        boxes = env.boxes[placed]
        mers = np.asarray([[getattr(mer, k) for k in ("x1", "y1", "z1", "x2", "y2", "z2")]
                           for mer in env.mer_managers[grid].mers], dtype=float).reshape(-1, 6)
        mer_pairs = np.nonzero(np.triu((contact_areas(mers, mers)[0] > EPS).all(-1), 1))
        mer_box = np.nonzero(contact_areas(mers, boxes)[1].sum(-1) > 0)
        env.grid_facts[grid] = SimpleNamespace(
            placed=placed, mers=mers, mer_pairs=mer_pairs, mer_box=(mer_box[0], placed[mer_box[1]]))
    return env.grid_facts[grid]


def build_action_graph(env):
    """Return numpy arrays; "placement" rows are what PlacementEnv.place takes."""
    grid_dims = np.asarray([spec["dims"] for spec in env.grids], dtype=float)
    grid_count = len(grid_dims)
    ship_volume = max(env.total_ship_volume, 1e-9)
    grid_volume = np.maximum(np.asarray(env.grid_volumes, dtype=float), 1e-9)
    fill = np.asarray(env._grid_placed_vol, dtype=float) / grid_volume
    levels = np.unique([item[4] for item in env.cargo_manifest]) if env.cargo_manifest else np.zeros(1)

    def urgency(priority):
        return np.searchsorted(levels, priority) / max(len(levels) - 1, 1)

    items = np.asarray(list(env.remaining), dtype=float).reshape(-1, 5)
    item_count = np.asarray([len(indices) for indices in env.remaining.values()], dtype=float)
    item_volume = items[:, :3].prod(1)
    demand = item_volume * item_count / ship_volume
    rank = urgency(items[:, 4])

    # Whole-ship summary: demand by container type, then supply.
    shares, counts = np.zeros(7), np.zeros(7)
    for volume, share, count in zip(item_volume, demand, item_count):
        index = SCU_VOLUME_INDEX.get(int(volume)) if float(volume).is_integer() else None
        if index is not None:
            shares[index] += share
            counts[index] += count
    free = 1.0 - float(fill @ grid_volume) / ship_volume
    global_attr = np.concatenate([shares, _log_size(counts), [
        demand.sum(), free, free - demand.sum(), len(np.unique(rank)) / 4.0, _log_size(item_count.sum())]])

    blocks = []

    def add(kind, count):
        block = np.zeros((count, NODE_DIM))
        block[:, kind] = 1.0
        blocks.append(block)
        return block

    ship = add(NODE_SHIP, 1)
    ship[0, 14] = 1.0 - free
    node = add(NODE_CONTAINER, grid_count)
    node[:, 8:11] = 1.0
    node[:, 11:14] = _log_size(grid_dims)
    node[:, 14], node[:, 15] = grid_volume / ship_volume, fill
    grid_node = 1 + np.arange(grid_count)
    edges, kinds = [], []

    def connect(source, target, kind):
        source, target = np.asarray(source, dtype=np.int64), np.asarray(target, dtype=np.int64)
        if source.size:
            edges.append(np.stack([np.concatenate([source, target]), np.concatenate([target, source])]))
            kinds.append(np.full(2 * source.size, kind, dtype=np.int64))

    connect(np.zeros(grid_count), grid_node, EDGE_SHIP_GRID)
    left, right = np.triu_indices(grid_count, 1)
    connect(grid_node[left], grid_node[right], EDGE_GRID_GRID)

    placement, contact = env.legal_placements()
    group = placement[:, 0].astype(np.int64)
    item_node = 1 + grid_count + np.arange(len(items))
    node = add(NODE_ITEM, len(items))
    if len(items):
        node[:, 11:14] = _log_size(items[:, :3])
        node[:, 14] = item_volume / ship_volume
        node[:, 16] = items[:, 3] / MAX_WEIGHT
        node[:, 17] = rank
        node[:, 20] = _log_size(item_count)
        node[:, 21] = np.bincount(group, minlength=len(items)) > 0
        node[:, 22] = demand
    left, right = np.meshgrid(item_node, grid_node, indexing="ij")
    connect(left.ravel(), right.ravel(), EDGE_ITEM_GRID)

    facts = [_grid_facts(env, grid) for grid in range(grid_count)]
    boxes, box_grid = env.boxes, env.box_grid
    first_placed = 1 + grid_count + len(items)
    node = add(NODE_PLACED, len(boxes))
    if len(boxes):
        extent = boxes[:, 3:] - boxes[:, :3]
        node[:, 5:8] = boxes[:, :3] / grid_dims[box_grid]
        node[:, 8:11] = extent / grid_dims[box_grid]
        node[:, 11:14] = _log_size(extent)
        node[:, 14] = extent.prod(1) / grid_volume[box_grid]
        node[:, 16] = env.box_weight / MAX_WEIGHT
        node[:, 17] = np.where(env.box_blocker, 0.0, urgency(env.box_priority))
        node[:, 18], node[:, 19] = env.box_blocker, env.box_supports
        connect(grid_node[box_grid], first_placed + np.arange(len(boxes)), EDGE_GRID_PLACED)
        left, right = env.touching_pairs
        connect(first_placed + left, first_placed + right, EDGE_PLACED_PLACED)

    mer_boxes = np.concatenate([fact.mers for fact in facts])
    mer_grid = np.repeat(np.arange(grid_count), [len(fact.mers) for fact in facts])
    mer_start = np.cumsum([0] + [len(fact.mers) for fact in facts])
    first_mer = first_placed + len(boxes)
    node = add(NODE_MER, len(mer_boxes))
    mer_extent = mer_boxes[:, 3:] - mer_boxes[:, :3]
    mer_volume = mer_extent.prod(1)
    if len(mer_boxes):
        node[:, 5:8] = mer_boxes[:, :3] / grid_dims[mer_grid]
        node[:, 8:11] = mer_extent / grid_dims[mer_grid]
        node[:, 11:14] = _log_size(mer_extent)
        node[:, 14] = mer_volume / grid_volume[mer_grid]
        mer_node = first_mer + np.arange(len(mer_boxes))
        connect(grid_node[mer_grid], mer_node, EDGE_GRID_MER)
        long, short = items[:, :2].max(1)[:, None], items[:, :2].min(1)[:, None]
        fits = ((mer_extent[:, :2].max(1) >= long - EPS) & (mer_extent[:, :2].min(1) >= short - EPS)
                & (mer_extent[:, 2] >= items[:, 2:3] - EPS))
        left, right = np.nonzero(fits)
        connect(item_node[left], mer_node[right], EDGE_ITEM_MER)
        left, right = (np.concatenate([fact.mer_pairs[side] + start for fact, start in zip(facts, mer_start)]) for side in range(2))
        connect(mer_node[left], mer_node[right], EDGE_MER_MER)
        if len(boxes):
            left = np.concatenate([fact.mer_box[0] + start for fact, start in zip(facts, mer_start)])
            right = np.concatenate([fact.mer_box[1] for fact in facts])
            connect(mer_node[left], first_placed + right, EDGE_MER_PLACED)

    attr = np.zeros((len(placement), ACTION_DIM))
    region = grid = np.zeros(0, dtype=np.int64)
    if len(placement):
        grid = placement[:, 1].astype(np.int64)
        low, high = placement[:, 3:6], placement[:, 6:9]
        size, dims = high - low, grid_dims[grid]
        # The tightest empty region that contains the box describes the slack.
        region = np.zeros(len(placement), dtype=np.int64)
        for index, fact in enumerate(facts):
            rows = np.flatnonzero(grid == index)
            if len(rows):
                inside = ((fact.mers[None, :, :3] <= low[rows, None] + EPS) & (fact.mers[None, :, 3:] >= high[rows, None] - EPS)).all(-1)
                volume = mer_volume[mer_start[index]:mer_start[index + 1]]
                region[rows] = mer_start[index] + np.where(inside, volume[None], np.inf).argmin(1)
        faces = np.concatenate([size[:, [1, 0, 0]] * size[:, [2, 2, 1]]] * 2, axis=1)
        total = (contact * faces).sum(1) / faces.sum(1)
        slack = mer_extent[region] - size
        attr[:, 0] = placement[:, 2]
        attr[:, 1:4] = low / dims
        attr[:, 4:7] = (dims - high) / dims
        attr[:, 7:10] = slack / dims
        attr[:, 10] = size.prod(1) / mer_volume[region]
        attr[:, 11] = mer_volume[region] / grid_volume[grid]
        attr[:, 12] = size.prod(1) / ship_volume
        attr[:, 13:19] = contact
        attr[:, 19] = total
        if len(boxes):
            for index, fact in enumerate(facts):
                for priority in np.unique(items[group[grid == index], 4]):
                    alike = fact.placed[~env.box_blocker[fact.placed] & (env.box_priority[fact.placed] == priority)]
                    rows = np.flatnonzero((grid == index) & (items[group, 4] == priority))
                    if len(alike):
                        attr[rows, 20] = contact_areas(placement[rows, 3:9], boxes[alike])[1].sum((1, 2)) / faces[rows].sum(1)
        attr[:, 21] = size[:, 0] == size[:, 1]
        attr[:, 22] = fill[grid]
        attr[:, 23] = np.argsort(np.argsort(-total, kind="stable"), kind="stable") / max(len(total) - 1, 1)
        attr[:, 24] = (slack < EPS).sum(1) / 3.0
        attr[:, 25] = items[group, 3] / MAX_WEIGHT
        attr[:, 26] = rank[group]
        # Remaining demand this box would constrain: by delivery order in Y, and
        # by weight, because heavier cargo can never rest on it.
        attr[:, 27] = (demand[None] * (rank[None] < rank[group][:, None])).sum(1)
        attr[:, 28] = (demand[None] * (rank[None] > rank[group][:, None])).sum(1)
        attr[:, 29] = (demand[None] * (items[None, :, 3] > items[group, 3][:, None])).sum(1)
        attr[:, 30] = group == 0
        attr[:, 31] = _log_size(item_count[group])
        attr[:, 32] = _log_size(np.bincount(group, minlength=len(items))[group]) / 2.0
        attr[:, 33] = _log_size(float(len(placement))) / 2.0

    return {
        "x": np.concatenate(blocks).astype(np.float32),
        "edge_index": np.concatenate(edges, axis=1).astype(np.int32),
        "edge_kind": np.concatenate(kinds).astype(np.uint8),
        "global_attr": global_attr.astype(np.float32)[None],
        "action_attr": attr.astype(np.float32),
        "action_item": item_node[group].astype(np.int32),
        "action_mer": (first_mer + region).astype(np.int32),
        "action_grid": grid_node[grid].astype(np.int32),
        "placement": placement,
    }
