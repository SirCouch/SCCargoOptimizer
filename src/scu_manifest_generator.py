"""Cargo box definitions and manifest expansion."""

# SCU Container Definitions
SCU_DEFINITIONS = {
    "1 SCU": {"dimensions": [1, 1, 1], "volume": 1, "weight": 10},
    "2 SCU": {"dimensions": [2, 1, 1], "volume": 2, "weight": 20},
    "4 SCU": {"dimensions": [2, 2, 1], "volume": 4, "weight": 40},
    "8 SCU": {"dimensions": [2, 2, 2], "volume": 8, "weight": 80},
    "16 SCU": {"dimensions": [2, 4, 2], "volume": 16, "weight": 160},
    "24 SCU": {"dimensions": [2, 6, 2], "volume": 24, "weight": 240},
    "32 SCU": {"dimensions": [2, 8, 2], "volume": 32, "weight": 320}
}


def manifest_to_item_list(manifest):
    """
    Expand manifest rows into one (width, length, height, weight, priority) tuple per box.

    Boxes come out in packing order: unload priority first, then largest first within a
    priority. Priority must lead, because a box packed early can take the space by the
    door that a box unloaded sooner needs.
    """
    item_list = []
    for entry in manifest:
        definition = SCU_DEFINITIONS[entry["scu_type"]]
        width, length, height = (float(value) for value in definition["dimensions"])
        item = (width, length, height, float(definition["weight"]), entry["priority"])
        item_list.extend([item] * entry["quantity"])
    item_list.sort(key=lambda item: (item[4], -(item[0] * item[1] * item[2])))
    return item_list
