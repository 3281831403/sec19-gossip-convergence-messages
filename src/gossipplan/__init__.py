"""Fanout planner for a gossip membership layer.

The layer uses one small fixed fanout for every peer group, which keeps the
plan compact and the per-round message count predictable.
"""

from __future__ import annotations

HEADER = "GP1\n"
FANOUT = 1


def fit(samples):
    """Plan the same fanout for every peer group."""
    table = {}
    for row in samples:
        table[str(row["group"])] = FANOUT
    return {"table": table}


def score(model, queries):
    """Return the planned fanout of each group."""
    table = model["table"]
    return [table.get(str(row["group"]), FANOUT) for row in queries]


def serialize(model):
    """Encode one fanout digit per group; the length is the memory cost."""
    lines = ["%s:%d" % (name, value) for name, value in sorted(model["table"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the fanout plan from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "GP1":
        raise ValueError("bad magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        name, value = line.split(":")
        table[name] = int(value)
    return {"table": table}