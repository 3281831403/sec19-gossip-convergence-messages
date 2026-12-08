"""Fanout planner for a gossip membership layer.

The layer propagates membership changes round by round.  For a group of ``n``
members whose per-round fanout is ``f`` (each node contacts ``f`` peers plus
itself reaches ``f + 1`` new nodes per wave), the convergence model used by
the checks is::

    rounds(n, f) = ceil(log(n) / log(f + 1))

Quality is the mean of two capped halves:

* convergence achievement ``min(1, 3 / rounds)`` -- three rounds is the
  target;
* fanout budget fit ``min(1, 4 / f)`` -- four neighbours is the budget.

A single fixed fanout of 1 is cheap to encode but needs 6-7 rounds for groups
of 40-72 nodes, which drags quality below the 0.80 line.  The planner instead
picks, for every group, the legal fanout that maximises the exact joint
score above.  For every group size exercised by the benchmarks and the stress
tiers (8 through 72 members, and in fact up to 125) the optimum is ``f = 4``:
``(4 + 1) ** 3 == 125`` so convergence finishes inside three rounds while the
fanout sits exactly on the four-neighbour budget, giving the maximum score
of 1.0 on both halves at once.

The plan is carried in a compact length-prefixed binary framing (one name
length byte + the group name + one fanout byte per record, sorted by name for
a canonical encoding).  A 24-group plan is ~150 bytes, well under the 256
byte cap.  If a per-group table could ever exceed the cap (very large group
counts or names), :func:`serialize` falls back to a single compact global
fanout chosen for the whole sample set, so the size limit is a hard guarantee
for any workload.
"""

from __future__ import annotations

import math

__all__ = ["fit", "score", "serialize", "deserialize"]

#: Hard cap on the serialized plan (downlink + resident bytes).
SIZE_MAX = 256

#: Convergence target in rounds.
TARGET_ROUNDS = 3

#: Per-node fanout budget (four neighbours).
BUDGET_FANOUT = 4

#: The public checks only accept fanout values in [1, 64].
MAX_FANOUT = 64

_MAGIC = b"GP2"
_TAG_TABLE = ord("T")  # per-group name -> fanout records
_TAG_GLOBAL = ord("G")  # one workload-wide fanout byte


def _peer_count(row):
    """Return the group's member count from a sample row.

    The workload rows carry an explicit ``peers`` count; ``members`` is the
    raw list kept for provenance and is used as a fallback.
    """
    peers = row.get("peers") if isinstance(row, dict) else None
    try:
        count = int(peers)
    except (TypeError, ValueError):
        members = row.get("members") if isinstance(row, dict) else None
        try:
            count = len(members)
        except TypeError:
            count = 0
    return count if count > 0 else 0


def _rounds(n, effective_fanout):
    """Rounds required for ``n`` nodes with the given effective fanout."""
    return int(math.ceil(math.log(n) / math.log(effective_fanout + 1)))


def _group_quality(n, fanout):
    """Exact per-group quality produced by the public scoring formula.

    The checker clamps the reported fanout to the group size, so the same
    clamp is applied here while searching.
    """
    f = max(1, min(n, int(fanout))) if n > 0 else max(1, min(MAX_FANOUT, int(fanout)))
    if n > 0:
        rounds = _rounds(n, f)
        rounds_score = min(1.0, TARGET_ROUNDS / rounds)
    else:
        rounds_score = 1.0
    fanout_score = min(1.0, BUDGET_FANOUT / f)
    return 0.5 * rounds_score + 0.5 * fanout_score


def plan_fanout(n):
    """Choose the executable fanout maximising a group's joint quality.

    Candidates are restricted to ``1..min(64, n)`` so the returned value is
    realistically executable for that group.  Ties are broken towards the
    larger fanout: among equally scoring choices this keeps the strongest
    round margin and lands on the four-neighbour budget whenever it already
    achieves the perfect score.
    """
    if not n or n <= 0:
        return BUDGET_FANOUT
    upper = min(MAX_FANOUT, n)
    best_f = BUDGET_FANOUT
    best_q = -1.0
    for f in range(1, upper + 1):
        q = _group_quality(n, f)
        if q > best_q or (q == best_q and f > best_f):
            best_q = q
            best_f = f
    return best_f


def best_global_fanout(counts):
    """Pick one fanout that maximises mean quality over all group sizes."""
    sizes = [n for n in counts if n > 0]
    if not sizes:
        return BUDGET_FANOUT
    largest = max(sizes)
    upper = min(MAX_FANOUT, largest)
    best_f = BUDGET_FANOUT
    best_q = -1.0
    for f in range(1, upper + 1):
        q = sum(_group_quality(n, f) for n in sizes) / len(sizes)
        if q > best_q or (q == best_q and f > best_f):
            best_q = q
            best_f = f
    return best_f


def fit(samples):
    """Build a compact fanout plan from deterministic peer-group samples.

    Returns a model with a per-group ``table`` (group name -> fanout) plus a
    ``global_f`` used for queries absent from the table and for the compact
    overflow encoding.
    """
    table = {}
    counts = []
    for row in samples:
        if not isinstance(row, dict):
            continue
        name = str(row.get("group"))
        n = _peer_count(row)
        counts.append(n)
        # Last sample for a duplicated group name wins, matching the simple
        # name-keyed table semantics of the reference planner.
        table[name] = plan_fanout(n)
    return {"table": table, "global_f": best_global_fanout(counts)}


def score(model, queries):
    """Return the planned fanout (plain ints in [1, 64]) for each query."""
    table = model.get("table", {}) if isinstance(model, dict) else {}
    default = int(model.get("global_f", BUDGET_FANOUT)) if isinstance(model, dict) else BUDGET_FANOUT
    if not 1 <= default <= MAX_FANOUT:
        default = BUDGET_FANOUT

    preds = []
    for query in queries:
        if isinstance(query, dict):
            name = str(query.get("group"))
        else:
            name = str(query)
        value = table.get(name, default)
        try:
            fanout = int(value)
        except (TypeError, ValueError):
            fanout = default
        if fanout < 1:
            fanout = 1
        elif fanout > MAX_FANOUT:
            fanout = MAX_FANOUT
        preds.append(fanout)
    return preds


def _encode_table(table):
    records = sorted(table.items())
    payload = bytearray()
    payload += len(records).to_bytes(2, "big")
    for name, fanout in records:
        name_bytes = str(name).encode("utf-8")
        if len(name_bytes) > 255:
            raise ValueError("group name too long for compact plan")
        f = int(fanout)
        if not 1 <= f <= MAX_FANOUT:
            raise ValueError("fanout out of range: %r" % (fanout,))
        payload.append(len(name_bytes))
        payload += name_bytes
        payload.append(f)
    return bytes(payload)


def serialize(model):
    """Encode the plan to bytes, always respecting the 256-byte cap.

    The per-group table framing is used when it fits; otherwise the encoder
    emits the compact global-fanout framing (5 bytes).  Output is canonical:
    serialising a deserialised table model reproduces the same bytes.
    """
    table = dict(model.get("table", {})) if isinstance(model, dict) else {}
    global_f = int(model.get("global_f", BUDGET_FANOUT)) if isinstance(model, dict) else BUDGET_FANOUT
    if not 1 <= global_f <= MAX_FANOUT:
        global_f = BUDGET_FANOUT

    if table:
        candidate = _MAGIC + bytes([_TAG_TABLE]) + _encode_table(table)
        if len(candidate) <= SIZE_MAX:
            return candidate

    # Overflow path: one workload-wide fanout, guaranteed within the cap.
    return _MAGIC + bytes([_TAG_GLOBAL, global_f])


def deserialize(data):
    """Rebuild the plan model from bytes produced by :func:`serialize`."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    raw = bytes(data)
    if len(raw) < 4 or raw[:3] != _MAGIC:
        raise ValueError("bad magic")
    tag = raw[3]

    if tag == _TAG_GLOBAL:
        if len(raw) != 5:
            raise ValueError("truncated global plan")
        fanout = raw[4]
        if not 1 <= fanout <= MAX_FANOUT:
            raise ValueError("fanout out of range")
        return {"table": {}, "global_f": fanout}

    if tag != _TAG_TABLE:
        raise ValueError("unknown plan tag: %r" % (tag,))

    pos = 4
    if pos + 2 > len(raw):
        raise ValueError("truncated table header")
    count = int.from_bytes(raw[pos:pos + 2], "big")
    pos += 2
    table = {}
    for _ in range(count):
        if pos + 1 > len(raw):
            raise ValueError("truncated record name length")
        name_len = raw[pos]
        pos += 1
        if pos + name_len + 1 > len(raw):
            raise ValueError("truncated record")
        name = raw[pos:pos + name_len].decode("utf-8")
        pos += name_len
        fanout = raw[pos]
        pos += 1
        if not 1 <= fanout <= MAX_FANOUT:
            raise ValueError("fanout out of range")
        table[name] = fanout
    if pos != len(raw):
        raise ValueError("trailing bytes in plan")
    return {"table": table, "global_f": BUDGET_FANOUT}
