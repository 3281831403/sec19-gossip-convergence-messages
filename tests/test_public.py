"""Public multi-objective checks for the gossip fanout planner.

Every check asserts the convergence quality and the serialized group table size
in the same run.  Keeping the raw member lists is exact but far too large;
forwarding to every peer fits easily but floods the group with messages, while
forwarding to one peer takes too many rounds.  Quality rewards three rounds or
fewer together with a fanout of four or less.
"""

from __future__ import annotations

import math
import random

from gossipplan import deserialize, fit, score, serialize

QUALITY_MIN = 0.8
SIZE_MAX = 256
GROUPS = 20


def make_workload(seed, groups=GROUPS):
    """Deterministic peer groups with member lists."""
    rng = random.Random(seed)
    samples = []
    for index in range(groups):
        name = "p-%02d" % (index + 1)
        peers = 40 + rng.randrange(0, 33)
        members = sorted(rng.sample(range(1000, 9999), peers))
        samples.append({"group": name, "peers": peers, "members": members})
    queries = [{"group": row["group"]} for row in samples]
    truth = [{"peers": row["peers"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """Half convergence rounds against the target, half fanout against the budget."""
    scores = []
    for pred, real in zip(preds, truth):
        peers = real["peers"]
        fanout = max(1, min(peers, int(pred)))
        rounds = int(math.ceil(math.log(peers) / math.log(fanout + 1)))
        rounds_score = min(1.0, 3.0 / rounds)
        fanout_score = min(1.0, 4.0 / fanout)
        scores.append(0.5 * rounds_score + 0.5 * fanout_score)
    return sum(scores) / len(scores)


def build(seed, groups=GROUPS):
    workload = make_workload(seed, groups)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, int) and 1 <= value <= 64 for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, groups=GROUPS):
    quality, size = build(seed, groups)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 111, "groups": 20},
    "small_group": {"seed": 112, "groups": 14},
    "large_group": {"seed": 113, "groups": 24},
    "even_group": {"seed": 114, "groups": 18},
    "odd_group": {"seed": 115, "groups": 22},
}


def test_baseline_fanout():
    assert_balanced(**CASES["baseline"])


def test_small_group():
    assert_balanced(**CASES["small_group"])


def test_large_group():
    assert_balanced(**CASES["large_group"])


def test_even_group():
    assert_balanced(**CASES["even_group"])


def test_odd_group():
    assert_balanced(**CASES["odd_group"])