"""Benchmark the current gossip fanout plan at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gossipplan import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.8
SIZE_MAX = 256


def make_workload(scale):
    groups = 10 if scale == "small" else 24
    rng = random.Random(20261119)
    samples = []
    for index in range(groups):
        name = "p-%02d" % (index + 1)
        peers = 8 if scale == "small" else 40 + rng.randrange(0, 33)
        members = sorted(rng.sample(range(1000, 9999), peers))
        samples.append({"group": name, "peers": peers, "members": members})
    queries = [{"group": row["group"]} for row in samples]
    truth = [{"peers": row["peers"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    scores = []
    for pred, real in zip(preds, truth):
        peers = real["peers"]
        fanout = max(1, min(peers, int(pred)))
        rounds = int(math.ceil(math.log(peers) / math.log(fanout + 1)))
        rounds_score = min(1.0, 3.0 / rounds)
        fanout_score = min(1.0, 4.0 / fanout)
        scores.append(0.5 * rounds_score + 0.5 * fanout_score)
    return sum(scores) / len(scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description="gossip fanout benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s groups=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())