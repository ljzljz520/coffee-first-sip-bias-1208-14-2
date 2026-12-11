"""Performance check: replay 3,000,000 choice records on two cores.

Usage: python3 benchmark.py [--json] [--n 3000000]
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pairtaste.engine import replay
from pairtaste.model import BallotLog, Flight

N_FLIGHTS = 8
INCOMPLETE_RATE = 0.02
TIME_LIMIT_S = 4.0


def pin_to_two_cores():
    try:
        os.sched_setaffinity(0, {0, 1})
    except (AttributeError, OSError):
        pass


def build_log(n, seed=20261211):
    rng = random.Random(seed)
    rand = rng.random
    log = BallotLog()
    keys = log.keys
    inc = log.incomplete_flights
    per_flight = n // N_FLIGHTS
    for fid in range(N_FLIGHTS):
        p_first = 0.55 + 0.05 * ((fid % 3) - 1)  # planted position bias
        base = fid << 2
        for _ in range(per_flight):
            if rand() < INCOMPLETE_RATE:
                inc.append(fid)
                continue
            order_bit = 1 if rand() < 0.5 else 0
            choice_bit = 0 if rand() < p_first else 1
            keys.append(base | (order_bit << 1) | choice_bit)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--n", type=int, default=3_000_000)
    args = ap.parse_args()

    pin_to_two_cores()

    t0 = time.perf_counter()
    log = build_log(args.n)
    t1 = time.perf_counter()

    flights = [Flight(i, f"bench-{i}", "same_pot", "A", "B")
               for i in range(N_FLIGHTS)]

    r0 = time.perf_counter()
    res = replay(log, [f.id for f in flights])
    r1 = time.perf_counter()
    res_swap = replay(log, [f.id for f in flights], swap=True)
    r2 = time.perf_counter()

    replay_s = r1 - r0
    swap_replay_s = r2 - r1
    ok = replay_s < TIME_LIMIT_S and swap_replay_s < TIME_LIMIT_S

    out = {
        "n": log.n_complete,
        "n_incomplete": log.n_incomplete,
        "load_s": t1 - t0,
        "replay_s": replay_s,
        "swap_replay_s": swap_replay_s,
        "limit_s": TIME_LIMIT_S,
        "ok": ok,
        "overall_pos_bias_pp": res["overall"]["pos_bias_pp"],
        "swap_pos_bias_pp": res_swap["overall"]["pos_bias_pp"],
    }
    if args.json:
        print(json.dumps(out))
    else:
        print(f"有效票 {out['n']:,} 张，漏喝票 {out['n_incomplete']:,} 张")
        print(f"装箱载入 {out['load_s']:.3f} s（不计入回放耗时）")
        print(f"正放回放         {replay_s:.3f} s")
        print(f"杯位互换重放     {swap_replay_s:.3f} s")
        print(f"整体座次偏好     {out['overall_pos_bias_pp']:+.2f} pp"
              f"（互换重放后 {out['swap_pos_bias_pp']:+.2f} pp，应一致）")
        print("达标（< 4 s）" if ok else "未达标（>= 4 s）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
