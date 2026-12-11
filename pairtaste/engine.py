"""Replay engine: aggregate a ballot log into preference statistics.

For each flight the log is split by serving order (which sample was in the
first cup position).  Averaging the two order conditions with equal weight
cancels the first/second-position bias; the difference between the two
conditions measures that bias.  `swap=True` replays the log with the cup
positions exchanged (sample labels swapped, physical positions untouched):
debiased sample rates mirror, the position-bias estimate is unchanged.
"""

from collections import Counter

LEAN_EPSILON_PP = 0.05


def replay(log, flight_ids, swap=False):
    counts = Counter(log.keys)
    incomplete = Counter(log.incomplete_flights)
    swap_bit = 1 if swap else 0

    rows = []
    total_first = 0
    total_n = 0
    for fid in flight_ids:
        base = fid << 2
        n = [0, 0]
        w_first = [0, 0]
        for order in (0, 1):
            src = base | ((order ^ swap_bit) << 1)
            c_first = counts.get(src, 0)
            c_second = counts.get(src | 1, 0)
            n[order] = c_first + c_second
            w_first[order] = c_first

        n_ab, n_ba = n
        rate_first_ab = w_first[0] / n_ab if n_ab else None
        rate_first_ba = w_first[1] / n_ba if n_ba else None

        # Sample A's win rate seen from each order condition.
        rates_a = []
        if n_ab:
            rates_a.append(w_first[0] / n_ab)          # A was first
        if n_ba:
            rates_a.append((n_ba - w_first[1]) / n_ba)  # A was second
        pref_a = sum(rates_a) / len(rates_a) if rates_a else None

        n_total = n_ab + n_ba
        pos_bias_pp = None
        if n_total:
            pos_bias_pp = ((w_first[0] + w_first[1]) / n_total - 0.5) * 100.0
            total_first += w_first[0] + w_first[1]
            total_n += n_total

        rows.append(
            {
                "id": fid,
                "n_ab": n_ab,
                "n_ba": n_ba,
                "n": n_total,
                "incomplete": incomplete.get(fid, 0),
                "rate_first_pos_ab": rate_first_ab,
                "rate_first_pos_ba": rate_first_ba,
                "pref_a": pref_a,
                "pref_b": (1.0 - pref_a) if pref_a is not None else None,
                "diff_pp": (2.0 * pref_a - 1.0) * 100.0 if pref_a is not None else None,
                "debiased": len(rates_a) == 2,
                "pos_bias_pp": pos_bias_pp,
            }
        )

    if total_n:
        overall_pos = (total_first / total_n - 0.5) * 100.0
        if overall_pos > LEAN_EPSILON_PP:
            lean = "first"
        elif overall_pos < -LEAN_EPSILON_PP:
            lean = "second"
        else:
            lean = "even"
    else:
        overall_pos = None
        lean = "even"

    return {
        "n_complete": log.n_complete,
        "n_incomplete": log.n_incomplete,
        "flights": rows,
        "overall": {"n": total_n, "pos_bias_pp": overall_pos, "lean": lean},
    }
