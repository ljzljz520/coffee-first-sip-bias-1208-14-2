"""Ground-truth simulator used to generate blind-tasting datasets.

Each taster scores both cups with a latent utility: sample quality plus a
boost for whichever cup is served first (position bias) plus noise.  The
preferred cup is the one with the higher utility.  A fraction of tasters
miss one cup; their ballots are logged as incomplete.
"""

import random
from dataclasses import dataclass

from .model import ORDER_AB, ORDER_BA, CHOICE_FIRST, CHOICE_SECOND


@dataclass(frozen=True)
class SimParams:
    sigma: float = 1.0          # tasting noise
    gamma: float = 0.30         # mean utility boost for the first-served cup
    tau: float = 0.10           # taster-to-taster spread of that boost
    delta: float = 0.65         # quality penalty of the bitter control sample
    p_incomplete: float = 0.02  # probability a taster misses one cup


def simulate_group(log, flight, n_ballots, effect_delta, params, seed,
                   p_ab=0.5, taster_prefix="sim"):
    """Append n_ballots simulated ballots for `flight` to `log`.

    effect_delta: quality penalty of sample B (0 => both cups from one pot).
    p_ab: fraction of ballots served with sample A first.
    """
    rng = random.Random(seed)
    gauss = rng.gauss
    rand = rng.random
    q_a = 0.0
    q_b = -effect_delta

    for i in range(n_ballots):
        order = ORDER_AB if rand() < p_ab else ORDER_BA
        if rand() < params.p_incomplete:
            missed = "first" if rand() < 0.5 else "second"
            log.append_incomplete(
                flight.id,
                {
                    "seq": len(log.incomplete_records),
                    "taster": f"{taster_prefix}-{flight.id}-{i}",
                    "flight_id": flight.id,
                    "order": "AB" if order == ORDER_AB else "BA",
                    "missed": missed,
                    "source": "sim",
                },
            )
            continue
        boost = gauss(params.gamma, params.tau)
        q_first, q_second = (q_a, q_b) if order == ORDER_AB else (q_b, q_a)
        u_first = q_first + boost + gauss(0.0, params.sigma)
        u_second = q_second + gauss(0.0, params.sigma)
        choice = CHOICE_FIRST if u_first > u_second else CHOICE_SECOND
        log.append_complete(flight.id, order, choice)
