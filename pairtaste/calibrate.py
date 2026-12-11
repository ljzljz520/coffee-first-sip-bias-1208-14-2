"""Calibration of the acceptable preference-difference range for the
bitter control pair, from independent paired-tasting panels."""

from .engine import replay
from .model import BallotLog, Flight
from .simulate import simulate_group


def calibrate_control_range(params, n_panels=64, ballots_per_panel=4000,
                            seed=913_001):
    """Run independent panels of the control formulation and derive the
    range its debiased preference difference is expected to fall into."""
    flight = Flight(0, "calibration", "control", "正常杯", "偏苦杯")
    diffs = []
    for p in range(n_panels):
        log = BallotLog()
        simulate_group(log, flight, ballots_per_panel, params.delta, params,
                       seed + p, taster_prefix="cal")
        row = replay(log, [flight.id])["flights"][0]
        diffs.append(row["diff_pp"])

    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    std = var ** 0.5
    lo, hi = mean - 4.0 * std, mean + 4.0 * std
    return {
        "lo": lo,
        "hi": hi,
        "mean": mean,
        "std": std,
        "n_panels": n_panels,
        "ballots_per_panel": ballots_per_panel,
    }
