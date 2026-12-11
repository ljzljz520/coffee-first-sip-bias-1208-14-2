"""The acceptance scenario: four same-pot blind groups with swapped
first-cup positions (one deliberately order-unbalanced) plus one genuinely
bitter control pair, and an independently calibrated range for it."""

from .calibrate import calibrate_control_range
from .model import BallotLog, Flight
from .simulate import SimParams, simulate_group

SAME_POT_THRESHOLD_PP = 2.0
SCENARIO_SEED = 20261211


def build_flights():
    flights = [
        Flight(0, "同壶分装·第1组", "same_pot", "杯样甲", "杯样乙"),
        Flight(1, "同壶分装·第2组", "same_pot", "杯样甲", "杯样乙"),
        Flight(2, "同壶分装·第3组", "same_pot", "杯样甲", "杯样乙"),
        Flight(3, "同壶分装·第4组(上杯比7:3)", "same_pot", "杯样甲", "杯样乙"),
        Flight(4, "偏苦对照组", "control", "正常杯", "偏苦杯"),
    ]
    return flights


def build_scenario(params=None, seed=SCENARIO_SEED):
    params = params or SimParams()
    flights = build_flights()
    log = BallotLog()
    for flight in flights[:3]:
        simulate_group(log, flight, 30_000, 0.0, params, seed + flight.id)
    # 4th group: unbalanced serving orders to prove debiasing works.
    simulate_group(log, flights[3], 30_000, 0.0, params, seed + 3, p_ab=0.7)
    simulate_group(log, flights[4], 20_000, params.delta, params, seed + 4)
    calibration = calibrate_control_range(params)
    return {
        "params": params,
        "flights": flights,
        "log": log,
        "calibration": calibration,
    }
