"""Acceptance tests for the paired-tasting panel.

Scenario: four same-pot blind groups whose first-cup positions were swapped
(group 4 deliberately order-unbalanced), plus one genuinely bitter control
pair.  After cup-swap replay removes the serving-order bias, the two cups
of one pot must differ by less than 2 percentage points, while the control
pair's difference must land inside the independently calibrated range.
"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairtaste.engine import replay
from pairtaste.scenario import SAME_POT_THRESHOLD_PP, build_scenario
from benchmark import build_log, pin_to_two_cores, N_FLIGHTS
from pairtaste.model import Flight


class AcceptanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = build_scenario()
        cls.res = replay(cls.scenario["log"],
                         [f.id for f in cls.scenario["flights"]])
        cls.rows = {r["id"]: r for r in cls.res["flights"]}

    def test_same_pot_groups_below_2pp(self):
        for fid in range(4):
            row = self.rows[fid]
            self.assertLess(abs(row["diff_pp"]), SAME_POT_THRESHOLD_PP,
                            f"flight {fid} diff {row['diff_pp']:.2f} pp")

    def test_order_bias_is_present_raw_but_removed(self):
        # Raw per-order sample rates must swing clearly (position bias
        # exists): sample A is picked far more often when served first.
        for fid in range(4):
            row = self.rows[fid]
            rate_a_when_first = row["rate_first_pos_ab"]
            rate_a_when_second = 1 - row["rate_first_pos_ba"]
            swing = abs(rate_a_when_first - rate_a_when_second)
            self.assertGreater(swing, 0.03,
                               f"flight {fid}: no visible order effect")
        # ...while the debiased difference stays under the threshold.
        for fid in range(4):
            self.assertLess(abs(self.rows[fid]["diff_pp"]),
                            SAME_POT_THRESHOLD_PP)

    def test_unbalanced_group_would_fail_without_debiasing(self):
        row = self.rows[3]  # 70/30 serving-order split
        naive_pref_a = ((row["rate_first_pos_ab"] * row["n_ab"]
                         + (1 - row["rate_first_pos_ba"]) * row["n_ba"])
                        / row["n"])
        naive_diff = abs(2 * naive_pref_a - 1) * 100
        self.assertGreater(naive_diff, SAME_POT_THRESHOLD_PP)
        self.assertLess(abs(row["diff_pp"]), SAME_POT_THRESHOLD_PP)

    def test_overall_lean_is_first_sip(self):
        overall = self.res["overall"]
        self.assertEqual(overall["lean"], "first")
        self.assertGreater(overall["pos_bias_pp"], 3.0)

    def test_control_within_calibrated_range(self):
        cal = self.scenario["calibration"]
        diff = self.rows[4]["diff_pp"]
        self.assertGreater(diff, 0, "bitter cup should be less preferred")
        self.assertLessEqual(cal["lo"], diff)
        self.assertLessEqual(diff, cal["hi"])

    def test_control_diff_is_real(self):
        # the control pair must clearly exceed the same-pot threshold
        self.assertGreater(abs(self.rows[4]["diff_pp"]), 10.0)

    def test_incomplete_ballots_listed_separately(self):
        log = self.scenario["log"]
        self.assertGreater(log.n_incomplete, 0)
        self.assertEqual(len(log.incomplete_records), log.n_incomplete)
        for rec in log.incomplete_records[:50]:
            self.assertIn(rec["missed"], ("first", "second"))
            self.assertIn("taster", rec)
        # incomplete ballots are excluded from statistics
        counted = sum(r["n"] for r in self.res["flights"])
        self.assertEqual(counted, log.n_complete)
        incom = sum(r["incomplete"] for r in self.res["flights"])
        self.assertEqual(incom, log.n_incomplete)

    def test_swap_replay_consistency(self):
        swapped = replay(self.scenario["log"],
                         [f.id for f in self.scenario["flights"]], swap=True)
        for plain, sw in zip(self.res["flights"], swapped["flights"]):
            self.assertAlmostEqual(sw["pref_a"], plain["pref_b"], places=9)
            self.assertAlmostEqual(sw["diff_pp"], -plain["diff_pp"], places=9)
            self.assertAlmostEqual(sw["pos_bias_pp"], plain["pos_bias_pp"],
                                   places=9)
        self.assertEqual(swapped["overall"]["lean"],
                         self.res["overall"]["lean"])

    def test_replay_3m_records_under_4s_on_two_cores(self):
        pin_to_two_cores()
        log = build_log(3_000_000)
        self.assertEqual(log.n_complete + log.n_incomplete, 3_000_000)
        flights = [Flight(i, f"bench-{i}", "same_pot", "A", "B")
                   for i in range(N_FLIGHTS)]
        t0 = time.perf_counter()
        replay(log, [f.id for f in flights])
        elapsed = time.perf_counter() - t0
        t0 = time.perf_counter()
        replay(log, [f.id for f in flights], swap=True)
        elapsed_swap = time.perf_counter() - t0
        self.assertLess(elapsed, 4.0)
        self.assertLess(elapsed_swap, 4.0)


if __name__ == "__main__":
    unittest.main()
