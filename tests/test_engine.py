import unittest

from pairtaste.engine import replay
from pairtaste.model import (BallotLog, CHOICE_FIRST, CHOICE_SECOND,
                             ORDER_AB, ORDER_BA)


def fill(log, fid, order, n_first, n_second):
    for _ in range(n_first):
        log.append_complete(fid, order, CHOICE_FIRST)
    for _ in range(n_second):
        log.append_complete(fid, order, CHOICE_SECOND)


class ReplayMathTest(unittest.TestCase):
    def test_balanced_flight(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 60, 40)   # A first: A wins 60/100
        fill(log, 0, ORDER_BA, 45, 55)   # B first: A wins 55/100
        row = replay(log, [0])["flights"][0]
        self.assertAlmostEqual(row["pref_a"], 0.575)
        self.assertAlmostEqual(row["pref_b"], 0.425)
        self.assertAlmostEqual(row["diff_pp"], 15.0)
        self.assertAlmostEqual(row["pos_bias_pp"], 2.5)
        self.assertTrue(row["debiased"])

    def test_unbalanced_orders_still_debiased(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 180, 120)  # 300 ballots, A wins 0.6
        fill(log, 0, ORDER_BA, 50, 50)    # 100 ballots, A wins 0.5
        row = replay(log, [0])["flights"][0]
        # equal-weight average of the two order conditions, not pooled
        self.assertAlmostEqual(row["pref_a"], 0.55)
        self.assertAlmostEqual(row["diff_pp"], 10.0)

    def test_swap_replay_mirrors_samples_keeps_position_bias(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 60, 40)
        fill(log, 0, ORDER_BA, 45, 55)
        plain = replay(log, [0])["flights"][0]
        swapped = replay(log, [0], swap=True)["flights"][0]
        self.assertAlmostEqual(swapped["pref_a"], plain["pref_b"])
        self.assertAlmostEqual(swapped["diff_pp"], -plain["diff_pp"])
        self.assertAlmostEqual(swapped["pos_bias_pp"], plain["pos_bias_pp"])

    def test_incomplete_excluded_and_counted(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 60, 40)
        fill(log, 0, ORDER_BA, 45, 55)
        for i in range(37):
            log.append_incomplete(0, {"seq": i, "taster": f"t{i}",
                                      "flight_id": 0, "order": "AB",
                                      "missed": "first", "source": "test"})
        res = replay(log, [0])
        self.assertEqual(res["n_incomplete"], 37)
        self.assertEqual(res["flights"][0]["incomplete"], 37)
        self.assertEqual(res["n_complete"], 200)
        self.assertAlmostEqual(res["flights"][0]["diff_pp"], 15.0)

    def test_overall_lean(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 60, 40)
        fill(log, 0, ORDER_BA, 45, 55)
        fill(log, 1, ORDER_AB, 55, 45)
        fill(log, 1, ORDER_BA, 48, 52)
        overall = replay(log, [0, 1])["overall"]
        # first-position wins: 60+45+55+48 = 208 of 400 -> +2.0 pp
        self.assertAlmostEqual(overall["pos_bias_pp"], 2.0)
        self.assertEqual(overall["lean"], "first")

    def test_second_sip_lean(self):
        log = BallotLog()
        fill(log, 0, ORDER_AB, 40, 60)
        fill(log, 0, ORDER_BA, 40, 60)
        overall = replay(log, [0])["overall"]
        self.assertEqual(overall["lean"], "second")
        self.assertAlmostEqual(overall["pos_bias_pp"], -10.0)


if __name__ == "__main__":
    unittest.main()
