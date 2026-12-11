"""Acceptance + unit tests for the retraining-paper feature.

Covers the task brief's hard invariants:

* 200 same-coffee zero-control pairs with swapped order -> corrected rate
  within 3 pp of 50%;
* exactly the 80 teaching tags, and a paper contains only tags that student
  personally got wrong (planted off-flavor tags route to the right student);
* two same-name judges (both 张伟) are isolated by distinct ids/tokens and
  cannot read or submit each other's answers;
* judgment is submitted before the serving order/key is revealed;
* 1200 cup-by-cup papers assemble in under 1 s with two cores pinned;
* the HTTP surface enforces the same rules end to end.
"""

import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairtaste import app as appmod
from pairtaste.model import CHOICE_FIRST, CHOICE_SECOND, ORDER_AB, ORDER_BA
from pairtaste.retrain import (MODE_ALL_WRONG, MODE_FIRST_SIP, AccessDenied,
                               NotSubmitted, RetrainService, Student,
                               TastingRecord, TeachingTag, TrainingDataset,
                               generate_paper_bank, run_zero_control_experiment,
                               target_position)
from pairtaste.retrain_data import (TAG_COUNT, build_demo_dataset,
                                    expected_wrong_plan)
import retrain_benchmark


def small_dataset():
    tags = [
        TeachingTag("T001", "异味签1", "off_flavor", defect="霉变",
                    question="选出异味杯", canonical_a="霉变样", canonical_b="正常",
                    key_position=CHOICE_FIRST),
        TeachingTag("T002", "品质签2", "quality",
                    question="选出更好的", canonical_a="甲", canonical_b="乙",
                    key_position=CHOICE_SECOND),
        TeachingTag("T003", "零差签3", "zero_control",
                    question="同壶两份", canonical_a="同A", canonical_b="同B",
                    key_position=None),
    ]
    students = [Student("S1", "张伟"), Student("S2", "张伟"), Student("S3", "李娜")]
    records = [
        # S1 wrong on T001: key first in AB; serve BA so key lands second,
        # then wrongly pick first -> first-sip error.
        TastingRecord("S1", "T001", ORDER_BA, CHOICE_FIRST),
        # S1 correct on T002.
        TastingRecord("S1", "T002", ORDER_AB, CHOICE_SECOND),
        # S2 wrong on T002 by picking second while key(first canonical,
        # key_position=SECOND in AB layout...) -- construct explicitly below.
        TastingRecord("S2", "T001", ORDER_AB, CHOICE_SECOND),
        TastingRecord("S3", "T002", ORDER_BA, CHOICE_FIRST),
        TastingRecord("S3", "T003", ORDER_AB, CHOICE_FIRST),
    ]
    return TrainingDataset(tags={t.tag_id: t for t in tags},
                           students=students, records=records)


class OrderKeyMathTest(unittest.TestCase):
    def test_target_position_maps_canonical_key_through_order(self):
        self.assertEqual(target_position(ORDER_AB, CHOICE_FIRST), CHOICE_FIRST)
        self.assertEqual(target_position(ORDER_AB, CHOICE_SECOND), CHOICE_SECOND)
        self.assertEqual(target_position(ORDER_BA, CHOICE_FIRST), CHOICE_SECOND)
        self.assertEqual(target_position(ORDER_BA, CHOICE_SECOND), CHOICE_FIRST)
        self.assertIsNone(target_position(ORDER_AB, None))

    def test_record_correctness_and_first_sip_classification(self):
        ds = small_dataset()
        tags = ds.tags
        r = ds.records[0]  # S1 T001 BA choice first
        self.assertFalse(r.is_correct(tags["T001"]))
        from pairtaste.retrain import classify_record
        wrong, first_sip = classify_record(r, tags["T001"])
        self.assertTrue(wrong)
        self.assertTrue(first_sip)

        r2 = ds.records[1]  # S1 T002 AB choice second; key T002 = SECOND
        self.assertTrue(r2.is_correct(tags["T002"]))
        wrong, first_sip = classify_record(r2, tags["T002"])
        self.assertFalse(wrong)
        self.assertFalse(first_sip)

        # Zero-control tags are never graded wrong.
        r3 = ds.records[4]
        wrong, first_sip = classify_record(r3, tags["T003"])
        self.assertFalse(wrong)
        self.assertFalse(first_sip)


class TagRoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_demo_dataset()
        cls.plan = expected_wrong_plan()

    def test_exactly_80_teaching_tags(self):
        self.assertEqual(len(self.ds.tags), TAG_COUNT)
        self.assertEqual(TAG_COUNT, 80)
        off = [t for t in self.ds.tags.values() if t.kind == "off_flavor"]
        self.assertEqual(len(off), 10)
        self.assertTrue(all(t.defect for t in off))

    def test_paper_membership_exact_for_every_student_both_modes(self):
        for mode, key in ((MODE_FIRST_SIP, "first_sip"),
                          (MODE_ALL_WRONG, "all_wrong")):
            bank = generate_paper_bank(self.ds, mode=mode)
            self.assertEqual(len(bank.papers), len(self.plan))
            by_id = {e.student.student_id: e for e in bank.roster}
            for sid, expected in self.plan.items():
                entry = by_id[sid]
                self.assertEqual(entry.paper.item_ids, expected[key],
                                 f"{sid} mode={mode}")
                # no duplicates, numbering order preserved
                self.assertEqual(len(entry.paper.item_ids),
                                 len(set(entry.paper.item_ids)))
                for tid in entry.paper.item_ids:
                    self.assertIn(tid, expected["all_wrong"])

    def test_planted_off_flavors_route_to_owning_student_only(self):
        bank = generate_paper_bank(self.ds, mode=MODE_ALL_WRONG)
        owner = {}
        for entry in bank.roster:
            for tid in entry.paper.item_ids:
                owner.setdefault(tid, []).append(entry.student.student_id)
        expect = {
            "T001": "STU-001", "T003": "STU-001",
            "T002": "STU-002", "T004": "STU-002", "T006": "STU-002",
            "T005": "STU-003", "T007": "STU-003",
            "T008": "STU-004", "T010": "STU-004", "T009": "STU-005",
        }
        for tid, sid in expect.items():
            self.assertEqual(owner.get(tid), [sid], tid)
            self.assertEqual(self.ds.tags[tid].kind, "off_flavor")

    def test_randomized_dataset_membership_is_precise(self):
        import random
        rng = random.Random(4242)
        tags = {f"X{i:03d}": TeachingTag(f"X{i:03d}", f"签{i}",
                                        key_position=rng.choice([0, 1]))
                for i in range(24)}
        students = [Student(f"R{i}", f"评委{i}") for i in range(6)]
        records = []
        truth = {}
        seq = 0
        for s in students:
            wrong_set = {f"X{i:03d}" for i in range(24)
                         if rng.random() < 0.3}
            truth[s.student_id] = wrong_set
            for tid, tag in tags.items():
                seq += 1
                if tid in wrong_set:
                    choice = rng.choice([CHOICE_FIRST, CHOICE_SECOND])
                    correct_slot = choice ^ 1
                    order = (ORDER_AB if tag.key_position == correct_slot
                             else ORDER_BA)
                else:
                    favored = rng.choice([CHOICE_FIRST, CHOICE_SECOND])
                    order = ORDER_AB if tag.key_position == favored else ORDER_BA
                    choice = favored
                records.append(TastingRecord(s.student_id, tid, order, choice,
                                             seq=seq))
        ds = TrainingDataset(tags=tags, students=students, records=records)
        bank = generate_paper_bank(ds, mode=MODE_ALL_WRONG)
        self.assertEqual(len(bank.papers), 6)
        for entry in bank.roster:
            self.assertEqual(set(entry.paper.item_ids),
                             truth[entry.student.student_id])


class IsolationAndRevealTest(unittest.TestCase):
    def setUp(self):
        self.ds = build_demo_dataset()
        self.svc = RetrainService(self.ds, mode=MODE_FIRST_SIP)
        self.a = next(e for e in self.svc.bank.roster
                      if e.student.student_id == "STU-001").paper
        self.b = next(e for e in self.svc.bank.roster
                      if e.student.student_id == "STU-002").paper

    def test_same_name_judges_have_distinct_credentials(self):
        sa = self.ds.students[0]
        sb = self.ds.students[1]
        self.assertEqual(sa.name, sb.name, "fixture needs two 张伟")
        self.assertNotEqual(sa.student_id, sb.student_id)
        self.assertNotEqual(self.a.token, self.b.token)
        self.assertNotEqual(self.a.paper_id, self.b.paper_id)
        self.assertNotEqual(self.a.student_id, self.b.student_id)

    def test_wrong_token_cannot_open_or_answer_other_paper(self):
        with self.assertRaises(AccessDenied):
            self.svc.student_view(paper_id=self.a.paper_id, token=self.b.token)
        with self.assertRaises(AccessDenied):
            self.svc.submit(paper_id=self.a.paper_id, token=self.b.token,
                            tag_id=self.a.item_ids[0], choice="first")
        with self.assertRaises(AccessDenied):
            self.svc.reveal(paper_id=self.a.paper_id, token="guess",
                            tag_id=self.a.item_ids[0])
        # code form also works; a code mixing B's paper id with A's token
        # is rejected by the constant-time token check.
        view = self.svc.student_view(code=self.a.access_code())
        self.assertEqual(view["paper_id"], self.a.paper_id)
        with self.assertRaises(AccessDenied):
            self.svc.student_view(code=f"{self.b.paper_id}.{self.a.token}")

    def test_blind_payload_has_no_order_or_key(self):
        blob = json.dumps(self.a.student_view(), ensure_ascii=False)
        for secret in ("serve_order", "first_cup_sample", "second_cup_sample",
                       "key_position", "canonical_a", "canonical_b",
                       "correct_choice"):
            self.assertNotIn(secret, blob, f"blind paper leaks {secret}")
        item = self.a.student_view()["items"][0]
        self.assertEqual([c["slot"] for c in item["cups"]], [1, 2])
        self.assertEqual(item["playback"]["mode"], "cup_by_cup")

    def test_reveal_requires_submission_then_records_answer(self):
        tid = self.a.item_ids[0]
        with self.assertRaises(NotSubmitted):
            self.svc.reveal(paper_id=self.a.paper_id, token=self.a.token,
                            tag_id=tid)
        # Answer against the server-side key: choosing the revealed correct
        # slot must be scored correct.
        reveal = self.a.reveals[tid]
        correct_label = {CHOICE_FIRST: "first", CHOICE_SECOND: "second"}[
            reveal.key_position]
        res = self.svc.submit(paper_id=self.a.paper_id, token=self.a.token,
                              tag_id=tid, choice=correct_label,
                              played_slots=[1, 2])
        self.assertTrue(res["answer"]["correct"])
        self.assertEqual(res["reveal"]["serve_order"],
                         "AB" if reveal.serve_order == ORDER_AB else "BA")
        self.assertIn("first_cup_sample", res["reveal"])
        # Reveal now available.
        got = self.svc.reveal(paper_id=self.a.paper_id, token=self.a.token,
                              tag_id=tid)
        self.assertEqual(got["answer"]["tag_id"], tid)
        # Idempotent: a second submission does not overwrite the record.
        again = self.svc.submit(paper_id=self.a.paper_id, token=self.a.token,
                                 tag_id=tid, choice="second")
        self.assertTrue(again["repeated"])
        self.assertEqual(len(self.a.answers), 1)

    def test_answers_are_strictly_per_paper(self):
        tid_a = self.a.item_ids[0]
        self.svc.submit(paper_id=self.a.paper_id, token=self.a.token,
                        tag_id=tid_a, choice="first")
        view_b = self.svc.student_view(paper_id=self.b.paper_id,
                                       token=self.b.token)
        self.assertEqual(view_b["progress"]["answered"], 0)
        self.assertEqual(view_b["answers"], {})
        self.assertEqual(view_b["reveals"], {})
        view_a = self.svc.student_view(paper_id=self.a.paper_id,
                                       token=self.a.token)
        self.assertEqual(view_a["progress"]["answered"], 1)
        # Trainer gate.
        with self.assertRaises(AccessDenied):
            self.svc.trainer_overview("bad")
        overview = self.svc.trainer_overview(self.svc.trainer_token)
        self.assertEqual(overview["n_papers"], 16)

    def test_unknown_tag_and_bad_choice(self):
        with self.assertRaises(Exception):
            self.svc.submit(paper_id=self.a.paper_id, token=self.a.token,
                            tag_id="T999", choice="first")
        with self.assertRaises(Exception):
            self.svc.submit(paper_id=self.a.paper_id, token=self.a.token,
                            tag_id=self.a.item_ids[0], choice="third")


class CorrectionCheckTest(unittest.TestCase):
    def test_200_zero_control_pairs_within_3pp(self):
        res = run_zero_control_experiment()
        self.assertEqual(res["n_pairs"], 200)
        self.assertEqual((res["n_ab"], res["n_ba"]), (100, 100))
        self.assertLess(abs(res["deviation_pp"]), 3.0)
        self.assertTrue(res["pass"])

    def test_correction_removes_planted_first_bias_exactly(self):
        from pairtaste.engine import replay
        from pairtaste.model import BallotLog
        log = BallotLog()
        # 400 pairs, every order condition shows 70% first-cup picks:
        # raw first-position bias is +20 pp, but equal-weight debias of the
        # two counterbalanced orders returns the same-pot rate to exactly 50%.
        for _ in range(140):
            log.append_complete(0, ORDER_AB, CHOICE_FIRST)
        for _ in range(60):
            log.append_complete(0, ORDER_AB, CHOICE_SECOND)
        for _ in range(140):
            log.append_complete(0, ORDER_BA, CHOICE_FIRST)
        for _ in range(60):
            log.append_complete(0, ORDER_BA, CHOICE_SECOND)
        row = replay(log, [0])["flights"][0]
        self.assertAlmostEqual(row["pref_a"], 0.5, places=9)
        self.assertAlmostEqual(row["diff_pp"], 0.0, places=9)
        self.assertAlmostEqual(row["pos_bias_pp"], 20.0, places=9)


class PerformanceTest(unittest.TestCase):
    def test_1200_papers_under_1s_on_two_cores(self):
        out = retrain_benchmark.run()
        self.assertEqual(out["n_papers"], 1200)
        self.assertGreater(out["n_items"], 0)
        self.assertLess(out["build_papers_s"], 1.0,
                        f"build took {out['build_papers_s']:.3f}s")
        self.assertTrue(out["ok"])


class HttpEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        appmod.reset_state()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, body=None, raw=False):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                text = resp.read().decode("utf-8")
                return resp.status, (text if raw else json.loads(text))
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8")
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = {"raw": text}
            return exc.code, (text if raw else obj)

    def test_full_student_trainer_flow_over_http(self):
        status, html = self.request("GET", "/retrain", raw=True)
        self.assertEqual(status, 200)
        self.assertIn("逐杯播放", html)
        self.assertIn("复训", html)
        status, index = self.request("GET", "/", raw=True)
        self.assertEqual(status, 200)
        self.assertIn("对饮评测窗口", index)

        status, boot = self.request("GET", "/api/retrain/boot")
        self.assertEqual(status, 200)
        self.assertEqual(boot["n_papers"], 16)
        tok = boot["trainer_token"]
        ra = next(e for e in boot["roster"] if e["student_id"] == "STU-001")
        rb = next(e for e in boot["roster"] if e["student_id"] == "STU-002")
        pa, ta = ra["paper_id"], ra["token"]
        pb, tb = rb["paper_id"], rb["token"]
        self.assertEqual(ra["name"], rb["name"], "two same-name 张伟 in demo")

        # Blind paper payload over the wire must not contain order secrets.
        status, raw_view = self.request(
            "GET", f"/api/retrain/papers/{pa}?token={ta}", raw=True)
        self.assertEqual(status, 200)
        for secret in ("serve_order", "first_cup_sample", "key_position"):
            self.assertNotIn(secret, raw_view)

        # Reveal before submission -> 409.
        tid = ra["first_sip_tag_ids"][0]
        status, err = self.request(
            "GET", f"/api/retrain/papers/{pa}/reveal?token={ta}&tag_id={tid}")
        self.assertEqual(status, 409)
        self.assertEqual(err["error"], "not_submitted")

        # Foreign same-name judge token -> 403 on view and answer.
        status, err = self.request(
            "GET", f"/api/retrain/papers/{pa}?token={tb}")
        self.assertEqual(status, 403)
        self.assertEqual(err["error"], "access_denied")
        status, err = self.request(
            "POST", f"/api/retrain/papers/{pa}/answer",
            {"token": tb, "tag_id": tid, "choice": "first"})
        self.assertEqual(status, 403)

        # Student A submits, then receives the order reveal.
        status, ans = self.request(
            "POST", f"/api/retrain/papers/{pa}/answer",
            {"token": ta, "tag_id": tid, "choice": "first",
             "played_slots": [1, 2]})
        self.assertEqual(status, 200, ans)
        self.assertIn(ans["reveal"]["serve_order"], ("AB", "BA"))
        self.assertIn("first_cup_sample", ans["reveal"])

        status, reveal = self.request(
            "GET", f"/api/retrain/papers/{pa}/reveal?token={ta}&tag_id={tid}")
        self.assertEqual(status, 200)
        self.assertEqual(reveal["answer"]["tag_id"], tid)

        # B's own paper is untouched.
        status, view_b = self.request(
            "GET", f"/api/retrain/papers/{pb}?token={tb}")
        self.assertEqual(status, 200)
        self.assertEqual(view_b["progress"]["answered"], 0)

        # Invalid choice -> 400.
        status, _ = self.request(
            "POST", f"/api/retrain/papers/{pa}/answer",
            {"token": ta, "tag_id": tid, "choice": "pizza"})
        self.assertEqual(status, 400)

        # Trainer token gate and paper inspection.
        status, err = self.request(
            "POST", "/api/retrain/trainer/overview",
            {"trainer_token": "nope"})
        self.assertEqual(status, 403)
        status, overview = self.request(
            "POST", "/api/retrain/trainer/overview",
            {"trainer_token": tok})
        self.assertEqual(status, 200)
        self.assertEqual(overview["n_papers"], 16)
        status, sessions = self.request(
            "POST", "/api/retrain/trainer/sessions",
            {"trainer_token": tok})
        self.assertEqual(status, 200)
        first_sip = [s for s in sessions["sessions"] if s["first_sip_error"]]
        self.assertEqual(sessions["first_sip_error_count"], len(first_sip))
        zhang = [s for s in first_sip if s["student_id"] == "STU-001"]
        self.assertEqual({s["tag_id"] for s in zhang}, {"T001", "T003"})
        status, _ = self.request(
            "POST", "/api/retrain/trainer/sessions",
            {"trainer_token": "bad"})
        self.assertEqual(status, 403)
        status, detail = self.request(
            "POST", "/api/retrain/trainer/paper",
            {"trainer_token": tok, "paper_id": pa})
        self.assertEqual(status, 200)
        self.assertEqual(detail["student_id"], "STU-001")
        self.assertIn(tid, detail["reveals"])

        # Rebuild with all-wrong mode issues fresh tokens; old links die and
        # the rebuilt STU-001 paper carries its full wrong set (3 tags).
        status, rebuilt = self.request(
            "POST", "/api/retrain/trainer/rebuild",
            {"trainer_token": tok, "mode": MODE_ALL_WRONG})
        self.assertEqual(status, 200, rebuilt)
        ra2 = next(e for e in rebuilt["roster"]
                    if e["student_id"] == "STU-001")
        self.assertEqual(ra2["n_items"], 3)
        status, _ = self.request(
            "GET", f"/api/retrain/papers/{pa}?token={ta}")
        self.assertEqual(status, 403)
        status, view = self.request(
            "GET", f"/api/retrain/papers/{ra2['paper_id']}?token={ra2['token']}")
        self.assertEqual(status, 200)
        self.assertEqual(view["n_items"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
