"""Performance check: assemble 1200 cup-by-cup playable practice papers.

Usage: python3 retrain_benchmark.py [--json] [--n-students 1200] [--n-tags 80]
       [--items 30]

The dataset (80 teaching tags x 1200 judges with history) is built outside the
timed region, mirroring benchmark.py's load/replay split.  The timed region is
the full paper bank assembly: per-student wrong-tag selection, per-item blind
cup-playback payloads and per-paper order/key reveals.
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark import pin_to_two_cores
from pairtaste.model import CHOICE_FIRST, CHOICE_SECOND, ORDER_AB, ORDER_BA
from pairtaste.retrain import (MODE_ALL_WRONG, PaperBank, TrainingDataset,
                               Student, TastingRecord, generate_paper_bank)
from pairtaste.retrain_data import build_teaching_tags

N_STUDENTS = 1200
N_TAGS = 80
ITEMS_PER_STUDENT = 30
TIME_LIMIT_S = 1.0
BENCH_SEED = 20261212


def build_perf_dataset(n_students=N_STUDENTS, n_tags=N_TAGS,
                       items_per_student=ITEMS_PER_STUDENT,
                       seed=BENCH_SEED) -> TrainingDataset:
    tags = build_teaching_tags(n_tags, seed=seed)
    tag_map = {t.tag_id: t for t in tags}
    keyed = [t for t in tags if t.is_keyed]
    students = [Student(f"P{i:05d}", f"评委{i:05d}")
                for i in range(n_students)]

    rng = random.Random(seed + 1)
    records: list[TastingRecord] = []
    seq = 0
    n_keyed = len(keyed)
    for i, student in enumerate(students):
        start = (i * 7) % n_keyed
        wrong_ids = {
            keyed[(start + j) % n_keyed].tag_id
            for j in range(min(items_per_student, n_keyed))
        }
        for tag in keyed:
            seq += 1
            if tag.tag_id in wrong_ids:
                # Mostly first-cup errors (the retraining target), a few
                # second-cup errors so both selection modes are exercised.
                choice = CHOICE_FIRST if (seq % 5) != 0 else CHOICE_SECOND
                correct_slot = choice ^ 1
                order = (ORDER_AB if tag.key_position == correct_slot
                         else ORDER_BA)
            else:
                favored = CHOICE_FIRST if rng.random() < 0.55 else CHOICE_SECOND
                order = ORDER_AB if tag.key_position == favored else ORDER_BA
                choice = favored
            records.append(TastingRecord(
                student.student_id, tag.tag_id, order, choice,
                source="perf", seq=seq))
    return TrainingDataset(tags=tag_map, students=students, records=records)


def run(n_students=N_STUDENTS, n_tags=N_TAGS,
        items_per_student=ITEMS_PER_STUDENT, pin=True) -> dict:
    if pin:
        pin_to_two_cores()

    t0 = time.perf_counter()
    dataset = build_perf_dataset(n_students, n_tags, items_per_student)
    t1 = time.perf_counter()

    r0 = time.perf_counter()
    bank = generate_paper_bank(dataset, mode=MODE_ALL_WRONG, seed=BENCH_SEED)
    r1 = time.perf_counter()

    # Sanity: every paper supports two-cup sequential playback.
    n_items = sum(len(p.item_ids) for p in bank.papers)
    for paper in bank.papers[:64]:
        assert len(paper.items) == len(paper.item_ids)
        for item in paper.items:
            assert [c["slot"] for c in item["cups"]] == [1, 2]
            assert item["playback"]["mode"] == "cup_by_cup"
            assert "serve_order" not in json.dumps(item, ensure_ascii=False)

    build_s = r1 - r0
    load_s = t1 - t0
    ok = len(bank.papers) == n_students and build_s < TIME_LIMIT_S
    return {
        "n_students": n_students,
        "n_tags": n_tags,
        "items_per_student": items_per_student,
        "n_papers": len(bank.papers),
        "n_items": n_items,
        "load_dataset_s": load_s,
        "build_papers_s": build_s,
        "limit_s": TIME_LIMIT_S,
        "ok": ok,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--n-students", type=int, default=N_STUDENTS)
    ap.add_argument("--n-tags", type=int, default=N_TAGS)
    ap.add_argument("--items", type=int, default=ITEMS_PER_STUDENT)
    args = ap.parse_args(argv)

    out = run(args.n_students, args.n_tags, args.items)
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"教学样签 {out['n_tags']} 张，学员 {out['n_students']} 名，"
              f"共组出 {out['n_papers']} 份练习卷 / {out['n_items']:,} 道题")
        print(f"数据集装箱载入 {out['load_dataset_s']:.3f} s（不计入组卷耗时）")
        print(f"双核钉绑组卷     {out['build_papers_s']:.3f} s"
              f"（要求 < {out['limit_s']:g} s）")
        print("达标" if out["ok"] else "未达标")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
