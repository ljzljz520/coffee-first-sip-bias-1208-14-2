"""Deterministic teaching dataset for the retraining feature.

80 numbered teaching tags (10 planted real off-flavor tags, 58 keyed
quality pairs, 12 same-pot zero-difference controls), a roster that includes
two judges with the identical display name 张伟, and per-student history
built from explicit wrong-session plans so tag routing is auditable.
"""

from __future__ import annotations

import random

from .model import CHOICE_FIRST, CHOICE_SECOND, ORDER_AB, ORDER_BA
from .retrain import (MODE_FIRST_SIP, RETRAIN_SEED, Student,
                      TastingRecord, TeachingTag, TrainingDataset,
                      RetrainService)

DATA_SEED = 20261211
TAG_COUNT = 80
OFF_FLAVOR_COUNT = 10
ZERO_CONTROL_COUNT = 12

DEFECTS = ("霉变", "酸败", "烟熏", "氧化", "涩味", "焦糖")

# student_id, display name, planted first-sip wrong tags,
# extra wrong tags taken at the SECOND position (excluded by first_sip mode),
# and the latent first-cup pick tendency driving the measured bias.
ROSTER_PLAN = [
    ("STU-001", "张伟", ["T001", "T003"], ["T011"], 0.80),
    ("STU-002", "张伟", ["T002", "T004", "T006"], ["T012"], 0.62),
    ("STU-003", "王芳", ["T005", "T007"], ["T013"], 0.74),
    ("STU-004", "王强", ["T008", "T010"], ["T014", "T015"], 0.58),
    ("STU-005", "李娜", ["T009"], ["T016", "T017"], 0.55),
    ("STU-006", "刘洋", ["T018", "T019"], ["T020"], 0.66),
    ("STU-007", "陈静", ["T021"], ["T022", "T023"], 0.50),
    ("STU-008", "赵磊", ["T024", "T025", "T026"], ["T027"], 0.71),
    ("STU-009", "孙悦", ["T028"], ["T029"], 0.48),
    ("STU-010", "周杰", ["T030", "T031"], ["T032", "T033"], 0.63),
    ("STU-011", "吴敏", ["T034"], ["T035", "T036"], 0.52),
    ("STU-012", "郑昊", ["T037", "T038"], ["T039"], 0.69),
    ("STU-013", "冯雪", ["T040"], ["T041", "T042"], 0.45),
    ("STU-014", "褚亮", ["T043", "T044", "T045"], ["T046"], 0.77),
    ("STU-015", "卫兰", ["T047"], ["T048", "T049"], 0.57),
    ("STU-016", "蒋欣", ["T050", "T051"], ["T052", "T053"], 0.60),
]


def build_teaching_tags(n: int = TAG_COUNT, seed: int = DATA_SEED) -> list[TeachingTag]:
    rng = random.Random(seed)
    tags: list[TeachingTag] = []
    for i in range(1, n + 1):
        tid = f"T{i:03d}"
        if i <= OFF_FLAVOR_COUNT:
            defect = DEFECTS[(i - 1) % len(DEFECTS)]
            key = CHOICE_FIRST if i % 2 == 1 else CHOICE_SECOND
            if key == CHOICE_FIRST:
                a, b = f"{defect}异味样", "正常咖啡"
            else:
                a, b = "正常咖啡", f"{defect}异味样"
            tags.append(TeachingTag(
                tag_id=tid,
                title=f"教学样签 {tid} · {defect}异味",
                kind="off_flavor", defect=defect,
                question=f"逐杯品饮后，选出带有{defect}气味的那一杯",
                canonical_a=a, canonical_b=b, key_position=key,
            ))
        elif i <= n - ZERO_CONTROL_COUNT:
            key = rng.choice((CHOICE_FIRST, CHOICE_SECOND))
            tags.append(TeachingTag(
                tag_id=tid,
                title=f"教学样签 {tid} · 品质对照",
                kind="quality",
                question="逐杯品饮两杯后，选出品质更好的那一杯",
                canonical_a=f"批次甲-{i}", canonical_b=f"批次乙-{i}",
                key_position=key,
            ))
        else:
            tags.append(TeachingTag(
                tag_id=tid,
                title=f"教学样签 {tid} · 同壶零差对照",
                kind="zero_control",
                question="同一壶咖啡重复倒出的两份，请按直觉选出你更偏好的一杯",
                canonical_a=f"同壶咖啡·第一份-{i}",
                canonical_b=f"同壶咖啡·第二份-{i}",
                key_position=None,
            ))
    return tags


def build_students(plan=ROSTER_PLAN) -> list[Student]:
    return [Student(sid, name) for sid, name, _, _, _ in plan]


def _order_for_choice(tag: TeachingTag, choice: int) -> int:
    """Choose the serving order that makes ``choice`` the selected position
    and guarantees the record is wrong (planned errors) or correct (fillers).

    For a wrong record the caller passes the deliberately wrong position;
    this picks the order whose key target is the opposite slot.
    """
    key = tag.key_position if tag.key_position is not None else CHOICE_FIRST
    # target_position(order, key) must equal choice for a CORRECT record.
    return ORDER_AB if key == choice else ORDER_BA


def build_demo_records(tags: dict[str, TeachingTag],
                       plan=ROSTER_PLAN,
                       seed: int = DATA_SEED + 7) -> list[TastingRecord]:
    rng = random.Random(seed)
    records: list[TastingRecord] = []
    seq = 0
    for sid, _name, first_wrong, second_wrong, p_first in plan:
        planned_wrong: dict[str, int] = {}
        for tid in first_wrong:
            planned_wrong[tid] = CHOICE_FIRST   # chose the first cup wrongly
        for tid in second_wrong:
            planned_wrong[tid] = CHOICE_SECOND  # chose the second cup wrongly

        for tid, tag in tags.items():
            if not tag.is_keyed:
                continue
            seq += 1
            if tid in planned_wrong:
                choice = planned_wrong[tid]
                # Arrange the order so the key sits in the OTHER position,
                # making the planned choice objectively wrong.
                correct_slot = choice ^ 1
                order = ORDER_AB if tag.key_position == correct_slot else ORDER_BA
                records.append(TastingRecord(
                    sid, tid, order, choice, source="teaching_history", seq=seq))
                continue
            # Correct filler: the judge's biased tendency picks a favored
            # position; serve the keyed sample in that position so the
            # recorded judgment is correct while the bias statistic stays.
            favored = CHOICE_FIRST if rng.random() < p_first else CHOICE_SECOND
            order = _order_for_choice(tag, favored)
            records.append(TastingRecord(
                sid, tid, order, favored, source="teaching_history", seq=seq))
    return records


def build_demo_dataset() -> TrainingDataset:
    tags = build_teaching_tags()
    tag_map = {t.tag_id: t for t in tags}
    students = build_students()
    records = build_demo_records(tag_map)
    return TrainingDataset(tags=tag_map, students=students, records=records)


def build_demo_service(*, mode: str = MODE_FIRST_SIP,
                       seed: int = RETRAIN_SEED,
                       trainer_token: str | None = None) -> RetrainService:
    return RetrainService(build_demo_dataset(), mode=mode, seed=seed,
                          trainer_token=trainer_token)


def expected_wrong_plan(plan=ROSTER_PLAN) -> dict[str, dict[str, list[str]]]:
    """The audit oracle: per student the exact first-sip / all-wrong sets."""
    out: dict[str, dict[str, list[str]]] = {}
    for sid, _name, first_wrong, second_wrong, _p in plan:
        out[sid] = {
            "first_sip": list(first_wrong),
            "all_wrong": list(first_wrong) + list(second_wrong),
        }
    return out
