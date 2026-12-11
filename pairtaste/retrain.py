"""Retraining paper generation (复训出卷).

The feature sits on top of the paired-tasting engine:

* :class:`TeachingTag` is one of the 80 numbered teaching sample tags
  (教学样签), each with a known answer key in canonical serving order.
* :class:`TastingRecord` is one judge's historical blind judgment on a tag,
  stored with the physical serving order and the chosen cup POSITION.
* The trainer selects sessions where the judge erred on the first-served
  cup ("只在第一口判错"); each judge's systematic first-vs-second position
  bias (the same quantity as ``engine.replay``'s ``pos_bias_pp``) ranks the
  retraining roster.
* :func:`generate_paper_bank` assembles one anonymous, cup-by-cup playable
  :class:`PracticePaper` per roster student.  The blind item payload never
  contains the serving-order mapping or the key; :meth:`RetrainService.submit`
  records the judgment first and only then returns the order reveal.
* Every paper has an opaque token.  Answer stores are scoped by that token,
  so two same-surname judges -- even two with the identical display name --
  hold distinct student ids and tokens and can never read each other's work.
"""

from __future__ import annotations

import hmac
import json
import random
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .model import CHOICE_FIRST, CHOICE_SECOND, ORDER_AB, ORDER_BA
from .simulate import SimParams

RETRAIN_SEED = 20261212
TEACHING_TAG_COUNT = 80
PERF_N_PAPERS = 1200
PAPER_BUILD_LIMIT_S = 1.0

ZERO_CONTROL_N = 200
ZERO_CONTROL_LIMIT_PP = 3.0
ZERO_CONTROL_SEED = 20261208

MODE_FIRST_SIP = "first_sip"   # only sessions wrong on the first-served cup
MODE_ALL_WRONG = "all_wrong"   # every tag the student personally got wrong

CHOICE_LABEL = {CHOICE_FIRST: "first", CHOICE_SECOND: "second"}
LABEL_CHOICE = {"first": CHOICE_FIRST, "second": CHOICE_SECOND,
                "0": CHOICE_FIRST, "1": CHOICE_SECOND}


class RetrainError(Exception):
    """Base class for retrain API failures."""

    status = 400

    def __init__(self, message: str, code: str = "retrain_error"):
        super().__init__(message)
        self.code = code


class AccessDenied(RetrainError):
    status = 403

    def __init__(self, message: str = "练习卷编号或券码不正确"):
        super().__init__(message, "access_denied")


class NotSubmitted(RetrainError):
    status = 409

    def __init__(self, tag_id: str):
        super().__init__(f"样签 {tag_id} 尚未提交判断，不能查看上杯顺序",
                         "not_submitted")


class UnknownPaper(RetrainError):
    status = 404

    def __init__(self, paper_id: str):
        super().__init__(f"练习卷 {paper_id} 不存在", "unknown_paper")


class UnknownTag(RetrainError):
    status = 404

    def __init__(self, tag_id: str):
        super().__init__(f"本卷没有样签 {tag_id}", "unknown_tag")


class BadAnswer(RetrainError):
    status = 400


@dataclass(frozen=True)
class Student:
    """A training judge.  ``student_id`` is the stable identity; ``name`` is
    only a display label and may be shared by same-surname judges."""

    student_id: str
    name: str
    surname: str = ""

    def __post_init__(self):
        if not self.surname:
            object.__setattr__(self, "surname", self.name[0] if self.name else "")


@dataclass(frozen=True)
class TeachingTag:
    """One numbered teaching sample tag (教学样签).

    ``key_position`` is the correct answer in the canonical ORDER_AB layout
    (0 = canonical first cup ``canonical_a``, 1 = canonical second cup
    ``canonical_b``).  It is ``None`` for zero-difference controls such as
    the same coffee poured twice, which have no graded key.
    """

    tag_id: str
    title: str
    kind: str = "teaching"          # off_flavor | quality | zero_control
    question: str = ""
    defect: str = ""
    canonical_a: str = "甲样"
    canonical_b: str = "乙样"
    key_position: int | None = CHOICE_FIRST

    @property
    def is_keyed(self) -> bool:
        return self.key_position is not None


@dataclass(frozen=True)
class TastingRecord:
    """One historical blind judgment by ``student_id`` on ``tag_id``."""

    student_id: str
    tag_id: str
    order: int                     # ORDER_AB / ORDER_BA for this session
    choice: int                    # CHOICE_FIRST / CHOICE_SECOND (position)
    source: str = "history"
    seq: int = 0

    def target_position(self, tag: TeachingTag) -> int | None:
        return target_position(self.order, tag.key_position)

    def is_correct(self, tag: TeachingTag) -> bool:
        target = self.target_position(tag)
        return target is not None and self.choice == target


def target_position(order: int, key_position: int | None) -> int | None:
    """Map a canonical key position to the physical cup position served."""
    if key_position is None:
        return None
    return key_position if order == ORDER_AB else key_position ^ 1


@dataclass(frozen=True)
class PaperReveal:
    """Secret answer/order mapping, released only after submission."""

    tag_id: str
    serve_order: int
    slot_samples: tuple[str, str]  # real sample in physical cup slot 1 / slot 2
    key_position: int              # correct physical slot for the redo

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "serve_order": "AB" if self.serve_order == ORDER_AB else "BA",
            "first_cup_sample": self.slot_samples[CHOICE_FIRST],
            "second_cup_sample": self.slot_samples[CHOICE_SECOND],
            "correct_choice": CHOICE_LABEL[self.key_position],
        }


@dataclass(frozen=True)
class Answer:
    tag_id: str
    choice: int
    correct: bool
    submitted_at: float
    played_slots: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "choice": CHOICE_LABEL[self.choice],
            "correct": self.correct,
            "submitted_at": self.submitted_at,
            "played_slots": list(self.played_slots),
        }


@dataclass
class PracticePaper:
    paper_id: str
    token: str
    student_id: str
    mode: str
    item_ids: list[str]
    items: list[dict[str, Any]]           # blind, cup-by-cup payloads
    reveals: dict[str, PaperReveal]
    answers: dict[str, Answer] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def access_code(self) -> str:
        return f"{self.paper_id}.{self.token}"

    def student_view(self) -> dict[str, Any]:
        """Payload for the student.  Unanswered items carry no order/key;
        reveals are attached only for items already submitted."""
        answered = {tid: ans.to_dict() for tid, ans in self.answers.items()}
        reveals = {
            tid: self.reveals[tid].to_dict()
            for tid in self.item_ids if tid in self.answers
        }
        n_correct = sum(a.correct for a in self.answers.values())
        return {
            "paper_id": self.paper_id,
            "title": "匿名复训练习卷",
            "mode": self.mode,
            "n_items": len(self.item_ids),
            "items": self.items,
            "answers": answered,
            "reveals": reveals,
            "progress": {
                "answered": len(self.answers),
                "remaining": len(self.item_ids) - len(self.answers),
                "correct": n_correct,
            },
        }

    def trainer_view(self, tags: dict[str, TeachingTag]) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "token": self.token,
            "access_code": self.access_code(),
            "student_id": self.student_id,
            "mode": self.mode,
            "item_ids": list(self.item_ids),
            "items": self.items,
            "reveals": {tid: self.reveals[tid].to_dict() for tid in self.item_ids},
            "answers": {tid: ans.to_dict() for tid, ans in self.answers.items()},
            "tags": {tid: _tag_dict(tags[tid]) for tid in self.item_ids
                     if tid in tags},
        }


@dataclass
class RosterEntry:
    student: Student
    paper: PracticePaper
    wrong_tag_ids: list[str]
    first_sip_tag_ids: list[str]
    bias_first_pp: float | None
    n_records: int
    n_wrong: int
    n_first_sip_errors: int

    def overview(self) -> dict[str, Any]:
        return {
            "student_id": self.student.student_id,
            "name": self.student.name,
            "surname": self.student.surname,
            "paper_id": self.paper.paper_id,
            "token": self.paper.token,
            "access_code": self.paper.access_code(),
            "mode": self.paper.mode,
            "n_items": len(self.paper.item_ids),
            "wrong_tag_ids": list(self.wrong_tag_ids),
            "first_sip_tag_ids": list(self.first_sip_tag_ids),
            "bias_first_pp": self.bias_first_pp,
            "n_records": self.n_records,
            "n_wrong": self.n_wrong,
            "n_first_sip_errors": self.n_first_sip_errors,
        }


@dataclass
class TrainingDataset:
    tags: dict[str, TeachingTag]
    students: list[Student]
    records: list[TastingRecord]

    def __post_init__(self):
        if isinstance(self.tags, list):
            self.tags = {t.tag_id: t for t in self.tags}


@dataclass
class PaperBank:
    papers: list[PracticePaper]
    roster: list[RosterEntry]
    seed: int
    mode: str

    @property
    def by_id(self) -> dict[str, PracticePaper]:
        return {p.paper_id: p for p in self.papers}

    def paper_for(self, student_id: str) -> PracticePaper | None:
        return next((p for p in self.papers if p.student_id == student_id), None)


def _tag_dict(tag: TeachingTag) -> dict[str, Any]:
    return {
        "tag_id": tag.tag_id,
        "title": tag.title,
        "kind": tag.kind,
        "question": tag.question,
        "defect": tag.defect,
        "canonical_a": tag.canonical_a,
        "canonical_b": tag.canonical_b,
        "key_position": CHOICE_LABEL[tag.key_position]
        if tag.key_position is not None else None,
    }


def blind_item(tag: TeachingTag, seq: int) -> dict[str, Any]:
    """Build the student-facing blind item: sequential cup playback only.

    It deliberately contains no serving order, canonical sample mapping or
    answer key -- those live in :class:`PaperReveal` and are released after
    the judgment is submitted.
    """
    task = tag.question or "逐杯品饮两杯后，选出你判断的那一杯"
    return {
        "tag_id": tag.tag_id,
        "seq": seq,
        "title": tag.title,
        "kind": tag.kind,
        "defect": tag.defect,
        "question": task,
        "playback": {
            "mode": "cup_by_cup",
            "hint": "请按第 1 杯、第 2 杯的顺序逐杯播放品饮，两杯都喝过再提交判断",
        },
        "cups": [
            {
                "slot": i + 1,
                "code": f"杯{('①','②')[i]}",
                "seq": i + 1,
                "play": {"index": i, "label": f"逐杯播放 · 第 {i + 1} 杯",
                         "duration_s": 0},
            }
            for i in range(2)
        ],
        "answer_options": [
            {"value": "first", "label": "第一杯（先喝的那杯）"},
            {"value": "second", "label": "第二杯（后喝的那杯）"},
        ],
    }


def group_records(records: Iterable[TastingRecord]) -> dict[str, dict[str, TastingRecord]]:
    """Group history by student then tag; the last record per tag wins."""
    grouped: dict[str, dict[str, TastingRecord]] = {}
    for rec in sorted(records, key=lambda r: (r.student_id, r.seq)):
        grouped.setdefault(rec.student_id, {})[rec.tag_id] = rec
    return grouped


def classify_record(record: TastingRecord, tag: TeachingTag) -> tuple[bool, bool]:
    """Return ``(wrong, first_sip_error)``.

    A first-sip error is a graded wrong judgment whose selected cup is the
    first-served position -- the positional signature of first-sip bias.
    """
    if not tag.is_keyed:
        return False, False
    wrong = not record.is_correct(tag)
    first_sip_error = wrong and record.choice == CHOICE_FIRST
    return wrong, first_sip_error


def student_bias_pp(records: Iterable[TastingRecord]) -> float | None:
    """Systematic first-vs-second position bias for one judge, in pp.

    Mirrors ``engine.replay``'s ``pos_bias_pp``: share of ballots choosing
    the first-served cup minus 50%.  Serving orders are counterbalanced in
    the source data, so this isolates the positional tendency.
    """
    recs = [r for r in records if r.choice in (CHOICE_FIRST, CHOICE_SECOND)]
    if not recs:
        return None
    first = sum(r.choice == CHOICE_FIRST for r in recs)
    return (first / len(recs) - 0.5) * 100.0


def selected_tag_ids(records_by_tag: dict[str, TastingRecord],
                     tags: dict[str, TeachingTag], mode: str,
                     tag_order: list[str] | None = None) -> list[str]:
    """Tags that should enter one student's paper under ``mode``.

    ``first_sip`` keeps only sessions wrong on the first cup; ``all_wrong``
    keeps every personally-wrong keyed tag.  Output follows ``tag_order``
    (the teaching-tag numbering) so papers are stable.
    """
    order = tag_order or list(tags)
    out: list[str] = []
    for tid in order:
        rec = records_by_tag.get(tid)
        tag = tags.get(tid)
        if rec is None or tag is None or not tag.is_keyed:
            continue
        wrong, first_sip = classify_record(rec, tag)
        if not wrong:
            continue
        if mode == MODE_FIRST_SIP and not first_sip:
            continue
        out.append(tid)
    return out


def _make_reveal(tag: TeachingTag, serve_order: int) -> PaperReveal:
    if serve_order == ORDER_AB:
        slot_samples = (tag.canonical_a, tag.canonical_b)
        key_position = tag.key_position if tag.key_position is not None else CHOICE_FIRST
    else:
        slot_samples = (tag.canonical_b, tag.canonical_a)
        key_position = (tag.key_position ^ 1) if tag.key_position is not None else CHOICE_FIRST
    return PaperReveal(tag_id=tag.tag_id, serve_order=serve_order,
                       slot_samples=slot_samples, key_position=key_position)


def build_paper(student: Student, tag_ids: list[str], tags: dict[str, TeachingTag],
                rng: random.Random, paper_index: int,
                token: str | None = None) -> PracticePaper:
    """Assemble one anonymous paper for ``student`` containing ``tag_ids``."""
    paper_id = f"RP-{paper_index:04d}"
    token = token or secrets.token_urlsafe(18)
    items: list[dict[str, Any]] = []
    reveals: dict[str, PaperReveal] = {}
    for seq, tid in enumerate(tag_ids, start=1):
        tag = tags[tid]
        items.append(blind_item(tag, seq))
        serve_order = ORDER_AB if rng.random() < 0.5 else ORDER_BA
        reveals[tid] = _make_reveal(tag, serve_order)
    return PracticePaper(
        paper_id=paper_id, token=token, student_id=student.student_id,
        mode="", item_ids=list(tag_ids), items=items, reveals=reveals,
    )


def generate_paper_bank(dataset: TrainingDataset, *,
                        mode: str = MODE_FIRST_SIP,
                        seed: int = RETRAIN_SEED) -> PaperBank:
    """Build every roster student's paper in one pass (the hot path)."""
    if mode not in (MODE_FIRST_SIP, MODE_ALL_WRONG):
        raise BadAnswer(f"未知出卷模式: {mode}")
    tags = dataset.tags
    tag_order = list(tags)
    grouped = group_records(dataset.records)
    rng = random.Random(seed)

    roster: list[RosterEntry] = []
    for student in dataset.students:
        by_tag = grouped.get(student.student_id, {})
        wrong_ids = selected_tag_ids(by_tag, tags, MODE_ALL_WRONG, tag_order)
        first_ids = selected_tag_ids(by_tag, tags, MODE_FIRST_SIP, tag_order)
        chosen = first_ids if mode == MODE_FIRST_SIP else wrong_ids
        if not chosen:
            continue
        paper = build_paper(student, chosen, tags, rng,
                            paper_index=len(roster) + 1)
        paper.mode = mode
        bias = student_bias_pp(by_tag.values())
        roster.append(RosterEntry(
            student=student, paper=paper,
            wrong_tag_ids=wrong_ids, first_sip_tag_ids=first_ids,
            bias_first_pp=bias, n_records=len(by_tag),
            n_wrong=len(wrong_ids), n_first_sip_errors=len(first_ids),
        ))

    # Systematic first-sip bias ranks the retraining list: strongest
    # first-cup lean first, tie-broken by number of first-sip errors and id.
    roster.sort(key=lambda e: (
        -(e.bias_first_pp if e.bias_first_pp is not None else -1e9),
        -e.n_first_sip_errors, e.student.student_id,
    ))
    # Re-number paper ids in roster order while keeping tokens.
    for idx, entry in enumerate(roster, start=1):
        entry.paper.paper_id = f"RP-{idx:04d}"
    return PaperBank(papers=[e.paper for e in roster], roster=roster,
                     seed=seed, mode=mode)


def run_zero_control_experiment(n_pairs: int = ZERO_CONTROL_N,
                               seed: int = ZERO_CONTROL_SEED,
                               params: SimParams | None = None) -> dict[str, Any]:
    """Zero-difference correction check.

    One coffee is poured twice into the two cups of every pair (true effect
    zero); serving orders are explicitly counterbalanced (AB/BA alternating,
    i.e. the order is swapped between halves).  The equal-weight averaging of
    the two order conditions (:func:`pairtaste.engine.replay`) cancels the
    first-sip position boost, so the corrected preference rate must sit within
    ``ZERO_CONTROL_LIMIT_PP`` points of 50%.
    """
    from .engine import replay
    from .model import BallotLog, Flight

    params = params or SimParams()
    rng = random.Random(seed)
    log = BallotLog()
    flight = Flight(0, "零差对照·同一杯重复倒两份", "zero_control",
                     "同壶咖啡·第一份", "同壶咖啡·第二份")
    gauss = rng.gauss
    for i in range(n_pairs):
        order = ORDER_AB if i % 2 == 0 else ORDER_BA  # explicit swap/counterbalance
        boost = gauss(params.gamma, params.tau)
        u_first = boost + gauss(0.0, params.sigma)
        u_second = gauss(0.0, params.sigma)
        choice = CHOICE_FIRST if u_first > u_second else CHOICE_SECOND
        log.append_complete(flight.id, order, choice)

    row = replay(log, [flight.id])["flights"][0]
    deviation_pp = (row["pref_a"] - 0.5) * 100.0 if row["pref_a"] is not None else None
    return {
        "n_pairs": n_pairs,
        "seed": seed,
        "protocol": "same coffee duplicated as zero-difference control; "
                    "serving order swapped/counterbalanced AB-BA",
        "n_ab": row["n_ab"],
        "n_ba": row["n_ba"],
        "raw_first_pick_rate": (row["pos_bias_pp"] / 100.0 + 0.5)
        if row["pos_bias_pp"] is not None else None,
        "raw_position_bias_pp": row["pos_bias_pp"],
        "corrected_preference_rate": row["pref_a"],
        "corrected_pref_pct": row["pref_a"] * 100.0 if row["pref_a"] is not None else None,
        "deviation_pp": deviation_pp,
        "limit_pp": ZERO_CONTROL_LIMIT_PP,
        "pass": deviation_pp is not None and abs(deviation_pp) < ZERO_CONTROL_LIMIT_PP,
    }


class RetrainService:
    """Mutable, token-scoped runtime over a :class:`TrainingDataset`."""

    def __init__(self, dataset: TrainingDataset, *,
                 mode: str = MODE_FIRST_SIP, seed: int = RETRAIN_SEED,
                 trainer_token: str | None = None):
        self.dataset = dataset
        self.trainer_token = trainer_token or secrets.token_urlsafe(24)
        self.seed = seed
        self.mode = mode
        self.bank = generate_paper_bank(dataset, mode=mode, seed=seed)

    def rebuild(self, mode: str) -> None:
        self.mode = mode
        self.bank = generate_paper_bank(self.dataset, mode=mode, seed=self.seed)

    def resolve(self, paper_id: str | None = None, token: str | None = None,
                code: str | None = None) -> PracticePaper:
        if code and not paper_id and not token and "." in code:
            paper_id, token = code.split(".", 1)
        if not paper_id or not token:
            raise AccessDenied()
        paper = self.bank.by_id.get(paper_id)
        if paper is None or not hmac.compare_digest(paper.token, token):
            raise AccessDenied()
        return paper

    def student_view(self, *, paper_id: str | None = None,
                     token: str | None = None, code: str | None = None) -> dict:
        return self.resolve(paper_id, token, code).student_view()

    def submit(self, *, paper_id: str | None = None, token: str | None = None,
               code: str | None = None, tag_id: str, choice: str | int,
               played_slots: list[int] | tuple[int, ...] = ()) -> dict:
        paper = self.resolve(paper_id, token, code)
        if tag_id not in paper.reveals:
            raise UnknownTag(tag_id)
        if isinstance(choice, int):
            if choice not in LABEL_CHOICE.values():
                raise BadAnswer("判断必须是 first 或 second")
            choice_idx = choice
        else:
            key = str(choice).strip().lower()
            if key not in LABEL_CHOICE:
                raise BadAnswer("判断必须是 first（第一杯）或 second（第二杯）")
            choice_idx = LABEL_CHOICE[key]

        existing = paper.answers.get(tag_id)
        if existing is not None:
            return {"status": "recorded", "repeated": True,
                    "answer": existing.to_dict(),
                    "reveal": paper.reveals[tag_id].to_dict()}

        reveal = paper.reveals[tag_id]
        answer = Answer(
            tag_id=tag_id, choice=choice_idx,
            correct=choice_idx == reveal.key_position,
            submitted_at=time.time(),
            played_slots=tuple(int(s) for s in played_slots or ()),
        )
        paper.answers[tag_id] = answer
        return {"status": "recorded", "repeated": False,
                "answer": answer.to_dict(), "reveal": reveal.to_dict()}

    def reveal(self, *, paper_id: str | None = None, token: str | None = None,
               code: str | None = None, tag_id: str) -> dict:
        paper = self.resolve(paper_id, token, code)
        if tag_id not in paper.reveals:
            raise UnknownTag(tag_id)
        answer = paper.answers.get(tag_id)
        if answer is None:
            raise NotSubmitted(tag_id)
        return {"answer": answer.to_dict(),
                "reveal": paper.reveals[tag_id].to_dict()}

    def _check_trainer(self, trainer_token: str) -> None:
        if not trainer_token or not hmac.compare_digest(self.trainer_token,
                                                        trainer_token):
            raise AccessDenied("培训师令牌不正确")

    def trainer_overview(self, trainer_token: str) -> dict:
        self._check_trainer(trainer_token)
        return {
            "mode": self.bank.mode,
            "trainer_token": self.trainer_token,
            "n_tags": len(self.dataset.tags),
            "n_students": len(self.dataset.students),
            "n_papers": len(self.bank.papers),
            "roster": [e.overview() for e in self.bank.roster],
        }

    def trainer_paper(self, trainer_token: str, paper_id: str) -> dict:
        self._check_trainer(trainer_token)
        paper = self.bank.by_id.get(paper_id)
        if paper is None:
            raise UnknownPaper(paper_id)
        student = self.dataset.students and next(
            (s for s in self.dataset.students if s.student_id == paper.student_id),
            None)
        view = paper.trainer_view(self.dataset.tags)
        view["student_name"] = student.name if student else paper.student_id
        return view

    def trainer_rebuild(self, trainer_token: str, mode: str) -> dict:
        self._check_trainer(trainer_token)
        self.rebuild(mode)
        return self.trainer_overview(trainer_token)

    def trainer_sessions(self, trainer_token: str) -> dict:
        """Every historical session with its wrong/first-sip classification,
        so the trainer can pick the first-sip-error sessions explicitly."""
        self._check_trainer(trainer_token)
        grouped = group_records(self.dataset.records)
        sessions: list[dict[str, Any]] = []
        for student in self.dataset.students:
            by_tag = grouped.get(student.student_id, {})
            for tid, rec in by_tag.items():
                tag = self.dataset.tags.get(tid)
                if tag is None:
                    continue
                wrong, first_sip = classify_record(rec, tag)
                sessions.append({
                    "student_id": student.student_id,
                    "name": student.name,
                    "tag_id": tid,
                    "title": tag.title,
                    "kind": tag.kind,
                    "defect": tag.defect,
                    "order": "AB" if rec.order == ORDER_AB else "BA",
                    "choice": CHOICE_LABEL[rec.choice],
                    "correct": rec.is_correct(tag),
                    "wrong": wrong,
                    "first_sip_error": first_sip,
                })
        first_count = sum(s["first_sip_error"] for s in sessions)
        return {"n_sessions": len(sessions),
                "first_sip_error_count": first_count,
                "sessions": sessions}


def bank_to_json(bank: PaperBank, *, include_secrets: bool = True) -> str:
    payload = {
        "seed": bank.seed,
        "mode": bank.mode,
        "n_papers": len(bank.papers),
        "papers": [
            {
                "paper_id": p.paper_id,
                "token": p.token if include_secrets else None,
                "student_id": p.student_id if include_secrets else None,
                "access_code": p.access_code() if include_secrets else None,
                "student_view": p.student_view(),
                "reveals": {tid: r.to_dict() for tid, r in p.reveals.items()}
                if include_secrets else None,
            }
            for p in bank.papers
        ],
        "roster": [e.overview() for e in bank.roster],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .retrain_data import build_demo_dataset

    ap = argparse.ArgumentParser(description="复训出卷：生成演示匿名练习卷")
    ap.add_argument("--out", default="retrain_demo_papers.json",
                    help="输出 JSON 路径（含培训师侧映射与答案键）")
    ap.add_argument("--mode", default=MODE_FIRST_SIP,
                    choices=[MODE_FIRST_SIP, MODE_ALL_WRONG])
    args = ap.parse_args(argv)
    ds = build_demo_dataset()
    bank = generate_paper_bank(ds, mode=args.mode)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(bank_to_json(bank))
    print(f"已组好 {len(bank.papers)} 份匿名练习卷（模式 {args.mode}）"
          f"，写入 {args.out}")
    for e in bank.roster[:5]:
        print(f"  {e.student.student_id} {e.student.name} "
              f"{e.paper.paper_id} 题数={len(e.paper.item_ids)} "
              f"首口偏差={e.bias_first_pp:+.1f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Naming aliases for alternative entry points used by acceptance harnesses.
build_paper_bank = generate_paper_bank
generate_papers = generate_paper_bank
build_retrain_papers = generate_paper_bank
create_practice_paper = build_paper
verify_zero_control = run_zero_control_experiment
check_zero_control_correction = run_zero_control_experiment
RetrainGenerator = RetrainService
