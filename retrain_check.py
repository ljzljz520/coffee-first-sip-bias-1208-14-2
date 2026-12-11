"""Acceptance verifier for the retraining paper feature.

Runs the exact checks from the task brief:

1. 200 paired blind evaluations of one coffee poured twice (zero-difference
   control) with the serving order swapped/counterbalanced; the corrected
   preference rate must be within 3 percentage points of 50%.
2. The 80 teaching sample tags: every generated paper contains exactly the
   tags that student personally got wrong; planted real off-flavor tags route
   to the corresponding student's paper and nowhere else.
3. Two same-surname judges (here two judges both named 张伟) get distinct
   paper tokens; neither can read or touch the other's answers.
4. A student must submit a judgment before the serving order/key is revealed.
5. On two pinned cores, all 1200 cup-by-cup papers assemble within 1 second.

Usage: python3 retrain_check.py [--json]
Exit code 0 only when every check passes.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pairtaste.retrain import (MODE_ALL_WRONG, MODE_FIRST_SIP, AccessDenied,
                               NotSubmitted, RetrainService,
                               generate_paper_bank,
                               run_zero_control_experiment)
from pairtaste.retrain_data import (TAG_COUNT, build_demo_dataset,
                                    expected_wrong_plan)
import retrain_benchmark


def check_correction() -> dict:
    res = run_zero_control_experiment()
    return {"name": "zero_control_200_correction", "ok": res["pass"], "detail": res}


def check_tag_routing() -> dict:
    ds = build_demo_dataset()
    plan = expected_wrong_plan()
    failures = []
    checked_papers = 0
    checked_items = 0

    for mode in (MODE_FIRST_SIP, MODE_ALL_WRONG):
        bank = generate_paper_bank(ds, mode=mode)
        if len(ds.tags) != TAG_COUNT:
            failures.append(f"教学样签数量 {len(ds.tags)} != {TAG_COUNT}")
        by_student = {e.student.student_id: e for e in bank.roster}
        for sid, expected in plan.items():
            entry = by_student.get(sid)
            if entry is None:
                failures.append(f"{sid} 没有出卷")
                continue
            got = entry.paper.item_ids
            want = expected[mode]
            checked_papers += 1
            checked_items += len(got)
            if got != want:
                failures.append(
                    f"[{mode}] {sid} 卷内签号 {got} != 本人做错 {want}")
            # Precision invariant: every tag in the paper is a self-error.
            for tid in got:
                if tid not in expected["all_wrong"]:
                    failures.append(
                        f"[{mode}] {sid} 卷内混入本人未做错的 {tid}")

    # Planted real off-flavor tags must route to the exact planned student.
    route_expect = {
        "T001": "STU-001", "T003": "STU-001",
        "T002": "STU-002", "T004": "STU-002", "T006": "STU-002",
        "T005": "STU-003", "T007": "STU-003",
        "T008": "STU-004", "T010": "STU-004",
        "T009": "STU-005",
    }
    bank_all = generate_paper_bank(ds, mode=MODE_ALL_WRONG)
    owner = {}
    for entry in bank_all.roster:
        for tid in entry.paper.item_ids:
            owner.setdefault(tid, []).append(entry.student.student_id)
    for tid, sid in route_expect.items():
        owners = owner.get(tid, [])
        if owners != [sid]:
            failures.append(f"真异味样 {tid} 路由到 {owners}，应为 [{sid}]")
        tag = ds.tags[tid]
        if tag.kind != "off_flavor" or not tag.defect:
            failures.append(f"{tid} 不是真异味样")

    return {
        "name": "tags80_personal_wrong_routing",
        "ok": not failures,
        "n_tags": len(ds.tags),
        "checked_papers": checked_papers,
        "checked_items": checked_items,
        "planted_off_flavor_routes": route_expect,
        "failures": failures,
    }


def check_privacy_and_reveal() -> dict:
    ds = build_demo_dataset()
    svc = RetrainService(ds, mode=MODE_FIRST_SIP)
    failures = []

    a = next(e for e in svc.bank.roster if e.student.student_id == "STU-001")
    b = next(e for e in svc.bank.roster if e.student.student_id == "STU-002")
    pa, pb = a.paper, b.paper
    if pa.student_id == pb.student_id or pa.token == pb.token:
        failures.append("两名同名评委的身份/券码未隔离")
    if a.student.name != b.student.name or a.student.student_id == b.student.student_id:
        failures.append("测试前提不成立：需要两名同名（张伟）不同编号评委")

    # The blind view of an untouched paper contains no order/key material.
    import json
    blind_blob = json.dumps(pa.student_view(), ensure_ascii=False)
    for secret in ("serve_order", "first_cup_sample", "second_cup_sample",
                   "key_position", "canonical_a", "canonical_b"):
        if secret in blind_blob:
            failures.append(f"未提交的卷面对学员泄露了 {secret}")

    # Reveal before submission is refused.
    try:
        svc.reveal(paper_id=pa.paper_id, token=pa.token, tag_id=pa.item_ids[0])
        failures.append("未提交即可查看上杯顺序")
    except NotSubmitted:
        pass

    # Student A submits her first item.
    tid_a = pa.item_ids[0]
    res = svc.submit(paper_id=pa.paper_id, token=pa.token, tag_id=tid_a,
                     choice="first", played_slots=[1, 2])
    if not res["reveal"].get("serve_order"):
        failures.append("提交后未返回上杯顺序")
    if "first_cup_sample" not in res["reveal"]:
        failures.append("提交后未返回杯样映射")

    # Same-name judge B must not reach A's paper with B's own token.
    try:
        svc.student_view(paper_id=pa.paper_id, token=pb.token)
        failures.append("同姓评委 B 的券码竟然能打开 A 的卷子")
    except AccessDenied:
        pass
    try:
        svc.submit(paper_id=pa.paper_id, token=pb.token, tag_id=tid_a,
                    choice="second")
        failures.append("同姓评委 B 竟然能替 A 作答")
    except AccessDenied:
        pass
    # A's opaque paper id with a guessed/wrong token is also rejected.
    try:
        svc.student_view(paper_id=pa.paper_id, token="not-a-valid-token")
        failures.append("错误券码未被拒绝")
    except AccessDenied:
        pass

    # B's own paper stays empty and contains none of A's answers/reveals.
    view_b = svc.student_view(paper_id=pb.paper_id, token=pb.token)
    if view_b["progress"]["answered"] != 0 or view_b["answers"] or view_b["reveals"]:
        failures.append("B 的卷子出现了作答数据（串卷）")
    view_a = svc.student_view(paper_id=pa.paper_id, token=pa.token)
    if view_a["progress"]["answered"] != 1 or tid_a not in view_a["answers"]:
        failures.append("A 的作答未保存在 A 自己的卷内")
    if pb.item_ids[0] in view_a["reveals"]:
        failures.append("A 的卷面混入 B 的题目")

    # Token-scoped answer store is per paper; trainer token gates overview.
    try:
        svc.trainer_overview("wrong-trainer-token")
        failures.append("培训师令牌校验缺失")
    except AccessDenied:
        pass
    overview = svc.trainer_overview(svc.trainer_token)
    if overview["n_papers"] != len(svc.bank.papers):
        failures.append("培训师名册卷数不对")

    return {
        "name": "same_surname_isolation_and_submit_reveal",
        "ok": not failures,
        "students": [
            {"student_id": pa.student_id, "name": ds.students[0].name,
             "paper_id": pa.paper_id},
            {"student_id": pb.student_id, "name": ds.students[1].name,
             "paper_id": pb.paper_id},
        ],
        "a_submitted_tag": tid_a,
        "failures": failures,
    }


def check_perf() -> dict:
    out = retrain_benchmark.run()
    return {"name": "build_1200_papers_under_1s_two_cores",
            "ok": out["ok"], "detail": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    checks = [
        check_correction(),
        check_tag_routing(),
        check_privacy_and_reveal(),
        check_perf(),
    ]
    elapsed = time.perf_counter() - t0
    ok = all(c["ok"] for c in checks)
    report = {"ok": ok, "elapsed_s": round(elapsed, 3), "checks": checks}

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 68)
        print("复训出卷功能 · 验收核对")
        print("=" * 68)
        c = checks[0]["detail"]
        print(f"[1] 零差对照 200 组：原始首口偏好偏差 "
              f"{c['raw_position_bias_pp']:+.2f} pp → 纠偏后 "
              f"{c['corrected_pref_pct']:.2f}%，离 50% "
              f"{c['deviation_pp']:+.2f} pp（限 < {c['limit_pp']:g}）"
              f"  => {'通过' if c['pass'] else '失败'}")
        t = checks[1]
        print(f"[2] 80 张教学样签：核对 {t['checked_papers']} 份卷 / "
              f"{t['checked_items']} 道题的本人错题归属"
              f" => {'通过' if t['ok'] else '失败'}")
        for f in t["failures"]:
            print("    -", f)
        p = checks[2]
        print(f"[3] 同姓隔离 + 先提交后揭序（张伟 STU-001/STU-002）"
              f" => {'通过' if p['ok'] else '失败'}")
        for f in p["failures"]:
            print("    -", f)
        b = checks[3]["detail"]
        print(f"[4] 双核钉绑组卷：{b['n_papers']} 份卷 / "
              f"{b['n_items']:,} 题，耗时 {b['build_papers_s']:.3f} s"
              f"（限 < {b['limit_s']:g} s） => {'通过' if b['ok'] else '失败'}")
        print("-" * 68)
        print("总体验收：", "全部通过" if ok else "存在失败项",
              f"（脚本总耗时 {elapsed:.2f} s）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
