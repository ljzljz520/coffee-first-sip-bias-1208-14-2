"""Web window for the paired-tasting panel (stdlib only).

Run:  python3 run_app.py [--port 8000]
"""

import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .engine import replay
from .model import (ORDER_AB, ORDER_BA, CHOICE_FIRST, CHOICE_SECOND,
                    BallotLog, Flight)
from .scenario import SAME_POT_THRESHOLD_PP, build_scenario
from .retrain import RetrainError
from .retrain_data import build_demo_service

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"
RETRAIN_HTML = Path(__file__).resolve().parent / "static" / "retrain.html"
BENCHMARK = ROOT / "benchmark.py"

STATE = {}


def reset_state():
    STATE.clear()
    STATE.update(build_scenario())
    STATE["last_replay_ms"] = None
    STATE["retrain"] = build_demo_service()


def lean_text(overall):
    pos = overall["pos_bias_pp"]
    if pos is None or overall["lean"] == "even":
        return "整体在两口之间基本持平"
    if overall["lean"] == "first":
        return f"整体更偏向第一口（先上的那杯，{pos:+.2f} pp）"
    return f"整体更偏向第二口（后上的那杯，{pos:+.2f} pp）"


def state_json(swap=False):
    t0 = time.perf_counter()
    res = replay(STATE["log"], [f.id for f in STATE["flights"]], swap=swap)
    STATE["last_replay_ms"] = (time.perf_counter() - t0) * 1000.0

    cal = STATE["calibration"]
    flights_out = []
    for flight, row in zip(STATE["flights"], res["flights"]):
        out = dict(row)
        out.update(
            name=flight.name,
            kind=flight.kind,
            sample_a=flight.sample_a,
            sample_b=flight.sample_b,
            serving_order="AB" if flight.serving_order == ORDER_AB else "BA",
        )
        if row["diff_pp"] is None:
            out["verdict"] = {"ok": False, "text": "暂无有效票"}
        elif flight.kind == "same_pot":
            ok = abs(row["diff_pp"]) < SAME_POT_THRESHOLD_PP
            out["verdict"] = {
                "ok": ok,
                "text": (f"去偏偏好差 {abs(row['diff_pp']):.2f} pp"
                         f"（阈值 < {SAME_POT_THRESHOLD_PP:g} pp）"),
            }
        else:
            ok = cal["lo"] <= row["diff_pp"] <= cal["hi"]
            out["verdict"] = {
                "ok": ok,
                "text": (f"偏好差 {row['diff_pp']:.2f} pp，"
                         f"标定区间 [{cal['lo']:.2f}, {cal['hi']:.2f}] pp"),
            }
        flights_out.append(out)

    names = {f.id: f.name for f in STATE["flights"]}
    incomplete = [
        {**rec, "flight_name": names.get(rec["flight_id"], "?")}
        for rec in reversed(STATE["log"].incomplete_records[-1000:])
    ]
    return {
        "swap_view": swap,
        "flights": flights_out,
        "overall": res["overall"],
        "lean_text": lean_text(res["overall"]),
        "n_complete": res["n_complete"],
        "n_incomplete": res["n_incomplete"],
        "incomplete_records": incomplete,
        "calibration": cal,
        "threshold_pp": SAME_POT_THRESHOLD_PP,
        "replay_ms": STATE["last_replay_ms"],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "PairTaste/1.0"

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self._send_html(INDEX_HTML)
        elif url.path in ("/retrain", "/retrain.html"):
            self._send_html(RETRAIN_HTML)
        elif url.path == "/api/state":
            swap = parse_qs(url.query).get("swap", ["0"])[0] == "1"
            self._send_json(state_json(swap=swap))
        elif url.path.startswith("/api/retrain/"):
            self._handle_retrain_get(url)
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            if url.path.startswith("/api/flights/") and url.path.endswith("/swap"):
                fid = int(url.path.split("/")[3])
                flight = next(f for f in STATE["flights"] if f.id == fid)
                order = flight.swap_serving_order()
                self._send_json({"flight_id": fid,
                                 "serving_order": "AB" if order == ORDER_AB else "BA"})
            elif url.path == "/api/ballots":
                self._send_json(self._add_ballot(self._read_json()))
            elif url.path == "/api/replay":
                body = self._read_json()
                self._send_json(state_json(swap=bool(body.get("swap"))))
            elif url.path == "/api/reset":
                reset_state()
                self._send_json(state_json())
            elif url.path == "/api/benchmark":
                self._send_json(self._run_benchmark())
            elif url.path.startswith("/api/retrain/"):
                self._handle_retrain_post(url, self._read_json())
            else:
                self._send_json({"error": "not found"}, 404)
        except (ValueError, KeyError) as exc:
            self._send_json({"error": str(exc)}, 400)

    def _retrain_service(self):
        svc = STATE.get("retrain")
        if svc is None:
            reset_state()
            svc = STATE["retrain"]
        return svc

    def _send_retrain_error(self, exc):
        self._send_json({"error": exc.code, "message": str(exc)}, exc.status)

    def _handle_retrain_get(self, url):
        q = parse_qs(url.query)
        get = lambda key, default=None: q.get(key, [default])[0]
        path = url.path
        svc = self._retrain_service()
        try:
            if path == "/api/retrain/boot":
                overview = svc.trainer_overview(svc.trainer_token)
                self._send_json({"trainer_token": svc.trainer_token, **overview})
                return
            prefix = "/api/retrain/papers/"
            if path.startswith(prefix):
                rest = path[len(prefix):]
                parts = [p for p in rest.split("/") if p]
                paper_id = parts[0] if parts else None
                token = get("token")
                code = get("code")
                if len(parts) == 2 and parts[1] == "reveal":
                    tag_id = get("tag_id")
                    self._send_json(svc.reveal(
                        paper_id=paper_id, token=token, code=code, tag_id=tag_id))
                    return
                if len(parts) == 1:
                    self._send_json(svc.student_view(
                        paper_id=paper_id, token=token, code=code))
                    return
            self._send_json({"error": "not found"}, 404)
        except RetrainError as exc:
            self._send_retrain_error(exc)

    def _handle_retrain_post(self, url, body):
        path = url.path
        svc = self._retrain_service()
        try:
            if path == "/api/retrain/trainer/overview":
                self._send_json(svc.trainer_overview(str(body.get("trainer_token") or "")))
                return
            if path == "/api/retrain/trainer/paper":
                self._send_json(svc.trainer_paper(
                    str(body.get("trainer_token") or ""),
                    str(body.get("paper_id") or "")))
                return
            if path == "/api/retrain/trainer/sessions":
                self._send_json(svc.trainer_sessions(
                    str(body.get("trainer_token") or "")))
                return
            if path == "/api/retrain/trainer/rebuild":
                mode = str(body.get("mode") or "first_sip")
                self._send_json(svc.trainer_rebuild(
                    str(body.get("trainer_token") or ""), mode))
                return
            prefix = "/api/retrain/papers/"
            if path.startswith(prefix) and path.endswith("/answer"):
                rest = path[len(prefix):-len("/answer")]
                paper_id = rest.strip("/") or None
                self._send_json(svc.submit(
                    paper_id=paper_id,
                    token=body.get("token"),
                    code=body.get("code"),
                    tag_id=str(body.get("tag_id") or ""),
                    choice=body.get("choice"),
                    played_slots=body.get("played_slots") or ()))
                return
            self._send_json({"error": "not found"}, 404)
        except RetrainError as exc:
            self._send_retrain_error(exc)

    def _add_ballot(self, body):
        fid = int(body["flight_id"])
        flight = next(f for f in STATE["flights"] if f.id == fid)
        taster = str(body.get("taster") or "匿名")
        tasted_first = bool(body.get("tasted_first"))
        tasted_second = bool(body.get("tasted_second"))
        order = flight.serving_order

        if not (tasted_first and tasted_second):
            if not tasted_first and not tasted_second:
                missed = "both"
            else:
                missed = "first" if not tasted_first else "second"
            record = {
                "seq": len(STATE["log"].incomplete_records),
                "taster": taster,
                "flight_id": fid,
                "order": "AB" if order == ORDER_AB else "BA",
                "missed": missed,
                "source": "live",
            }
            STATE["log"].append_incomplete(fid, record)
            return {"status": "incomplete", "record": record}

        choice = body.get("choice")
        if choice not in ("first", "second"):
            raise ValueError("两杯都喝过后必须选出更喜欢的一杯")
        choice_idx = CHOICE_FIRST if choice == "first" else CHOICE_SECOND
        STATE["log"].append_complete(fid, order, choice_idx)
        return {"status": "counted"}

    def _run_benchmark(self):
        proc = subprocess.run(
            [sys.executable, str(BENCHMARK), "--json"],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0:
            return {"error": proc.stderr.strip()[-500:]}
        return json.loads(proc.stdout)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    port = 8000
    if "--port" in argv:
        port = int(argv[argv.index("--port") + 1])
    reset_state()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"对饮评测窗口: http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
