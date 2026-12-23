#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""sfx-pack-af: local HTTP server behind the blind A/B rating page.

Standard library only. It listens on 127.0.0.1, appends ratings to
ratings.jsonl and writes approved.json using the rules in sfx_approve.py.
Slugs in URLs are matched against the manifest before any file is opened.

Usage:
    uv run serve.py
    uv run serve.py --port 9472
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sfx_approve import Verdict, approve

# ----- CFG ------------------------------------------------------------------


class CFG:
    """Shared tunables."""

    HOST: str = "127.0.0.1"
    PORT: int = 9471
    APP_DIR: Path = Path(__file__).resolve().parent
    WIDGET: Path = APP_DIR / "rate.html"
    MANIFEST: Path = APP_DIR / "candidates.json"
    WAV_DIR: Path = APP_DIR / "candidates"
    RATINGS: Path = APP_DIR / "ratings.jsonl"
    APPROVED: Path = APP_DIR / "approved.json"
    MAX_BODY_BYTES: int = 64 * 1024


# ----- state ----------------------------------------------------------------


def _manifest() -> dict:
    if not CFG.MANIFEST.exists():
        raise SystemExit(
            f"[ERROR] {CFG.MANIFEST} is missing. Run: uv run gen_candidates.py"
        )
    return json.loads(CFG.MANIFEST.read_text(encoding="utf-8"))


class LedgerError(Exception):
    """ratings.jsonl holds something that cannot be used."""


# Requests run on separate threads; ledger reads and writes take turns.
LEDGER_LOCK = threading.Lock()


def _records() -> list[dict]:
    """Read the append-only ledger. A damaged line raises, it is never skipped."""
    if not CFG.RATINGS.exists():
        return []
    out: list[dict] = []
    try:
        text = CFG.RATINGS.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerError(f"{CFG.RATINGS.name} is not valid utf-8: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{CFG.RATINGS.name} line {lineno} is not valid json: {exc}") from exc
        if not isinstance(record, dict):
            raise LedgerError(f"{CFG.RATINGS.name} line {lineno} is not a json object")
        out.append(record)
    return out


def _verdict(candidates: list[dict]) -> tuple[list[dict], Verdict]:
    """The ledger's records and what they add up to under the approval rules."""
    records = _records()
    try:
        return records, approve(candidates, records)
    except ValueError as exc:
        raise LedgerError(f"{CFG.RATINGS.name}: {exc}") from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


REQUIRED_RATING_KEYS = ("category", "a_slug", "b_slug", "winner_slug", "score_a", "score_b")


def _validate_rating(payload: dict, slugs: set[str]) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("a rating must be a json object")
    missing = [k for k in REQUIRED_RATING_KEYS if k not in payload]
    if missing:
        raise ValueError(f"rating is missing keys: {', '.join(missing)}")
    for key in ("a_slug", "b_slug", "winner_slug"):
        if not isinstance(payload[key], str) or payload[key] not in slugs:
            raise ValueError(f"{key}={payload[key]!r} is not a known candidate slug")
    if payload["a_slug"] == payload["b_slug"]:
        raise ValueError("a candidate cannot be compared against itself")
    if payload["winner_slug"] not in (payload["a_slug"], payload["b_slug"]):
        raise ValueError("winner_slug must be one side of the pair")
    for key in ("score_a", "score_b"):
        if type(payload[key]) is not int or not 1 <= payload[key] <= 5:
            raise ValueError(f"{key} must be an int 1 to 5, got {payload[key]!r}")
    return {
        "ts": _now(),
        "category": str(payload["category"]),
        "a_slug": payload["a_slug"],
        "b_slug": payload["b_slug"],
        "winner_slug": payload["winner_slug"],
        "score_a": payload["score_a"],
        "score_b": payload["score_b"],
    }


# ----- http -----------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "sfx-pack-af/1.0"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"  {self.address_string()} {fmt % args}\n")

    # ----- helpers ----------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, indent=2).encode("utf-8"), "application/json")

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("empty request body")
        if length > CFG.MAX_BODY_BYTES:
            raise ValueError(f"body of {length} bytes exceeds the {CFG.MAX_BODY_BYTES} byte limit")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _local_host(self) -> bool:
        """Refuse other Host names, which blocks DNS rebinding from web pages."""
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._json(403, {"error": "this server only answers to 127.0.0.1 or localhost"})
        return False

    # ----- routes -----------------------------------------------------------

    def do_GET(self) -> None:
        if not self._local_host():
            return
        try:
            self._get()
        except LedgerError as exc:
            self._json(500, {"error": str(exc)})

    def _get(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/rate.html"):
            self._send(200, CFG.WIDGET.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            man = _manifest()
            recs, verdict = _verdict(man["candidates"])
            self._json(200, {
                "manifest": man,
                "records": recs,
                "verdict": verdict.as_dict(),
            })
        elif path.startswith("/candidates/") and path.endswith(".wav"):
            slug = path[len("/candidates/"):-len(".wav")]
            known = {c["slug"] for c in _manifest()["candidates"]}
            if slug not in known:
                self._json(404, {"error": f"unknown slug {slug!r}"})
                return
            self._send(200, (CFG.WAV_DIR / f"{slug}.wav").read_bytes(), "audio/wav")
        else:
            self._json(404, {"error": f"no route for {path}"})

    def do_POST(self) -> None:
        if not self._local_host():
            return
        # A page on another site cannot send this type without a CORS preflight,
        # which this server does not answer.
        if self.headers.get("Content-Type") != "application/json":
            self._json(415, {"error": "Content-Type must be application/json"})
            return
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/rating":
                man = _manifest()
                slugs = {c["slug"] for c in man["candidates"]}
                row = _validate_rating(self._read_body(), slugs)
                with LEDGER_LOCK:
                    _verdict(man["candidates"])  # refuse before writing to a bad ledger
                    # A hand-edited ledger may lack its final newline.
                    if CFG.RATINGS.exists() and CFG.RATINGS.read_bytes()[-1:] not in (b"", b"\n"):
                        row_prefix = "\n"
                    else:
                        row_prefix = ""
                    with CFG.RATINGS.open("a", encoding="utf-8") as fh:
                        fh.write(row_prefix + json.dumps(row) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                    recs, verdict = _verdict(man["candidates"])
                self._json(200, {
                    "stored": row,
                    "total": len(recs),
                    "verdict": verdict.as_dict(),
                })
            elif path == "/api/approve":
                man = _manifest()
                _, verdict = _verdict(man["candidates"])
                if not verdict.ready:
                    self._json(409, verdict.as_dict())
                    return
                payload = {
                    "generated_utc": _now(),
                    "source": CFG.RATINGS.name,
                    **verdict.as_dict(),
                    "pack": [
                        {"slug": t.slug, "category": t.category,
                         "mean_score": round(t.mean_score, 2),
                         "win_rate": round(t.win_rate, 3)}
                        for t in verdict.tallies if t.approved
                    ],
                }
                CFG.APPROVED.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                self._json(200, {"written": CFG.APPROVED.name, **payload})
            else:
                self._json(404, {"error": f"no route for {path}"})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except LedgerError as exc:
            self._json(500, {"error": str(exc)})


class Server(ThreadingHTTPServer):
    # Allows a quick restart on macOS and Linux. On Windows the same option
    # would let two servers share a port, so it stays off there.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def _refuse_if_busy(host: str, port: int) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        if probe.connect_ex((host, port)) == 0:
            raise SystemExit(
                f"[ERROR] {host}:{port} already has a listener. Stop it, or pass --port."
            )
    finally:
        probe.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the sfx-pack-af blind rating widget.")
    ap.add_argument("--port", type=int, default=CFG.PORT, help=f"default {CFG.PORT}")
    args = ap.parse_args()

    man = _manifest()
    for cand in man["candidates"]:
        wav = CFG.WAV_DIR / f"{cand['slug']}.wav"
        if not wav.exists():
            raise SystemExit(f"[ERROR] {wav} is missing. Run: uv run gen_candidates.py")

    _refuse_if_busy(CFG.HOST, args.port)
    try:
        httpd = Server((CFG.HOST, args.port), Handler)
    except OSError as exc:
        raise SystemExit(f"[ERROR] could not bind {CFG.HOST}:{args.port}: {exc}") from exc

    url = f"http://{CFG.HOST}:{args.port}/"
    print(f"[OK] sfx-pack-af rating widget on {url}")
    print(f"[OK] {len(man['candidates'])} candidates, ratings ledger {CFG.RATINGS}")
    print("     keys: 1 = A wins, 2 = B wins, space = replay, 1-5 on the score rows")
    print("     ctrl-c to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[OK] stopped")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
