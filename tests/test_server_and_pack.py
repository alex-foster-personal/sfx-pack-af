"""The running server, and the bundled sounds against the generator."""
from __future__ import annotations

import http.client
import json
import threading
import wave
from pathlib import Path

import gen_candidates as gen
import numpy as np
import pytest
import serve

APP_DIR = Path(__file__).resolve().parent.parent


def _samples(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int32)


def test_bundled_sounds_come_from_the_generator(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gen.CFG, "OUT_DIR", tmp_path)
    monkeypatch.setattr(gen.CFG, "MANIFEST", tmp_path / "candidates.json")
    monkeypatch.setattr("sys.argv", ["gen_candidates.py"])
    gen.main()
    fresh_doc = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    bundled = json.loads((APP_DIR / "candidates.json").read_text(encoding="utf-8"))
    rows, kept_rows = fresh_doc.pop("candidates"), bundled.pop("candidates")
    assert fresh_doc == bundled
    assert len(rows) == len(kept_rows)
    for row, kept_row in zip(rows, kept_rows):
        # Measured values get the same kind of slack as the samples below.
        assert row == pytest.approx(kept_row, abs=0.011), row["slug"]
        name = f"{row['slug']}.wav"
        fresh, kept = _samples(tmp_path / name), _samples(APP_DIR / "candidates" / name)
        assert fresh.shape == kept.shape, name
        # A couple of steps of slack for maths library differences between machines.
        assert np.max(np.abs(fresh - kept)) <= 2, name


@pytest.fixture
def server(tmp_path: Path, monkeypatch):
    """A real server on a free loopback port, writing only into tmp_path."""
    monkeypatch.setattr(serve.CFG, "RATINGS", tmp_path / "ratings.jsonl")
    monkeypatch.setattr(serve.CFG, "APPROVED", tmp_path / "approved.json")
    httpd = serve.Server(("127.0.0.1", 0), serve.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _call(port: int, method: str, path: str, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    if headers is None:
        headers = {"Content-Type": "application/json"}
    conn.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
    res = conn.getresponse()
    data = res.read()
    conn.close()
    return res.status, data


def _rating(a: str, b: str) -> dict:
    return {"category": "done", "a_slug": a, "b_slug": b,
            "winner_slug": a, "score_a": 5, "score_b": 2}


def test_serves_the_page_and_a_wav(server: int) -> None:
    status, page = _call(server, "GET", "/")
    assert status == 200 and b"sfx-pack-af blind rating" in page
    status, wav = _call(server, "GET", "/candidates/klaxon.wav")
    assert status == 200 and wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"


def test_unknown_and_traversal_paths_are_404(server: int) -> None:
    assert _call(server, "GET", "/candidates/nope.wav")[0] == 404
    assert _call(server, "GET", "/candidates/../../etc/passwd.wav")[0] == 404
    # This one resolves to a real wav, so only the slug check can refuse it.
    assert _call(server, "GET", "/candidates/../candidates/klaxon.wav")[0] == 404


def test_rating_then_export(server: int, tmp_path: Path) -> None:
    assert _call(server, "POST", "/api/approve")[0] == 409
    rows = json.loads(serve.CFG.MANIFEST.read_text(encoding="utf-8"))["candidates"]
    slugs = [r["slug"] for r in rows]
    for _ in range(3):
        for a, b in zip(slugs[::2], slugs[1::2]):
            assert _call(server, "POST", "/api/rating", _rating(a, b))[0] == 200
    assert _call(server, "POST", "/api/approve")[0] == 200
    out = json.loads((tmp_path / "approved.json").read_text(encoding="utf-8"))
    assert out["approved"] == slugs[::2]


def test_rating_after_a_ledger_without_final_newline(server: int, tmp_path: Path) -> None:
    ledger = tmp_path / "ratings.jsonl"
    good = _rating("klaxon", "two-tone-siren")
    ledger.write_text(json.dumps(good), encoding="utf-8")
    assert _call(server, "POST", "/api/rating", good)[0] == 200
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 2


def test_bad_rating_is_400_and_stores_nothing(server: int, tmp_path: Path) -> None:
    bad = _rating("klaxon", "two-tone-siren") | {"score_a": 9}
    assert _call(server, "POST", "/api/rating", bad)[0] == 400
    assert _call(server, "POST", "/api/rating", 5)[0] == 400
    assert not (tmp_path / "ratings.jsonl").exists()


def test_cross_site_requests_are_refused(server: int, tmp_path: Path) -> None:
    good = _rating("klaxon", "two-tone-siren")
    assert _call(server, "POST", "/api/rating", good, {"Content-Type": "text/plain"})[0] == 415
    rebound = {"Host": "example.com", "Content-Type": "application/json"}
    assert _call(server, "POST", "/api/rating", good, rebound)[0] == 403
    assert _call(server, "GET", "/api/state", headers=rebound)[0] == 403
    assert not (tmp_path / "ratings.jsonl").exists()


def test_damaged_ledger_is_reported(server: int, tmp_path: Path) -> None:
    (tmp_path / "ratings.jsonl").write_text("{broken\n", encoding="utf-8")
    status, data = _call(server, "GET", "/api/state")
    assert status == 500 and b"line 1" in data


@pytest.mark.parametrize("line", [
    json.dumps(_rating("klaxon", "renamed-since")),
    "[1, 2]",
    json.dumps(_rating("klaxon", "two-tone-siren") | {"a_slug": []}),
])
def test_unusable_ledger_line_is_reported_and_nothing_is_added(
    server: int, tmp_path: Path, line: str,
) -> None:
    """[if] a rating is stored and then answered with an error [then broken]"""
    ledger = tmp_path / "ratings.jsonl"
    ledger.write_text(line + "\n", encoding="utf-8")
    assert _call(server, "GET", "/api/state")[0] == 500
    assert _call(server, "POST", "/api/approve")[0] == 500
    assert _call(server, "POST", "/api/rating", _rating("klaxon", "two-tone-siren"))[0] == 500
    assert ledger.read_text(encoding="utf-8") == line + "\n"


def test_ledger_that_is_not_text_is_reported(server: int, tmp_path: Path) -> None:
    (tmp_path / "ratings.jsonl").write_bytes(b"\xff\n")
    status, data = _call(server, "GET", "/api/state")
    assert status == 500 and b"not valid utf-8" in data


@pytest.mark.parametrize("change", [{"a_slug": []}, {"winner_slug": {}}, {"score_a": True}])
def test_wrongly_typed_rating_is_400(server: int, tmp_path: Path, change: dict) -> None:
    bad = _rating("klaxon", "two-tone-siren") | change
    assert _call(server, "POST", "/api/rating", bad)[0] == 400
    assert not (tmp_path / "ratings.jsonl").exists()
