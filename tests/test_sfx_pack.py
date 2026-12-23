"""sfx-pack-af tests.

Loudness is measured again from the wav files on disk, the manifest is checked
against those files in both directions, and the approval thresholds are tested
from both sides of each boundary on a hand-worked fixture.

Run:
    uv run --no-project --with pytest --with 'numpy>=1.26' pytest -q
"""
from __future__ import annotations

import json
import wave
from pathlib import Path

import gen_candidates as gen
import numpy as np
import pytest
import serve
from sfx_approve import MIN_RATINGS, MIN_SCORE, MIN_WIN_RATE, approve, tally

APP_DIR = Path(__file__).resolve().parent.parent
WAV_DIR = APP_DIR / "candidates"
MANIFEST = APP_DIR / "candidates.json"


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1, f"{path.name} is not mono"
        assert w.getsampwidth() == 2, f"{path.name} is not 16-bit"
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0, rate


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST.exists(), "candidates.json missing, run gen_candidates.py"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _slugs(manifest: dict) -> list[str]:
    return [c["slug"] for c in manifest["candidates"]]


# ----- 1. loudness ----------------------------------------------------------


def test_peak_under_ceiling(manifest: dict) -> None:
    """[if] any wav breaches the -1 dBFS peak ceiling [then broken]"""
    ceiling = 10.0 ** (gen.CFG.PEAK_CEILING_DB / 20.0)
    for slug in _slugs(manifest):
        x, _ = _read_wav(WAV_DIR / f"{slug}.wav")
        peak = float(np.max(np.abs(x)))
        assert peak <= ceiling + 1e-4, (
            f"{slug}: peak {20 * np.log10(peak):.2f} dBFS over the "
            f"{gen.CFG.PEAK_CEILING_DB} dBFS ceiling"
        )


def test_rms_on_target(manifest: dict) -> None:
    """[if] a wav's RMS sits outside RMS_TARGET_DB +/- RMS_TOLERANCE_DB [then broken]"""
    for slug in _slugs(manifest):
        x, _ = _read_wav(WAV_DIR / f"{slug}.wav")
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(np.square(x)))))
        assert abs(rms_db - gen.CFG.RMS_TARGET_DB) <= gen.CFG.RMS_TOLERANCE_DB, (
            f"{slug}: RMS {rms_db:.2f} dBFS off the {gen.CFG.RMS_TARGET_DB} dBFS target"
        )


def test_wavs_are_44k1(manifest: dict) -> None:
    """[if] a wav is not 44.1 kHz [then broken]"""
    for slug in _slugs(manifest):
        _, rate = _read_wav(WAV_DIR / f"{slug}.wav")
        assert rate == gen.CFG.SAMPLE_RATE, f"{slug}: {rate} Hz"


def test_normalize_leaves_a_low_crest_signal_unshaped() -> None:
    """A sine already fits the window, so no waveshaping should be applied."""
    t = gen.SYN.t(0.5)
    loud = gen.normalize(gen.SYN.sine(t, 440.0))
    assert loud.drive == 0.0
    assert loud.rms_db == pytest.approx(gen.CFG.RMS_TARGET_DB, abs=0.01)


def test_normalize_shapes_a_high_crest_signal_onto_target() -> None:
    """A percussive decay cannot reach the RMS target unshaped, so drive must engage.

    tau 5 ms over 500 ms is a ~25 dB crest factor, well outside the 17 dB the
    target and ceiling allow together.
    """
    t = gen.SYN.t(0.5)
    loud = gen.normalize(gen.SYN.sine(t, 900.0) * gen.SYN.expdecay(t, 0.005))
    assert loud.drive > 0.0
    assert loud.rms_db == pytest.approx(gen.CFG.RMS_TARGET_DB, abs=0.05)
    assert loud.peak_db <= gen.CFG.PEAK_CEILING_DB + 1e-6


def test_normalize_refuses_an_impossibly_sparse_signal() -> None:
    """Negative control: a source that CANNOT reach the target raises, never ships quiet.

    64 samples of signal in half a second is far past what any drive can lift, so
    a green result here would mean the guard is not connected to anything.
    """
    x = np.zeros(gen.CFG.SAMPLE_RATE // 2)
    x[:64] = np.linspace(1.0, 0.0, 64)
    with pytest.raises(ValueError, match="too sparse"):
        gen.normalize(x)


def test_normalize_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN or inf"):
        gen.normalize(np.array([0.1, float("nan"), 0.2]))


def test_write_wav_rejects_full_scale(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="clipping"):
        gen.write_wav(tmp_path / "x.wav", np.array([0.0, 1.0, 0.0]))


# ----- 2. manifest schema ---------------------------------------------------

REQUIRED_KEYS = {"slug", "category", "duration_s", "rms_db", "peak_db", "shaper_drive", "recipe"}
CATEGORIES = {"done", "attention", "error", "alarm"}


def test_manifest_row_count_and_keys(manifest: dict) -> None:
    """[if] candidates.json has other than 24 rows, or a row missing a key [then broken]"""
    rows = manifest["candidates"]
    assert len(rows) == 24, f"expected 24 candidates, got {len(rows)}"
    for row in rows:
        assert REQUIRED_KEYS <= set(row), f"{row.get('slug')} missing {REQUIRED_KEYS - set(row)}"
        assert row["recipe"].strip(), f"{row['slug']} has an empty recipe"


def test_six_per_category(manifest: dict) -> None:
    """[if] a category holds a number of candidates other than 6 [then broken]"""
    counts: dict[str, int] = {}
    for row in manifest["candidates"]:
        assert row["category"] in CATEGORIES, f"{row['slug']}: unknown category {row['category']}"
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    assert counts == {c: 6 for c in CATEGORIES}, counts


def test_durations_in_window(manifest: dict) -> None:
    """[if] a wav is outside 0.3 to 2.0 s, or its row says otherwise [then broken]"""
    for row in manifest["candidates"]:
        x, rate = _read_wav(WAV_DIR / f"{row['slug']}.wav")
        seconds = x.size / rate
        assert 0.3 <= seconds <= 2.0, f"{row['slug']}: {seconds}s"
        assert row["duration_s"] == pytest.approx(seconds, abs=0.001), row["slug"]


def test_slugs_unique_and_url_safe(manifest: dict) -> None:
    slugs = _slugs(manifest)
    assert len(set(slugs)) == len(slugs), "duplicate slug"
    for s in slugs:
        assert s.replace("-", "").isalnum(), f"{s} is not url-safe"


def test_manifest_and_disk_agree_both_ways(manifest: dict) -> None:
    """[if] a manifest row has no wav, or a wav has no row [then broken]"""
    on_disk = {p.stem for p in WAV_DIR.glob("*.wav")}
    in_manifest = set(_slugs(manifest))
    assert in_manifest - on_disk == set(), f"rows with no wav: {in_manifest - on_disk}"
    assert on_disk - in_manifest == set(), f"wavs with no row: {on_disk - in_manifest}"


# ----- 3. approve thresholds ------------------------------------------------

FIXTURE_CANDIDATES = [
    {"slug": "alpha", "category": "done"},
    {"slug": "beta", "category": "done"},
    {"slug": "gamma", "category": "done"},
    {"slug": "delta", "category": "done"},
]


def _rec(a: str, b: str, winner: str, sa: int, sb: int) -> dict:
    return {"category": "done", "a_slug": a, "b_slug": b,
            "winner_slug": winner, "score_a": sa, "score_b": sb}


# Worked by hand, deliberately not read off the implementation:
#   alpha  5 rated, 3 wins -> 0.600 exactly, scores 4,4,4,4,4 -> 4.00 exactly => APPROVED
#   beta   4 rated, 3 wins -> 0.750,         scores 4,4,4,3   -> 3.75         => no (mean)
#   gamma  4 rated, 1 win  -> 0.250,         scores 5,5,3,5   -> 4.50         => no (win rate)
#   delta  3 rated, 1 win  -> 0.333,         scores 2,4,4     -> 3.33         => no (both)
FIXTURE_RECORDS = [
    _rec("alpha", "beta", "alpha", 4, 4),
    _rec("alpha", "gamma", "alpha", 4, 5),
    _rec("alpha", "delta", "alpha", 4, 2),
    _rec("alpha", "beta", "beta", 4, 4),
    _rec("alpha", "gamma", "gamma", 4, 5),
    _rec("beta", "gamma", "beta", 4, 3),
    _rec("beta", "delta", "beta", 3, 4),
    _rec("gamma", "delta", "delta", 5, 4),
]


def test_tally_matches_hand_worked_numbers() -> None:
    by_slug = {t.slug: t for t in tally(FIXTURE_CANDIDATES, FIXTURE_RECORDS)}
    assert (by_slug["alpha"].ratings, by_slug["alpha"].wins) == (5, 3)
    assert by_slug["alpha"].mean_score == pytest.approx(4.00)
    assert by_slug["alpha"].win_rate == pytest.approx(0.60)
    assert by_slug["beta"].mean_score == pytest.approx(3.75)
    assert by_slug["gamma"].win_rate == pytest.approx(0.25)
    assert by_slug["delta"].ratings == 3


def test_exactly_at_the_bar_is_approved() -> None:
    """[if] mean exactly MIN_SCORE and win rate exactly MIN_WIN_RATE is rejected [then broken]"""
    verdict = approve(FIXTURE_CANDIDATES, FIXTURE_RECORDS)
    assert verdict.ready is True, verdict.reason
    assert verdict.approved == ("alpha",)


def test_a_hair_under_the_score_bar_is_rejected() -> None:
    """The overshoot control: passing the bar must not be an accident of rounding."""
    records = [dict(r) for r in FIXTURE_RECORDS]
    records[0]["score_a"] = 3  # alpha mean 4.00 -> 3.80
    verdict = approve(FIXTURE_CANDIDATES, records)
    assert verdict.ready is True
    assert "alpha" not in verdict.approved


def test_a_hair_under_the_win_bar_is_rejected() -> None:
    records = [dict(r) for r in FIXTURE_RECORDS]
    records[2]["winner_slug"] = "delta"  # alpha 3 wins of 5 -> 2 of 5 = 0.40
    verdict = approve(FIXTURE_CANDIDATES, records)
    assert verdict.ready is True
    assert "alpha" not in verdict.approved


def test_export_refused_while_any_candidate_is_under_rated() -> None:
    """[if] ready is True while a candidate has fewer than MIN_RATINGS [then broken]"""
    records = FIXTURE_RECORDS[:-1]  # delta drops to 2 ratings
    verdict = approve(FIXTURE_CANDIDATES, records)
    assert verdict.ready is False
    assert "delta" in verdict.reason
    assert verdict.approved == ()


def test_unrated_candidate_is_present_with_zeroes() -> None:
    """[if] a candidate with no records vanishes from the tally [then broken]"""
    cands = FIXTURE_CANDIDATES + [{"slug": "epsilon", "category": "alarm"}]
    by_slug = {t.slug: t for t in tally(cands, FIXTURE_RECORDS)}
    assert by_slug["epsilon"].ratings == 0
    assert by_slug["epsilon"].win_rate == 0.0
    assert by_slug["epsilon"].approved is False


def test_thresholds_are_the_documented_ones() -> None:
    assert (MIN_RATINGS, MIN_SCORE, MIN_WIN_RATE) == (3, 4.0, 0.6)


@pytest.mark.parametrize("bad", [
    _rec("alpha", "nope", "alpha", 4, 4),
    _rec("alpha", "beta", "gamma", 4, 4),
    _rec("alpha", "beta", "alpha", 0, 4),
    _rec("alpha", "beta", "alpha", 6, 4),
    _rec("alpha", "beta", "alpha", 4, 4) | {"score_b": "4"},
])
def test_malformed_records_raise(bad: dict) -> None:
    """A bad ledger line must raise, never be quietly folded in as a zero."""
    with pytest.raises(ValueError):
        tally(FIXTURE_CANDIDATES, [bad])


# ----- server-side validation ------------------------------------------------


def test_server_rejects_self_comparison() -> None:
    with pytest.raises(ValueError, match="itself"):
        serve._validate_rating(
            _rec("alpha", "alpha", "alpha", 4, 4), {"alpha", "beta"})


def test_server_rejects_unknown_slug() -> None:
    with pytest.raises(ValueError, match="not a known candidate slug"):
        serve._validate_rating(_rec("alpha", "ghost", "alpha", 4, 4), {"alpha", "beta"})


def test_server_stamps_utc_and_keeps_the_payload() -> None:
    row = serve._validate_rating(_rec("alpha", "beta", "beta", 5, 1), {"alpha", "beta"})
    assert row["ts"].endswith("+00:00"), row["ts"]
    assert (row["winner_slug"], row["score_a"], row["score_b"]) == ("beta", 5, 1)
