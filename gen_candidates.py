#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""sfx-pack-af: synthesize 24 candidate notification sounds.

Nothing is sampled or downloaded; every waveform is built here with numpy.

Every file lands on the same measured RMS with a hard peak ceiling, so that no
sound wins a comparison just by having more signal level. Where a sound's crest
factor will not fit inside that window, a tanh waveshaper is driven until it
does, by binary search, and the drive is recorded in candidates.json. A sound
that cannot be made to fit raises instead of being written quiet.

Usage:
    uv run gen_candidates.py
"""
from __future__ import annotations

import argparse
import json
import math
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----- CFG ------------------------------------------------------------------


class CFG:
    """Shared tunables."""

    SAMPLE_RATE: int = 44100
    BIT_DEPTH: int = 16
    OUT_DIR: Path = Path(__file__).resolve().parent / "candidates"
    MANIFEST: Path = Path(__file__).resolve().parent / "candidates.json"

    # Loudness window. Peak is a hard ceiling; RMS is the target the waveshaper
    # is driven towards. A shared RMS_TARGET_DB puts a bell and a klaxon at the
    # same signal level for a blind comparison (not the same perceived loudness).
    PEAK_CEILING_DB: float = -1.0
    RMS_TARGET_DB: float = -18.0
    RMS_TOLERANCE_DB: float = 0.5

    # tanh drive search bounds. Below DRIVE_MIN the shaper is a no-op; above
    # DRIVE_MAX the signal is effectively a square and no further RMS is
    # available, so failing to converge inside these bounds is a real failure.
    DRIVE_MIN: float = 1e-3
    DRIVE_MAX: float = 400.0
    DRIVE_STEPS: int = 60

    SEED: int = 1234  # fixed, so the noise-based sounds are reproducible


# ----- synthesis primitives -------------------------------------------------


class SYN:
    """Static synthesis helpers. No state."""

    @staticmethod
    def t(dur: float) -> np.ndarray:
        return np.arange(int(round(dur * CFG.SAMPLE_RATE)), dtype=np.float64) / CFG.SAMPLE_RATE

    @staticmethod
    def silence(dur: float) -> np.ndarray:
        return np.zeros(int(round(dur * CFG.SAMPLE_RATE)), dtype=np.float64)

    @staticmethod
    def expdecay(t: np.ndarray, tau: float) -> np.ndarray:
        return np.exp(-t / tau)

    @staticmethod
    def sine(t: np.ndarray, freq: float | np.ndarray) -> np.ndarray:
        if isinstance(freq, np.ndarray):
            return np.sin(2 * np.pi * np.cumsum(freq) / CFG.SAMPLE_RATE)
        return np.sin(2 * np.pi * freq * t)

    @staticmethod
    def saw(t: np.ndarray, freq: float | np.ndarray) -> np.ndarray:
        if isinstance(freq, np.ndarray):
            ph = np.cumsum(freq) / CFG.SAMPLE_RATE
        else:
            ph = freq * t
        return 2.0 * (ph - np.floor(ph + 0.5))

    @staticmethod
    def square(t: np.ndarray, freq: float | np.ndarray, duty: float = 0.5) -> np.ndarray:
        if isinstance(freq, np.ndarray):
            ph = np.cumsum(freq) / CFG.SAMPLE_RATE
        else:
            ph = freq * t
        return np.where((ph - np.floor(ph)) < duty, 1.0, -1.0)

    @staticmethod
    def tri(t: np.ndarray, freq: float) -> np.ndarray:
        ph = (freq * t) % 1.0
        return 4.0 * np.abs(ph - 0.5) - 1.0

    @staticmethod
    def noise(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(n)

    @staticmethod
    def fm(t: np.ndarray, carrier: float, ratio: float, index: np.ndarray) -> np.ndarray:
        """Phase-modulation voice. `index` is a per-sample modulation depth."""
        mod = np.sin(2 * np.pi * carrier * ratio * t)
        return np.sin(2 * np.pi * carrier * t + index * mod)

    @staticmethod
    def lowpass(x: np.ndarray, cutoff: float | np.ndarray) -> np.ndarray:
        """One-pole lowpass. `cutoff` may be a per-sample array (a sweep)."""
        cut = np.full(x.shape, float(cutoff)) if np.isscalar(cutoff) else np.asarray(cutoff, dtype=np.float64)
        alpha = 1.0 - np.exp(-2.0 * np.pi * np.clip(cut, 10.0, CFG.SAMPLE_RATE * 0.45) / CFG.SAMPLE_RATE)
        out = np.empty_like(x)
        acc = 0.0
        for i in range(x.size):
            acc += alpha[i] * (x[i] - acc)
            out[i] = acc
        return out

    @staticmethod
    def bandpass_sweep(x: np.ndarray, center: np.ndarray, q: float) -> np.ndarray:
        """Chamberlin state-variable filter, bandpass tap, swept center."""
        f = 2.0 * np.sin(np.pi * np.clip(center, 20.0, CFG.SAMPLE_RATE * 0.35) / CFG.SAMPLE_RATE)
        damp = 1.0 / q
        low = band = 0.0
        out = np.empty_like(x)
        for i in range(x.size):
            high = x[i] - low - damp * band
            band += f[i] * high
            low += f[i] * band
            out[i] = band
        return out

    @staticmethod
    def karplus(freq: float, dur: float, rng: np.random.Generator, damp: float = 0.5) -> np.ndarray:
        n = int(round(dur * CFG.SAMPLE_RATE))
        delay = max(2, int(round(CFG.SAMPLE_RATE / freq)))
        buf = rng.uniform(-1.0, 1.0, delay)
        out = np.empty(n, dtype=np.float64)
        idx = 0
        for i in range(n):
            cur = buf[idx]
            nxt = buf[(idx + 1) % delay]
            buf[idx] = damp * (cur + nxt)
            out[i] = cur
            idx = (idx + 1) % delay
        return out

    @staticmethod
    def bitcrush(x: np.ndarray, bits: int, hold: int) -> np.ndarray:
        levels = float(2 ** (bits - 1))
        held = x[:: max(1, hold)]
        held = np.repeat(held, max(1, hold))[: x.size]
        return np.round(held * levels) / levels

    @staticmethod
    def place(canvas: np.ndarray, part: np.ndarray, at: float) -> np.ndarray:
        """Mix `part` into `canvas` starting at `at` seconds, in place."""
        start = int(round(at * CFG.SAMPLE_RATE))
        end = min(canvas.size, start + part.size)
        if end > start:
            canvas[start:end] += part[: end - start]
        return canvas

    @staticmethod
    def edges(x: np.ndarray, attack_ms: float = 2.0, release_ms: float = 6.0) -> np.ndarray:
        """Declick. Every candidate gets this before normalization."""
        a = min(int(CFG.SAMPLE_RATE * attack_ms / 1000.0), x.size // 2)
        r = min(int(CFG.SAMPLE_RATE * release_ms / 1000.0), x.size // 2)
        y = x.copy()
        if a > 0:
            y[:a] *= np.linspace(0.0, 1.0, a)
        if r > 0:
            y[-r:] *= np.linspace(1.0, 0.0, r)
        return y


# ----- loudness -------------------------------------------------------------


def _db(x: float) -> float:
    if x <= 0.0:
        raise ValueError("cannot express zero or negative amplitude in dBFS")
    return 20.0 * math.log10(x)


def _amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def rms_of(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def peak_of(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))


@dataclass(frozen=True)
class Loudness:
    """Result of normalizing one candidate."""

    audio: np.ndarray
    rms_db: float
    peak_db: float
    drive: float  # 0.0 means the waveshaper was not needed


def normalize(x: np.ndarray) -> Loudness:
    """Land on RMS_TARGET_DB without breaching PEAK_CEILING_DB.

    Two branches, stated explicitly so a reader does not have to infer which
    one a given sound took:

    - if the sound's natural crest factor already fits the window, scale to the
      RMS target and let the peak land wherever it lands (below the ceiling);
    - elif it does not fit, binary-search a tanh drive that squashes the crest
      until, peak-normalized to the ceiling, its RMS reaches the target.
    """
    if not np.all(np.isfinite(x)):
        raise ValueError("synthesis produced NaN or inf before normalization")
    peak = peak_of(x)
    if peak <= 0.0:
        raise ValueError("synthesis produced digital silence")

    target_rms = _amp(CFG.RMS_TARGET_DB)
    ceiling = _amp(CFG.PEAK_CEILING_DB)

    scaled = x * (target_rms / rms_of(x))
    if peak_of(scaled) <= ceiling:
        return Loudness(scaled, _db(rms_of(scaled)), _db(peak_of(scaled)), 0.0)

    unit = x / peak

    def shaped(drive: float) -> np.ndarray:
        y = np.tanh(drive * unit) / math.tanh(drive)
        return y * (ceiling / peak_of(y))

    lo, hi = CFG.DRIVE_MIN, CFG.DRIVE_MAX
    if rms_of(shaped(hi)) < target_rms:
        raise ValueError(
            f"cannot reach {CFG.RMS_TARGET_DB} dBFS RMS under a "
            f"{CFG.PEAK_CEILING_DB} dBFS ceiling even at drive {hi}; "
            "the source is too sparse, rewrite the recipe"
        )
    for _ in range(CFG.DRIVE_STEPS):
        mid = math.sqrt(lo * hi)
        if rms_of(shaped(mid)) < target_rms:
            lo = mid
        else:
            hi = mid
    out = shaped(hi)
    return Loudness(out, _db(rms_of(out)), _db(peak_of(out)), hi)


def write_wav(path: Path, audio: np.ndarray) -> None:
    """16-bit mono WAV. Raises rather than letting a sample wrap to full scale."""
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"{path.name}: NaN or inf reached the writer")
    peak = peak_of(audio)
    if peak >= 1.0:
        raise ValueError(f"{path.name}: clipping, peak {peak:.6f} >= 1.0 full scale")
    ints = np.round(audio * 32767.0).astype(np.int32)
    if int(np.max(np.abs(ints))) > 32767:
        raise ValueError(f"{path.name}: quantization overflowed int16")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(CFG.BIT_DEPTH // 8)
        w.setframerate(CFG.SAMPLE_RATE)
        w.writeframes(ints.astype("<i2").tobytes())


# ----- candidate recipes ----------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    slug: str
    category: str  # done | attention | error | alarm
    recipe: str
    render: Callable[[np.random.Generator], np.ndarray]


def _fm_bell_cluster_up(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(1.4)
    for i, carrier in enumerate((659.3, 880.0, 1318.5)):
        t = SYN.t(1.4 - i * 0.11)
        index = 7.0 * SYN.expdecay(t, 0.14)
        voice = SYN.fm(t, carrier, 1.414, index) * SYN.expdecay(t, 0.45)
        SYN.place(out, voice * 0.5, i * 0.11)
    return out


def _marimba_triad_desc(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.95)
    for i, f0 in enumerate((1046.5, 880.0, 698.5)):
        t = SYN.t(0.55)
        bend = f0 * (1.0 + 0.03 * SYN.expdecay(t, 0.008))
        body = SYN.sine(t, bend) * SYN.expdecay(t, 0.10)
        fourth = SYN.sine(t, f0 * 3.99) * SYN.expdecay(t, 0.035) * 0.35
        SYN.place(out, (body + fourth) * 0.8, i * 0.10)
    return out


def _glass_ping_long(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(2.0)
    f0 = 1180.0
    out = np.zeros_like(t)
    for ratio, gain, tau in ((1.0, 1.0, 1.30), (2.756, 0.45, 0.70), (5.404, 0.22, 0.35), (8.933, 0.10, 0.18)):
        out += gain * SYN.sine(t, f0 * ratio) * SYN.expdecay(t, tau)
    strike = SYN.noise(int(0.004 * CFG.SAMPLE_RATE), rng) * 0.5
    SYN.place(out, strike, 0.0)
    return out


def _reverse_cymbal_pluck(rng: np.random.Generator) -> np.ndarray:
    swell_n = int(0.85 * CFG.SAMPLE_RATE)
    center = np.linspace(600.0, 7000.0, swell_n)
    swell = SYN.bandpass_sweep(SYN.noise(swell_n, rng), center, q=1.2)
    swell *= np.linspace(0.0, 1.0, swell_n) ** 2.5
    out = SYN.silence(1.35)
    SYN.place(out, swell * 0.9, 0.0)
    pluck = SYN.karplus(587.3, 0.5, rng, damp=0.497)
    pluck *= SYN.expdecay(SYN.t(0.5), 0.22)
    SYN.place(out, pluck * 1.1, 0.85)
    return out


def _bit8_arp_up(rng: np.random.Generator) -> np.ndarray:
    notes = (523.3, 659.3, 784.0, 987.8, 1174.7, 1568.0)
    step = 0.105
    out = SYN.silence(0.72)
    for i, f in enumerate(notes):
        t = SYN.t(step)
        v = SYN.square(t, f, duty=0.25) * np.minimum(1.0, SYN.expdecay(t, 0.055) * 1.4)
        SYN.place(out, SYN.edges(v, 1.5, 3.0) * 0.55, i * step)
    return out


def _granular_chirp_bloom(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(1.1)
    scale = np.array([523.3, 587.3, 698.5, 784.0, 880.0, 1046.5, 1174.7, 1396.9, 1760.0])
    for i in range(48):
        at = 0.02 + (i / 48.0) ** 0.85 * 0.85
        span = 1 + int((i / 48.0) * (scale.size - 1))
        f = float(rng.choice(scale[:span])) * (2.0 if rng.random() < 0.25 else 1.0)
        gt = SYN.t(0.014)
        grain = SYN.sine(gt, np.full(gt.size, f) * np.linspace(1.0, 1.18, gt.size))
        grain *= np.hanning(gt.size)
        SYN.place(out, grain * 0.6, at)
    return out


def _noise_swoosh_tail(rng: np.random.Generator) -> np.ndarray:
    n = int(0.42 * CFG.SAMPLE_RATE)
    center = np.geomspace(320.0, 6200.0, n)
    swoosh = SYN.bandpass_sweep(SYN.noise(n, rng), center, q=2.0)
    swoosh *= np.hanning(n) ** 0.6
    out = SYN.silence(0.92)
    SYN.place(out, swoosh * 1.2, 0.0)
    tt = SYN.t(0.5)
    tail = (SYN.sine(tt, 880.0) + 0.4 * SYN.sine(tt, 1760.0)) * SYN.expdecay(tt, 0.18)
    SYN.place(out, tail * 0.8, 0.38)
    return out


def _detuned_saw_stab(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(0.48)
    env = np.minimum(1.0, SYN.expdecay(t, 0.13) * 1.6)
    raw = sum(SYN.saw(t, 220.0 * c) for c in (0.9948, 1.0, 1.0052))
    cut = 400.0 + 5200.0 * SYN.expdecay(t, 0.06)
    return SYN.lowpass(raw * env, cut) * 0.6


def _wood_block_triple(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.62)
    for i, (f, at) in enumerate(((1620.0, 0.0), (1620.0, 0.16), (2160.0, 0.30))):
        t = SYN.t(0.14)
        click = SYN.noise(t.size, rng) * SYN.expdecay(t, 0.003) * 0.5
        body = SYN.sine(t, f) * SYN.expdecay(t, 0.030)
        body += 0.3 * SYN.sine(t, f * 2.51) * SYN.expdecay(t, 0.014)
        SYN.place(out, (click + body) * 0.9, at)
    return out


def _pitch_bend_blip(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.46)
    for i, at in enumerate((0.0, 0.19)):
        t = SYN.t(0.17)
        f = 700.0 * (1.0 + 1.1 * (1.0 - SYN.expdecay(t, 0.045))) * (1.0 + 0.25 * i)
        v = SYN.sine(t, f) + 0.25 * SYN.square(t, f * 2.0, duty=0.3)
        SYN.place(out, SYN.edges(v * np.minimum(1.0, SYN.expdecay(t, 0.07) * 1.3), 2.0, 8.0) * 0.7, at)
    return out


def _fm_knock_double(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.52)
    for at in (0.0, 0.17):
        t = SYN.t(0.22)
        index = 14.0 * SYN.expdecay(t, 0.012)
        v = SYN.fm(t, 168.0, 3.17, index) * SYN.expdecay(t, 0.055)
        SYN.place(out, v * 1.0, at)
    return out


def _harmonic_shimmer_tap(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(0.8)
    tap = np.zeros_like(t)
    for h, g, tau in ((1.0, 1.0, 0.16), (3.0, 0.42, 0.10), (5.0, 0.20, 0.06)):
        tap += g * SYN.sine(t, 1480.0 * h) * SYN.expdecay(t, tau)
    shimmer = SYN.sine(t, 2960.0) * SYN.sine(t, 41.0) * SYN.expdecay(t, 0.40) * 0.30
    return (tap + shimmer) * 0.8


def _wrong_buzzer_square(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.82)
    for at in (0.0, 0.30):
        t = SYN.t(0.26)
        v = SYN.square(t, 178.0, 0.5) + SYN.square(t, 186.0, 0.5) + 0.4 * SYN.square(t, 356.0, 0.35)
        SYN.place(out, SYN.edges(v * 0.45, 3.0, 10.0), at)
    return out


def _desc_minor_second(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.75)
    for i, f in enumerate((440.0, 415.3)):
        t = SYN.t(0.55)
        raw = SYN.saw(t, f) + SYN.saw(t, f * 1.004) + 0.5 * SYN.tri(t, f * 0.5)
        env = np.minimum(1.0, SYN.expdecay(t, 0.22) * 1.3)
        SYN.place(out, SYN.lowpass(raw * env, 1500.0) * 0.5, i * 0.19)
    return out


def _bitcrush_thud(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(0.52)
    f = 210.0 * SYN.expdecay(t, 0.09) + 44.0
    body = SYN.sine(t, f) * SYN.expdecay(t, 0.16)
    return SYN.bitcrush(body, bits=4, hold=9) * 0.9


def _ring_mod_growl(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(0.9)
    carrier = SYN.saw(t, 92.0)
    mod_f = 137.0 + 30.0 * SYN.sine(t, 5.5)
    growl = carrier * SYN.sine(t, mod_f)
    env = np.minimum(1.0, (1.0 - SYN.expdecay(t, 0.01)) * SYN.expdecay(t, 0.34) * 1.5)
    return SYN.lowpass(growl * env, 2400.0) * 1.0


def _broken_glass_cluster(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(0.82)
    ratios = (1.0, 1.37, 2.11, 2.93, 4.17, 5.61, 7.29)
    for i, r in enumerate(ratios):
        t = SYN.t(0.45)
        v = SYN.sine(t, 940.0 * r) * SYN.expdecay(t, 0.055 / (1.0 + 0.35 * i))
        SYN.place(out, v * 0.6, 0.004 * i + 0.02 * (i % 3))
    return out


def _neg_arp_down(rng: np.random.Generator) -> np.ndarray:
    notes = (784.0, 698.5, 622.3, 554.4, 392.0)
    step = 0.115
    out = SYN.silence(0.65)
    for i, f in enumerate(notes):
        t = SYN.t(step * 1.2)
        v = SYN.square(t, f, duty=0.5) + 0.5 * SYN.square(t, f * 1.414, duty=0.5)
        SYN.place(out, SYN.edges(v * 0.4 * np.minimum(1.0, SYN.expdecay(t, 0.07) * 1.5), 1.5, 4.0), i * step)
    return out


def _two_tone_siren(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(1.65)
    seq = (880.0, 659.3, 880.0, 659.3, 880.0, 659.3)
    step = 0.26
    for i, f in enumerate(seq):
        t = SYN.t(step)
        glide = f * (1.0 + 0.04 * SYN.expdecay(t, 0.015))
        v = SYN.square(t, glide, duty=0.45) * 0.35 + SYN.sine(t, glide) * 0.5
        SYN.place(out, SYN.edges(v, 4.0, 12.0), i * step)
    return out


def _klaxon(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(1.5)
    wobble = 318.0 * (1.0 + 0.012 * SYN.sine(t, 6.5))
    tone = SYN.saw(t, wobble) + 0.6 * SYN.saw(t, wobble * 2.0) + 0.3 * SYN.saw(t, wobble * 3.0)
    pulse = 0.55 + 0.45 * np.sign(SYN.sine(t, 3.2))
    body = SYN.lowpass(tone * pulse, 3200.0)
    return body * np.minimum(1.0, (1.0 - SYN.expdecay(t, 0.02))) * 0.4


def _warble_siren_fast(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(1.4)
    f = 1240.0 + 360.0 * SYN.sine(t, 8.5)
    v = SYN.sine(t, f) + 0.35 * SYN.square(t, f * 0.5, duty=0.4)
    return v * np.minimum(1.0, (1.0 - SYN.expdecay(t, 0.015))) * 0.7


def _air_horn_stab(rng: np.random.Generator) -> np.ndarray:
    t = SYN.t(1.0)
    voices = sum(SYN.saw(t, f) for f in (233.1, 277.2, 311.1))
    env = np.minimum(1.0, t / 0.045) * np.minimum(1.0, SYN.expdecay(t, 1.1))
    cut = 900.0 + 3400.0 * np.minimum(1.0, t / 0.12)
    return SYN.lowpass(voices * env, cut) * 0.45


def _pulse_alarm_triplet(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(1.2)
    at = 0.0
    for burst in range(2):
        for _ in range(3):
            t = SYN.t(0.10)
            v = SYN.square(t, 1046.5, duty=0.35) * 0.45 + SYN.sine(t, 2093.0) * 0.25
            SYN.place(out, SYN.edges(v, 2.0, 6.0), at)
            at += 0.16
        at += 0.14
    return out


def _rising_alert_sweep(rng: np.random.Generator) -> np.ndarray:
    out = SYN.silence(1.8)
    for i in range(3):
        n = int(0.55 * CFG.SAMPLE_RATE)
        t = np.arange(n) / CFG.SAMPLE_RATE
        f = np.geomspace(520.0, 2600.0, n)
        v = SYN.saw(t, f) * 0.4 + SYN.sine(t, f) * 0.5
        v *= np.minimum(1.0, t / 0.02) * np.minimum(1.0, (0.55 - t) / 0.05)
        SYN.place(out, v, i * 0.58)
    return out


CANDIDATES: tuple[Candidate, ...] = (
    # ----- done ------------------------------------------------------------
    Candidate("fm-bell-cluster-up", "done",
              "three inharmonic FM bell voices (ratio 1.414) staggered upward, 110 ms apart",
              _fm_bell_cluster_up),
    Candidate("marimba-triad-desc", "done",
              "descending marimba triad C6-A5-F5, sine body plus 4th partial, pitch-drop attack",
              _marimba_triad_desc),
    Candidate("glass-ping-long", "done",
              "free-bar mode ratios 1 / 2.76 / 5.40 / 8.93 on 1180 Hz with a 1.3 s decay",
              _glass_ping_long),
    Candidate("reverse-cymbal-pluck", "done",
              "rising bandpass-swept noise swell 600-7000 Hz landing on a Karplus-Strong D5 pluck",
              _reverse_cymbal_pluck),
    Candidate("bit8-arp-up", "done",
              "25 percent duty square arpeggio, six steps of a C major ninth at 105 ms",
              _bit8_arp_up),
    Candidate("granular-chirp-bloom", "done",
              "48 hann-windowed 14 ms sine chirps drawn from a widening pentatonic set",
              _granular_chirp_bloom),
    # ----- attention -------------------------------------------------------
    Candidate("noise-swoosh-tail", "attention",
              "bandpass noise swoosh sweeping 320-6200 Hz into a pitched A5 plus octave tail",
              _noise_swoosh_tail),
    Candidate("detuned-saw-stab", "attention",
              "three saws at A3 detuned plus and minus 9 cents through a fast lowpass envelope",
              _detuned_saw_stab),
    Candidate("wood-block-triple", "attention",
              "three noise-transient woodblocks at 1620 / 1620 / 2160 Hz in a clave-like gap",
              _wood_block_triple),
    Candidate("pitch-bend-blip", "attention",
              "two blips whose pitch bends 700 Hz upward by 110 percent, second 25 percent higher",
              _pitch_bend_blip),
    Candidate("fm-knock-double", "attention",
              "FM knock, carrier 168 Hz ratio 3.17, index decaying in 12 ms, struck twice",
              _fm_knock_double),
    Candidate("harmonic-shimmer-tap", "attention",
              "odd-harmonic tap on 1480 Hz with a 41 Hz amplitude shimmer on the octave",
              _harmonic_shimmer_tap),
    # ----- error -----------------------------------------------------------
    Candidate("wrong-buzzer-square", "error",
              "game-show wrong buzzer, 178 and 186 Hz squares beating, gated twice",
              _wrong_buzzer_square),
    Candidate("desc-minor-second", "error",
              "A4 into G sharp 4, detuned saw pair under a 1500 Hz lowpass, overlapping",
              _desc_minor_second),
    Candidate("bitcrush-thud", "error",
              "254 Hz to 44 Hz pitch drop, 4-bit quantized and sample-held by 9",
              _bitcrush_thud),
    Candidate("ring-mod-growl", "error",
              "92 Hz saw ring-modulated by a 137 Hz carrier wobbling at 5.5 Hz",
              _ring_mod_growl),
    Candidate("broken-glass-cluster", "error",
              "seven inharmonic partials on 940 Hz with staggered micro-onsets and short decays",
              _broken_glass_cluster),
    Candidate("neg-arp-down", "error",
              "descending square arpeggio with a tritone stacked on each step, 115 ms apart",
              _neg_arp_down),
    # ----- alarm -----------------------------------------------------------
    Candidate("two-tone-siren", "alarm",
              "A5 against E5 alternating every 260 ms with a portamento lead-in, six tones",
              _two_tone_siren),
    Candidate("klaxon", "alarm",
              "318 Hz saw stack with a 6.5 Hz pitch wobble, amplitude-chopped at 3.2 Hz",
              _klaxon),
    Candidate("warble-siren-fast", "alarm",
              "1240 Hz sine warbling plus and minus 360 Hz at 8.5 Hz over a sub square",
              _warble_siren_fast),
    Candidate("air-horn-stab", "alarm",
              "dissonant saw stack B flat 3 / C sharp 4 / E flat 4, 45 ms attack, filter opening",
              _air_horn_stab),
    Candidate("pulse-alarm-triplet", "alarm",
              "two triplets of 100 ms C6 square bursts with the octave stacked on top",
              _pulse_alarm_triplet),
    Candidate("rising-alert-sweep", "alarm",
              "three exponential 520-2600 Hz saw-plus-sine sweeps, 580 ms apart",
              _rising_alert_sweep),
)


# ----- driver ---------------------------------------------------------------


def build() -> list[dict]:
    rng = np.random.default_rng(CFG.SEED)
    rows: list[dict] = []
    print(f"sfx-pack-af: {len(CANDIDATES)} candidates -> {CFG.OUT_DIR}")
    print(f"  target RMS {CFG.RMS_TARGET_DB} dBFS (+/- {CFG.RMS_TOLERANCE_DB}), "
          f"peak ceiling {CFG.PEAK_CEILING_DB} dBFS\n")
    print(f"  {'slug':<24} {'category':<10} {'dur':>6} {'rms':>9} {'peak':>9} {'drive':>8}")
    for cand in CANDIDATES:
        path = CFG.OUT_DIR / f"{cand.slug}.wav"
        raw = SYN.edges(cand.render(rng))
        dur = raw.size / CFG.SAMPLE_RATE
        if not 0.3 <= dur <= 2.0:
            raise ValueError(f"{cand.slug}: duration {dur:.3f}s outside the 0.3 to 2.0 s window")
        loud = normalize(raw)
        if abs(loud.rms_db - CFG.RMS_TARGET_DB) > CFG.RMS_TOLERANCE_DB:
            raise ValueError(
                f"{cand.slug}: RMS {loud.rms_db:.2f} dBFS missed the "
                f"{CFG.RMS_TARGET_DB} +/- {CFG.RMS_TOLERANCE_DB} dBFS window"
            )
        if loud.peak_db > CFG.PEAK_CEILING_DB + 1e-6:
            raise ValueError(f"{cand.slug}: peak {loud.peak_db:.2f} dBFS breached the ceiling")
        write_wav(path, loud.audio)
        drive = f"{loud.drive:.2f}" if loud.drive else "none"
        print(f"  {cand.slug:<24} {cand.category:<10} {dur:>5.2f}s "
              f"{loud.rms_db:>8.2f}d {loud.peak_db:>8.2f}d {drive:>8}")
        rows.append({
            "slug": cand.slug,
            "category": cand.category,
            "duration_s": round(dur, 3),
            "rms_db": round(loud.rms_db, 2),
            "peak_db": round(loud.peak_db, 2),
            "shaper_drive": round(loud.drive, 3),
            "recipe": cand.recipe,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the sfx-pack-af candidate sounds.")
    ap.parse_args()

    rows = build()
    by_cat: dict[str, int] = {}
    for r in rows:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    CFG.MANIFEST.write_text(json.dumps({
        "sample_rate": CFG.SAMPLE_RATE,
        "bit_depth": CFG.BIT_DEPTH,
        "rms_target_db": CFG.RMS_TARGET_DB,
        "peak_ceiling_db": CFG.PEAK_CEILING_DB,
        "candidates": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\n  categories: {by_cat}")
    print(f"  manifest:   {CFG.MANIFEST}")


if __name__ == "__main__":
    main()
