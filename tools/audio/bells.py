"""The bells of Carillon.

A bell is a chord. Below and around the note you name sit five partials a founder tunes by hand:
hum (an octave down), prime, tierce (a minor third), quint and nominal (an octave up). Above them a
rising ladder of rim partials gives the strike its edge and, for the biggest bells, the pitch itself.
No casting is perfectly round, so every partial is really two, a fraction of a hertz apart, and the
bell beats slowly as it rings.

The eight playing bells are an open pentatonic set over an octave and a half. Any order is safe,
which matters when wind and a passing flier decide what gets played.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

import dsp as d

GREAT = 82.41                                              # E2, "Old Merrin"
#        E4      G4      A4      B4      D5      E5      G5      A5
SCALE = (329.63, 392.00, 440.00, 493.88, 587.33, 659.26, 783.99, 880.00)

# name, ratio to the strike note, level, decay relative to the hum
TUNED = (("hum", 0.500, 0.62, 1.00), ("prime", 1.000, 0.72, 0.62), ("tierce", 1.195, 0.92, 0.52),
         ("quint", 1.502, 0.30, 0.30), ("nominal", 2.000, 1.00, 0.36))
RIM = (2.515, 2.662, 3.011, 4.166, 5.433, 6.796, 8.215, 9.68, 11.18, 12.71, 14.26, 15.83,
       17.42, 19.03, 20.66, 22.31, 23.98, 25.67, 27.39, 29.12, 30.88)
RIM_LEVEL = (0.34, 0.26, 0.74, 0.62, 0.50, 0.40, 0.31, 0.24, 0.19, 0.16, 0.135, 0.115,
             0.10, 0.09, 0.08, 0.07, 0.062, 0.055, 0.048, 0.042, 0.036)


@lru_cache(maxsize=64)
def bell(note: float, dur: float, hum_decay: float, soft: float = 0.5, seed: str = "") -> np.ndarray:
    """One stroke. hum_decay is the hum's time constant (s); soft 0..1 dulls the clapper."""
    r = d.rng(f"bell {note:.2f} {seed}")
    n = d.ns(dur)
    t = d.times(n)
    big = np.clip(np.log2(880.0 / note) / 3.4, 0.0, 1.0)     # 0 = small treble bell, 1 = the great bell
    x = np.zeros(n)

    def pair(f, level, tau, split):
        """Two close modes with unequal shares: the beat breathes but never cancels."""
        nonlocal x
        if f > 15000:
            return
        a = r.uniform(0.58, 0.74)
        rise = 1.0 - np.exp(-t / (0.35 / f + 0.0004))
        env = np.exp(-t / tau) * rise * level
        ph = r.uniform(0, 6.28)                            # struck together: every beat begins near its top
        x += env * (a * np.sin(2 * np.pi * (f - split / 2) * t + ph)
                    + (1 - a) * np.sin(2 * np.pi * (f + split / 2) * t + ph + r.uniform(-0.9, 0.9)))

    for name, ratio, level, rel in TUNED:
        f = note * ratio * (1 + 0.0016 * r.standard_normal())
        beat = (0.32 + 0.50 * r.uniform()) * (0.7 + 0.9 * (1 - big)) * (1.0 if name != "hum" else 0.7)
        lv = level
        if name == "tierce":
            lv *= 0.72 + 0.28 * big                        # keep the minor third gentle in the trebles
        if name == "hum":
            lv *= 0.75 + 0.25 * big
        pair(f, lv, hum_decay * rel, beat)
    for k, ratio in enumerate(RIM):
        f = note * ratio * (1 + 0.004 * r.standard_normal())
        bright = d.lp_mag(np.array([f]), 1500 + 5200 * (1 - soft) + 900 * (1 - big), 1)[0]
        level = RIM_LEVEL[k] * bright * (0.7 + (0.75 if k < 5 else 1.7) * big)
        tau = hum_decay * 0.30 * (3.0 / ratio) ** 1.05
        pair(f, level, tau, 0.6 + 0.16 * k + r.uniform(0, 0.8))

    # the clapper: iron on bronze, a dense cluster gone in a tenth of a second
    f = note * 3.0 * (26.0 ** r.uniform(size=26))
    f = f[f < 9000]
    hit = d.modes(0.28, f, 0.034 * (note * 3 / f) ** 0.35 * (0.7 + 1.5 * big), (0.10 + 0.12 * big) * r.uniform(0.3, 1.0, len(f)), r, attack=0.0006)
    d.place(x, d.sos_lp(hit, 6500 - 3600 * soft, 1), 0, 1.0)
    knock = d.burst(0.06, r, max(180, note * 1.5), min(5200, note * 14), 0.0009, 0.008 + 0.010 * big)
    d.place(x, knock, 0, 0.55 + 0.55 * big)
    return x / np.max(np.abs(x))


_belfry = None


def belfry() -> np.ndarray:
    """Open stone chamber high over a city: short scattered returns, soft air after them."""
    global _belfry
    if _belfry is None:
        _belfry = d.space(d.rng("belfry"), 1.7, 1.6, 0.6, predelay=0.014, early=10, early_span=0.075, bright=4200)
    return _belfry


def bell_great() -> np.ndarray:
    """Old Merrin. Fourteen metres of bronze: the note arrives slowly and leaves more slowly still."""
    dur = 11.0
    x = bell(GREAT, dur, 7.5, soft=0.42, seed="great")
    x = d.saturate(x, 1.25)
    room = d.convolve(x, d.space(d.rng("great_space"), 2.4, 2.4, 0.9, predelay=0.02, early=12, early_span=0.09, stereo=False, bright=3000), len(x))
    y = x + 0.30 * room
    t = d.times(len(y))
    return d.edges(y * (1 - d.smoothstep((t - 7.2) / 3.8)), 0.0015, 0.05)


def _bell_small(i: int) -> np.ndarray:
    note = SCALE[i - 1]
    dur = 4.0
    x = bell(note, dur, 2.6 * (440.0 / note) ** 0.55, soft=0.35, seed="carillon")
    ir = d.space(d.rng(f"bellroom{i}"), 1.0, 1.1, 0.5, predelay=0.012, early=8, early_span=0.06, stereo=False, bright=4500)
    y = x + 0.24 * d.convolve(x, ir, len(x))
    t = d.times(len(y))
    return d.edges(y * (1 - d.smoothstep((t - 2.3) / 1.7)), 0.0010, 0.03)


def bell_hum() -> np.ndarray:
    """Forty-seven bells touched by moving air. No strokes, only partials swelling and fading."""
    dur = 8.0
    n, r = d.ns(dur), d.rng("bell_hum")
    x = np.zeros(n)
    t = d.times(n)
    voices = [(GREAT, 0.55), (GREAT * 2, 0.55), (123.47, 0.45), (SCALE[0], 0.62), (SCALE[1], 0.42), (SCALE[3], 0.50), (SCALE[5], 0.36), (SCALE[4], 0.32)]
    gust = np.clip(0.95 + 0.22 * d.drift(n, r, 0.45), 0.55, None)
    for note, g in voices:
        for name, ratio, level, _ in TUNED:
            f = note * ratio
            if f < 60:
                level *= 0.4
            f = np.round(f * dur) / dur
            # a ringing mode fed by turbulence: slowly wandering level and phase around a fixed pitch
            a = d.drift(n, r, 0.42)
            b = d.drift(n, r, 0.42)
            swell = np.clip(0.62 + 0.5 * d.drift(n, r, 0.35), 0.06, None) * gust
            w = 0.55 * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28)) + 0.5 * (a * np.cos(2 * np.pi * f * t) - b * np.sin(2 * np.pi * f * t))
            x += g * level * swell * w * (1.0 if f < 900 else (900 / f) ** 0.8)
    x /= d.rms(x)
    breath = d.ring_noise(n, r, lambda f: d.bp_mag(f, 300, 1700, 1) * d.tilt_mag(f, 600, -4)) * gust
    x = x + 0.13 * breath
    ir = d.space(d.rng("hum_space"), 2.2, 2.2, 1.0, predelay=0.01, stereo=False, bright=3000)
    return 0.8 * x + 0.60 * d.convolve_ring(x, ir)


# "Quarter" : seven notes written for this tower. It climbs in two leans, hangs, and settles.
#            bell  time  weight
QUARTER = ((3, 0.00, 0.80), (5, 0.62, 0.74), (4, 1.24, 0.70), (7, 1.70, 0.86), (6, 2.62, 0.74), (3, 3.24, 0.72), (1, 4.02, 0.92))


def chime_quarter() -> np.ndarray:
    """Mono: it rings from the tower, and the engine places it there."""
    dur = 7.4
    n = d.ns(dur)
    dry = np.zeros(n)
    r = d.rng("chime_quarter")
    for b, at, g in QUARTER:
        note = SCALE[b - 1]
        x = bell(note, 4.6, 2.6 * (440.0 / note) ** 0.55, soft=0.48, seed="carillon")
        d.place(dry, x, d.ns(at + r.uniform(0, 0.012)), g)
    wet = d.convolve(dry, belfry()[:, 0], n)
    y = dry + 0.42 * wet
    t = d.times(n)
    return d.edges(y * (1 - d.smoothstep((t - 5.4) / 2.0)), 0.001, 0.05)


SOUNDS = {
    "bell_great": bell_great,
    **{f"bell_{i}": (lambda i=i: _bell_small(i)) for i in range(1, 9)},
    "bell_hum": bell_hum,
    "chime_quarter": chime_quarter,
}
