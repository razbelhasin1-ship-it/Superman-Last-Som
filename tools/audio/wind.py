"""Air. Five stereo loops the flight mixer crossfades by speed and by how close the walls are.

They are written as one instrument: hover sits in the low mids, low owns everything under 300 Hz,
mid fills the middle, high is only the top. Stacked, they add up to a full rush without masking each
other. Level and brightness follow a gust curve, because real wind gets brighter as it gets faster.
"""

from __future__ import annotations

import numpy as np

import dsp as d


def _wide(lo: float, hi: float, top: float):
    """Stereo width that opens with frequency: lows stay centred, air spreads."""
    def width(f):
        u = np.log2(np.maximum(f, 1.0) / lo) / np.log2(hi / lo)
        return top * d.smoothstep(u)
    return width


def wind_hover() -> np.ndarray:
    """Hanging still at belfry height: a soft breeze that swells, thins out and comes back."""
    n, r = d.ns(14.0), d.rng("wind_hover")
    bank = d.Bank(n, 30, 15000, 3.0)
    g = d.gusts(n, r, 4, rise=(0.9, 1.7), fall=(1.8, 3.4), ctrl=True)
    v = 0.70 + 0.55 * g + 0.05 * d.drift(n, r, 1.4, ctrl=True)

    def level(f):
        body = v ** 1.5 * d.hp_mag(f, 120, 1) / (1.0 + (f / (560.0 * v)) ** 2) ** 0.58
        sheen = 0.030 * v ** 2.6 * d.bp_mag(f, 2600, 9000, 1)
        return body + sheen

    k = len(bank)
    depth = np.interp(np.arange(k), [0, k * 0.5, k - 1], [3.0, 2.6, 3.6])
    rate = np.interp(np.arange(k), [0, k * 0.5, k - 1], [0.8, 1.6, 4.0])
    y = d.air(n, r, bank, level, depth, rate, width=_wide(180, 2500, 0.75), tie=0.65)
    y = y / d.rms(y)

    # the breeze finds an edge of stone now and then and sings very softly
    vf = d.upsample(v, n)
    for base, spread, at, side in ((372.0, 26.0, 0.105, -0.35), (548.0, 34.0, 0.070, 0.45)):
        w = d.whistle(n, r, base * (0.80 + 0.22 * vf) * (1.0 + 0.025 * d.drift(n, r, 0.8)), spread)
        amp = np.clip(d.drift(n, r, 0.35) * 0.6 + 0.4 * (vf - 0.7) / 0.5, 0, 1.6) ** 1.4
        l, rr = d.pan(side)
        y += (w * amp * at)[:, None] * np.array([l, rr])
    return y


def wind_low() -> np.ndarray:
    """The weight under fast flight: pressure rolling over the shoulders."""
    n, r = d.ns(12.0), d.rng("wind_low")
    bank = d.Bank(n, 28, 6000, 3.0)
    g = d.gusts(n, r, 6, rise=(0.3, 0.8), fall=(0.8, 1.8), ctrl=True)
    v = 0.80 + 0.36 * g + 0.05 * d.drift(n, r, 2.0, ctrl=True)

    def level(f):
        deep = v ** 1.3 * d.hp_mag(f, 44, 2) / (1.0 + (f / (105.0 * v)) ** 2) ** 0.95
        chest = 0.20 * v ** 1.8 * d.bump_mag(f, 330.0, 1.05, 12.0) * 0.25 * d.lp_mag(f, 900, 1)
        return deep + chest

    k = len(bank)
    depth = np.interp(np.arange(k), [0, k * 0.4, k - 1], [5.5, 4.2, 3.4])
    rate = np.interp(np.arange(k), [0, k * 0.4, k - 1], [2.2, 4.5, 7.0])
    y = d.air(n, r, bank, level, depth, rate, width=_wide(90, 900, 0.55), tie=0.7)
    y /= d.rms(y)

    # buffets: single soft shoves of pressure, irregular, a few each second
    shove = np.zeros(n)
    for t0 in d.grain_times(r, 12.0, 3.4 * v ** 2):
        f0 = r.uniform(52, 92)
        g0 = d.thump(r.uniform(0.16, 0.34), f0 * 1.5, f0, 0.05, r.uniform(0.05, 0.10), attack=0.030)
        d.place(shove, g0, d.ns(t0), r.uniform(0.25, 1.0) ** 1.6, ring=True)
    y += (0.85 * shove)[:, None]
    # gentle clipping makes overtones, so the rumble still exists on a phone speaker
    return d.saturate(y, 1.7, ring=True)


def wind_mid() -> np.ndarray:
    """Broad rushing air, the main voice of cruising flight."""
    n, r = d.ns(10.0), d.rng("wind_mid")
    bank = d.Bank(n, 60, 16000, 3.5)
    g = d.gusts(n, r, 5, rise=(0.35, 0.8), fall=(0.8, 1.9), ctrl=True)
    v = 0.86 + 0.26 * g + 0.045 * d.drift(n, r, 2.5, ctrl=True)
    # three broad openings that wander, like the roar of a passing valley
    c1 = 520.0 * v * 2.0 ** (0.22 * d.drift(n, r, 0.45, ctrl=True))
    c2 = 1350.0 * v * 2.0 ** (0.24 * d.drift(n, r, 0.6, ctrl=True))
    c3 = 3300.0 * v * 2.0 ** (0.18 * d.drift(n, r, 0.8, ctrl=True))

    def level(f):
        slope = d.hp_mag(f, 230, 1) * (500.0 / max(f, 500.0)) ** 0.62 / (1.0 + (f / (6200.0 * v)) ** 2) ** 0.7
        shape = 0.55
        for c, w, a in ((c1, 0.55, 0.75), (c2, 0.50, 0.85), (c3, 0.45, 0.55)):
            shape = shape + a * np.exp(-0.6931 * (np.log2(f / c) / w) ** 2)
        return v ** 2.2 * slope * shape

    k = len(bank)
    rate = np.interp(np.arange(k), [0, k - 1], [1.6, 7.0])
    y = d.air(n, r, bank, level, 2.6, rate, width=_wide(250, 2500, 0.72), tie=0.55)
    # fine flutter: the whole rush shivers slightly, faster than a gust and slower than a tone
    shiver = d.lin(0.45 * d.drift(n, r, 9.0, floor=3.0))
    return y * shiver[:, None]


def wind_high() -> np.ndarray:
    """Top speed: a thin, fast hiss with the faintest whistle over the ears."""
    n, r = d.ns(8.0), d.rng("wind_high")
    bank = d.Bank(n, 700, 17500, 5.0)
    g = d.gusts(n, r, 5, rise=(0.18, 0.5), fall=(0.5, 1.3), ctrl=True)
    v = 0.90 + 0.20 * g + 0.035 * d.drift(n, r, 3.0, ctrl=True)

    def level(f):
        body = d.hp_mag(f, 2600 * 0.9, 2) / (1.0 + (f / (8200.0 * v)) ** 2) ** 0.75
        return v ** 3.0 * (body + 0.06 * d.bp_mag(f, 900, 2400, 1))

    k = len(bank)
    rate = np.interp(np.arange(k), [0, k - 1], [5.0, 15.0])
    y = d.air(n, r, bank, level, 2.4, rate, width=_wide(1000, 5000, 0.70), tie=0.45)
    y /= d.rms(y)
    vf = d.upsample(v, n)
    for base, spread, at, side in ((2480.0, 38.0, 0.17, -0.25), (3310.0, 55.0, 0.12, 0.3), (5150.0, 90.0, 0.08, 0.0)):
        f = base * (0.72 + 0.28 * vf) * (1.0 + 0.018 * d.drift(n, r, 1.6) + 0.004 * d.drift(n, r, 9.0))
        amp = np.clip(0.55 + 0.6 * d.drift(n, r, 0.8), 0, 1.7) ** 1.5
        l, rr = d.pan(side)
        y += (d.whistle(n, r, f, spread) * amp * at)[:, None] * np.array([l, rr])
    return d.ring_filter(y, lambda f: d.lp_mag(f, 15500, 4))


def canyon_rush() -> np.ndarray:
    """Air thrown back by walls on both sides: short dense echoes and the beat of passing bays."""
    n, r = d.ns(6.0), d.rng("canyon_rush")
    dur = n / d.SR

    def colour(f):
        return d.bp_mag(f, 210, 5200, 1) * d.tilt_mag(f, 800, -2.2)

    dry = [d.ring_noise(n, r, colour) for _ in range(2)]
    # window bays and gaps go past: soft-edged pulses, near-regular, never quite
    beat = np.zeros(n)
    t0, step = 0.0, dur / 66.0
    for i in range(66):
        at = i * step + r.uniform(-0.18, 0.18) * step
        length = r.uniform(0.045, 0.080)
        m = d.ns(length)
        u = np.arange(m) / m
        bump = np.minimum(u / 0.22, 1.0) * np.exp(-3.2 * np.maximum(u - 0.22, 0.0))
        bump *= d.smoothstep(np.minimum(1.0, (1.0 - u) / 0.15))
        strong = 1.0 if i % 4 == 0 else 0.72
        d.place(beat, bump, d.ns(at), strong * r.uniform(0.6, 1.15), ring=True)
    beat = d.ring_filter(beat, lambda f: d.lp_mag(f, 60, 2))
    beat /= beat.max()

    out = np.zeros((n, 2))
    for ch in range(2):
        x = dry[ch] * 0.72 + dry[1 - ch] * 0.28
        near = 3.1 + 1.25 * d.drift(n, r, 0.55) + 0.25 * d.drift(n, r, 3.0)     # ms to the wall and back
        far = 7.4 + 1.9 * d.drift(n, r, 0.40)
        near, far = np.clip(near, 0.7, 7.0), np.clip(far, 3.2, 13.0)
        y = 0.55 * x
        wall = np.zeros(n)
        for k in range(1, 6):
            wall += (0.74 ** k) * d.tap(x, near * k * 1e-3 * d.SR)
            wall += 0.8 * (0.66 ** k) * d.tap(x, far * k * 1e-3 * d.SR)
        shifted = np.roll(beat, d.ns(0.021) * (1 if ch else -1))
        y = y * (0.72 + 0.28 * shifted) + wall * (0.30 + 0.95 * shifted)
        out[:, ch] = y
    out = d.ring_filter(out, lambda f: d.bp_mag(f, 170, 7800, 2))
    swell = d.lin(1.6 * d.drift(n, r, 0.9))
    return out * swell[:, None]


SOUNDS = {
    "wind_hover": wind_hover,
    "wind_low": wind_low,
    "wind_mid": wind_mid,
    "wind_high": wind_high,
    "canyon_rush": canyon_rush,
}
