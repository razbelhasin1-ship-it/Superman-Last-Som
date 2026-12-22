"""Water, birds, insects and leaves: small generators shared by the city sources and the beds.

Water is mostly air. Every plink and gurgle is a bubble closing: a sine that decays at a rate set by
its size and rises a little as it nears the surface. Bird phrases are made up from note shapes, no
recording or transcription of a real song is involved.
"""

from __future__ import annotations

import numpy as np

import dsp as d


# ---------------------------------------------------------------------------------------------
# water
# ---------------------------------------------------------------------------------------------

def bubble(r: np.random.Generator, f: float, rise: float = 0.1) -> np.ndarray:
    """One bubble. f is its first pitch (Hz), about 3 / radius in metres; rise bends it upward."""
    damp = 0.043 * f + 0.0014 * f ** 1.5
    dur = min(0.30, 6.5 / damp)
    n = max(32, d.ns(dur))
    t = d.times(n)
    ph = 2 * np.pi * np.cumsum(f * (1 + rise * damp * t)) / d.SR
    x = np.sin(ph) * np.exp(-damp * t)
    m = max(3, d.ns(0.0006))
    x[:m] *= np.linspace(0, 1, m)
    return d.let_go(x)


def bubble_pool(r: np.random.Generator, count: int, lo: float, hi: float) -> list[tuple[np.ndarray, float]]:
    """Bubbles spread over lo..hi Hz with a loudness that favours the big ones."""
    out = []
    for i in range(count):
        f = lo * (hi / lo) ** ((i + r.uniform()) / count)
        out.append((bubble(r, f, r.uniform(0.02, 0.22)), (lo / f) ** 0.55))
    return out


def pour(x: np.ndarray, r: np.random.Generator, pool, times, gain, ring: bool = True, spread: float = 0.0) -> None:
    """Scatter bubbles from a pool at the given times. gain is a number or one value per time."""
    g = np.broadcast_to(np.asarray(gain, float), (len(times),))
    pick = r.integers(0, len(pool), len(times))
    size = r.uniform(0.15, 1.0, len(times)) ** 1.6
    for t, k, a, s in zip(times, pick, g, size):
        b, w = pool[k]
        lv = a * w * s
        if x.ndim == 2:
            l, rr = d.pan(r.uniform(-spread, spread))
            d.place(x, b, d.ns(t), (lv * l, lv * rr), ring=ring)
        else:
            d.place(x, b, d.ns(t), lv, ring=ring)


def slap(r: np.random.Generator, size: float) -> np.ndarray:
    """A small wave meeting stone: hollow knock, wash up the wall, drips."""
    dur = 1.25
    x = np.zeros(d.ns(dur))
    d.place(x, d.thump(0.20, 210 - 60 * size, 105 - 30 * size, 0.030, 0.040, attack=0.012), d.ns(0.10), 0.24 * size)
    d.place(x, d.burst(0.26, r, 260, 1700, 0.026, 0.050), d.ns(0.085), 0.55 * size)
    wash = d.swept_air(1.1, r, lambda u: 900 + 1500 * np.sin(np.pi * np.minimum(u * 1.4, 1)) ** 2, 1.25,
                       lambda u: d.smoothstep(u / 0.22) * np.exp(-4.2 * np.maximum(u - 0.20, 0)) * (1 - u), floor=0.03, grit_db=3.2, grit_rate=24)
    d.place(x, wash, d.ns(0.03), 0.55 * size)
    pool = bubble_pool(r, 24, 260, 2600)
    ts = 0.12 + 0.95 * r.uniform(size=int(26 + 40 * size)) ** 1.6
    pour(x, r, pool, ts, 0.30 * size * np.exp(-1.6 * ts), ring=False)
    return d.let_go(x, 0.2)


# ---------------------------------------------------------------------------------------------
# birds
# ---------------------------------------------------------------------------------------------

def note(dur: float, f0: float, f1: float, bend: float = 1.0, bow: float = 0.0, trill: float = 0.0, trill_depth: float = 0.0,
         edge: float = 0.10, rough: float = 0.0) -> np.ndarray:
    """A whistled note from f0 to f1. bow lifts or sags its middle (octaves), rough adds a rattle."""
    n = d.ns(dur)
    u = np.arange(n) / n
    f = f0 * (f1 / f0) ** (u ** bend) * 2.0 ** (bow * np.sin(np.pi * u))
    if trill > 0:
        f = f * (1 + trill_depth * np.sin(2 * np.pi * trill * u * dur))
    ph = 2 * np.pi * np.cumsum(f) / d.SR
    x = np.sin(ph) + edge * np.sin(2 * ph + 0.6) + 0.3 * edge * np.sin(3 * ph)
    if rough > 0:
        x *= 1 - rough * (0.5 + 0.5 * np.sin(2 * np.pi * 92 * u * dur))
    env = np.minimum(u / 0.16, 1) ** 1.2 * np.minimum((1 - u) / 0.34, 1) ** 1.3
    return x * env


def _string(r, parts) -> np.ndarray:
    """Lay notes end to end: [(note, gap after), ...]."""
    total = sum(len(p) / d.SR + g for p, g in parts)
    x = np.zeros(d.ns(total) + 8)
    at = 0.0
    for p, g in parts:
        d.place(x, p, d.ns(at), 1.0)
        at += len(p) / d.SR + g
    return x


def chips(r: np.random.Generator) -> np.ndarray:
    """Hedge talk: a handful of dry chirps."""
    base = r.uniform(3300, 4500)
    parts = []
    for _ in range(int(r.integers(3, 7))):
        f = base * r.uniform(0.9, 1.12)
        parts.append((note(r.uniform(0.035, 0.065), f * 1.22, f * 0.82, 0.7, 0.10, edge=0.22, rough=0.35) * r.uniform(0.6, 1), r.uniform(0.10, 0.30)))
    return _string(r, parts)


def flute(r: np.random.Generator) -> np.ndarray:
    """Slow, low, liquid whistles with a scratchy afterthought."""
    f = r.uniform(1750, 2300)
    parts = []
    for _ in range(int(r.integers(3, 6))):
        a = f * 2 ** (r.integers(-3, 6) / 12 * 1.0 + r.uniform(-0.03, 0.03))
        b = a * 2 ** (r.uniform(-0.22, 0.22))
        parts.append((note(r.uniform(0.11, 0.26), a, b, 1.0, r.uniform(-0.12, 0.12), edge=0.05), r.uniform(0.03, 0.11)))
    for _ in range(int(r.integers(2, 5))):
        g = r.uniform(3800, 6200)
        parts.append((0.35 * note(r.uniform(0.025, 0.05), g, g * r.uniform(0.7, 1.3), rough=0.5), r.uniform(0.01, 0.03)))
    return _string(r, parts)


def ripple(r: np.random.Generator) -> np.ndarray:
    """A thin silver run that tumbles downhill."""
    f = r.uniform(4200, 5600)
    parts = []
    count = int(r.integers(7, 13))
    for i in range(count):
        a = f * 2 ** (-0.75 * i / count) * r.uniform(0.94, 1.06)
        parts.append((note(r.uniform(0.032, 0.060), a * 1.08, a * 0.94, 1.0, 0.05, edge=0.06) * (0.6 + 0.4 * np.sin(np.pi * (i + 1) / (count + 1))),
                      r.uniform(0.012, 0.030)))
    return _string(r, parts)


def seesaw(r: np.random.Generator) -> np.ndarray:
    """Two pitches, back and forth, bright and stubborn."""
    hi, lo = r.uniform(4500, 5200), r.uniform(3300, 3900)
    parts = []
    for _ in range(int(r.integers(3, 6))):
        parts.append((note(0.095, hi, hi * 0.985, edge=0.05), 0.022))
        parts.append((note(0.110, lo * 1.02, lo, edge=0.05), 0.055))
    return _string(r, parts)


def coo(r: np.random.Generator) -> np.ndarray:
    """A pigeon on a warm ledge: throat notes with breath in them."""
    f = r.uniform(395, 455)
    x = []
    for length, mul, g, gap in ((0.20, 0.97, 0.6, 0.06), (0.46, 1.10, 1.0, 0.09), (0.30, 1.00, 0.75, 0.05)):
        p = note(length, f * mul * 0.94, f * mul * 0.98, 1.0, 0.07, trill=19, trill_depth=0.010, edge=0.16)
        b = d.burst(length, r, f * 0.8, f * 3.2, length * 0.3, length * 0.4) * 0.10
        x.append(((p + b[:len(p)] * np.hanning(len(p))) * g, gap))
    return _string(r, x)


def wingbeats(r: np.random.Generator) -> np.ndarray:
    """A bird leaving in a hurry: soft claps that speed up and fade."""
    x = np.zeros(d.ns(1.0))
    t, gap, g = 0.0, 0.105, 1.0
    while t < 0.85:
        d.place(x, d.burst(0.07, r, 380, 3000, 0.004, 0.013), d.ns(t), g)
        t += gap * r.uniform(0.93, 1.07)
        gap *= 0.965
        g *= 0.87
    return x


SONGS = {"chips": chips, "flute": flute, "ripple": ripple, "seesaw": seesaw, "coo": coo}


# ---------------------------------------------------------------------------------------------
# insects and leaves
# ---------------------------------------------------------------------------------------------

def cricket(n: int, r: np.random.Generator, f: float, chirps_per_s: float, pulses: int = 3) -> np.ndarray:
    """A single cricket on the ring: tight clusters of pure pulses."""
    dur = n / d.SR
    count = max(1, int(round(dur * chirps_per_s)))
    x = np.zeros(n)
    for i in range(count):
        at = (i + r.uniform(-0.05, 0.05)) * dur / count
        g = r.uniform(0.75, 1.0)
        for k in range(pulses):
            m = d.ns(0.017)
            u = np.arange(m) / m
            p = np.sin(2 * np.pi * f * (1 - 0.012 * u) * u * 0.017) * np.sin(np.pi * u) ** 1.2
            d.place(x, p, d.ns(at + 0.030 * k), g * (0.6 + 0.2 * k), ring=True)
    return x


def stridulate(n: int, r: np.random.Generator, bursts: int, rate: float = 46.0) -> np.ndarray:
    """Grasshoppers in dry grass: fizzing bursts of high noise."""
    dur = n / d.SR
    hiss = d.ring_noise(n, r, lambda f: d.bp_mag(f, 6200, 11500, 2))
    env = np.zeros(n)
    for i in range(bursts):
        length = r.uniform(0.6, 1.5)
        m = d.ns(length)
        u = np.arange(m) / m
        tick = (0.5 + 0.5 * np.cos(2 * np.pi * rate * r.uniform(0.9, 1.1) * u * length)) ** 3
        d.place(env, tick * np.sin(np.pi * u) ** 0.7, d.ns((i + r.uniform(0.1, 0.6)) * dur / bursts), r.uniform(0.5, 1), ring=True)
    return hiss * env


def leaves(n: int, r: np.random.Generator, breeze: np.ndarray, stereo: bool = True, dry: float = 1.0) -> np.ndarray:
    """A crown of leaves in moving air. breeze is a control curve around 1."""
    bank = d.Bank(n, 500, 15000, 3.0)
    lift = np.clip(breeze, 0.05, None)

    def level(f):
        return lift ** 2.2 * d.bp_mag(f, 1700, 7200 * dry, 1) + 0.12 * lift ** 1.4 * d.bp_mag(f, 500, 1500, 1)

    y = d.air(n, r, bank, level, 3.0, 12.0, stereo=stereo, width=0.75, tie=0.35)
    y /= d.rms(y)
    # single leaves ticking against each other
    pool = [d.burst(0.010, r, f * 0.7, f * 1.4, 0.0006, r.uniform(0.0010, 0.0026)) for f in r.uniform(2300, 8200, 32)]
    ts = d.grain_times(r, n / d.SR, 150 * lift ** 1.8)
    pick = r.integers(0, len(pool), len(ts))
    for t, k in zip(ts, pick):
        g = 1.5 * r.uniform() ** 2.5
        if stereo:
            l, rr = d.pan(r.uniform(-0.9, 0.9))
            d.place(y, pool[k], d.ns(t), (g * l, g * rr), ring=True)
        else:
            d.place(y, pool[k], d.ns(t), g, ring=True)
    return y
