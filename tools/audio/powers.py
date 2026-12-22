"""Powers: heat, gale, frost, lifting and throwing, and the three quiet senses.

Heat is a furnace with a voice, not a laser: a detuned harmonic drone, fire noise that tears once per
cycle of that drone, and slow drift in every partial. Start and end are cut from the loop's own voice
and bent in pitch, so the three join without a change of timbre.

Gale is warm breath and weight. Frost shares the breath but none of the weight: everything sits higher,
narrower and glassier, so the two can never be confused.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

import dsp as d


def _pool(r: np.random.Generator, count: int, make) -> list[np.ndarray]:
    return [make(r) for _ in range(count)]


def _sprinkle(x: np.ndarray, r: np.random.Generator, pool, times, gains, ring=False) -> None:
    pick = r.integers(0, len(pool), len(times))
    for t, g, k in zip(times, gains, pick):
        d.place(x, pool[k], d.ns(t), g, ring=ring)


def _reread(loop: np.ndarray, rate: np.ndarray, start: float = 0.0) -> np.ndarray:
    """Play a ring at a moving speed."""
    pos = start * d.SR + np.cumsum(rate) - rate[0]
    n = len(loop)
    i = np.floor(pos).astype(np.int64)
    fr = pos - i
    a, b, c, e = (loop[(i + k) % n] for k in (-1, 0, 1, 2))
    return b + 0.5 * fr * (c - a + fr * (2 * a - 5 * b + 4 * c - e + fr * (3 * (b - c) + e - a)))


# ---------------------------------------------------------------------------------------------
# heat
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _heat_voice() -> np.ndarray:
    n, r = d.ns(4.0), d.rng("heat_loop")

    def amp(f, h):
        body = h ** -0.50
        return body * (0.55 + 1.0 * np.exp(-0.69 * (np.log2(f / 470.0) / 0.75) ** 2)
                       + 0.75 * np.exp(-0.69 * (np.log2(f / 2700.0) / 0.5) ** 2)) * d.lp_mag(f, 4600, 1)

    drone = (1.00 * d.noisy_harmonics(n, r, 61.75, amp, 7000, 0.30, 0.060, carrier=0.55)
             + 0.85 * d.noisy_harmonics(n, r, 62.25, amp, 7000, 0.30, 0.060, carrier=0.55)
             + 0.50 * d.noisy_harmonics(n, r, 92.75, amp, 6000, 0.40, 0.080, carrier=0.45)
             + 0.34 * d.noisy_harmonics(n, r, 123.75, amp, 6000, 0.50, 0.090, carrier=0.4))
    drone /= d.rms(drone)

    # fire: broadband roar that flickers
    bank = d.Bank(n, 70, 12000, 3.0)
    flicker = d.lin(2.2 * d.drift(n, r, 9.0, floor=2.0, ctrl=True) + 1.6 * d.drift(n, r, 1.2, ctrl=True))

    def level(f):
        return flicker * d.hp_mag(f, 130, 1) * (420.0 / max(f, 420.0)) ** 0.72

    roar = d.air(n, r, bank, level, 3.4, 9.0, stereo=False)
    roar /= d.rms(roar)

    # the tear: upper noise let through in pulses at the drone's own period
    cyc = 0.5 + 0.5 * np.cos(2 * np.pi * 62.0 * d.times(n) + 0.35 * d.drift(n, r, 5.0))
    sear = d.ring_noise(n, r, lambda f: d.bp_mag(f, 1700, 7600, 1) * d.tilt_mag(f, 2500, -2.5))
    glow = d.lin(2.0 * d.drift(n, r, 2.6))
    tear = sear * (0.22 + 1.5 * cyc ** 3) * glow

    x = 0.64 * drone + 0.48 * roar + 0.31 * tear
    x = d.saturate(x, 2.1, ring=True, bias=0.12)

    # two slow openings move through the spectrum so a held beam never sits still
    c1 = 1050.0 * 2.0 ** (0.30 * d.drift(n, r, 0.55, ctrl=True))
    c2 = 2900.0 * 2.0 ** (0.20 * d.drift(n, r, 0.75, ctrl=True))
    b2 = d.Bank(n, 45, 15000, 4.0)
    g = np.stack([0.80 + 0.75 * np.exp(-0.69 * (np.log2(f / c1) / 0.40) ** 2)
                  + 0.60 * np.exp(-0.69 * (np.log2(f / c2) / 0.33) ** 2) for f in b2.fc])
    x = b2.render(np.fft.rfft(x), g)
    # flame level: a slow lean and a quick lick on top of it, applied last so clipping cannot iron it flat
    x *= d.lin(1.1 * d.drift(n, r, 0.8) + 0.8 * d.drift(n, r, 12.0, floor=5.0))
    return d.unit(d.ring_filter(x, lambda f: d.bp_mag(f, 52, 12000, 2) * d.bump_mag(f, 3300, 0.8, -2.0)))


def heat_loop() -> np.ndarray:
    return _heat_voice()


def heat_start() -> np.ndarray:
    """A short indraw, ignition, and the voice sliding up to pitch."""
    r = d.rng("heat_start")
    dur = 0.35
    n = d.ns(dur)
    t = d.times(n)
    x = np.zeros(n)
    draw = d.swept_air(0.085, r, lambda u: 480 * (4200 / 480) ** u, 0.8, lambda u: u ** 1.8 * (1 - d.smoothstep((u - 0.86) / 0.14)))
    d.place(x, draw, 0, 0.42)
    at = 0.070
    hit = np.zeros(n)
    d.place(hit, d.thump(0.22, 215, 82, 0.030, 0.042, attack=0.003), d.ns(at), 0.75)
    d.place(hit, d.burst(0.20, r, 260, 2400, 0.0025, 0.034), d.ns(at), 1.15)
    d.place(hit, d.burst(0.08, r, 2400, 9000, 0.0012, 0.012), d.ns(at), 0.60)
    x += d.saturate(hit, 1.8)
    rate = 0.70 + 0.30 * d.smoothstep((t - at) / 0.16)
    env = d.smoothstep((t - at) / 0.10) * (1 - d.smoothstep((t - 0.26) / 0.09))
    x += _reread(_heat_voice(), rate, 1.3) * env * 0.30
    return d.edges(x, 0.002, 0.012)


def heat_end() -> np.ndarray:
    """The voice sags and closes; hot air lets go; a few embers tick."""
    r = d.rng("heat_end")
    dur = 0.50
    n = d.ns(dur)
    t = d.times(n)
    rate = 1.0 - 0.48 * d.smoothstep(t / 0.34)
    v = _reread(_heat_voice(), rate, 0.4)
    dark = d.sos_lp(v, 650, 2)
    k = d.smoothstep(t / 0.16)
    env = np.exp(-t / 0.095) * (1 - d.smoothstep((t - 0.27) / 0.2))
    x = (v * (1 - k) + 1.3 * dark * k) * env * 0.34
    puff = d.swept_air(0.44, r, lambda u: 1700 * (330 / 1700) ** u ** 0.7, 1.2, lambda u: np.minimum(u / 0.05, 1) * np.exp(-4.2 * u) * (1 - u))
    d.place(x, puff, d.ns(0.010), 0.36)
    for _ in range(9):
        f = r.uniform(1900, 5600)
        d.place(x, d.modes(0.022, [f, f * 1.61], [0.0030, 0.0018], [1, 0.5], r), d.ns(0.08 + 0.36 * r.uniform() ** 1.2), 0.12 * r.uniform(0.3, 1))
    return d.edges(x, 0.004, 0.05)


def sizzle() -> np.ndarray:
    """Where the beam lands: stone and iron spitting. Mostly fine crackle, some fat pops, hiss below."""
    dur = 4.0
    n, r = d.ns(dur), d.rng("sizzle")
    x = np.zeros(n)
    heat = np.clip(1.0 + 0.32 * d.drift(n, r, 1.8, ctrl=True), 0.3, None)
    fine = _pool(r, 48, lambda q: d.burst(0.006, q, *(lambda f: (f * 0.7, f * 1.45))(2600 * (9500 / 2600) ** q.uniform()),
                                          0.0002, q.uniform(0.0003, 0.0011)))
    ts = d.grain_times(r, dur, 420 * heat)
    _sprinkle(x, r, fine, ts, 0.10 + 0.50 * r.pareto(2.6, len(ts)).clip(0, 2.2), ring=True)
    mid = _pool(r, 24, lambda q: d.burst(0.014, q, *(lambda f: (f * 0.75, f * 1.35))(900 * (3200 / 900) ** q.uniform()),
                                         0.0004, q.uniform(0.0012, 0.0032)))
    ts = d.grain_times(r, dur, 58 * heat)
    _sprinkle(x, r, mid, ts, r.uniform(0.15, 0.85, len(ts)) ** 1.5, ring=True)
    for t0 in d.grain_times(r, dur, 7.0):                  # blisters bursting: a pitched tick that rises
        f = r.uniform(520, 1300)
        m = d.ns(0.022)
        g = d.modes(0.022, [f, f * 2.3], [0.0046, 0.0022], [1, 0.4], r, glide=1.0 + 0.5 * np.arange(m) / m)
        d.place(x, g, d.ns(t0), r.uniform(0.30, 0.75), ring=True)
    x /= d.rms(x)
    bank = d.Bank(n, 260, 14000, 3.0)
    hv = heat

    def level(f):
        return hv * (d.bp_mag(f, 2400, 9000, 1) + 0.22 * d.bump_mag(f, 640, 0.6, 9.0) * d.lp_mag(f, 1200, 1))

    fry = d.air(n, r, bank, level, 3.6, 16.0, stereo=False, tie=0.3)
    return x + 0.62 * fry / d.rms(fry)


def steam_hiss() -> np.ndarray:
    """Smooth pressurised steam with a soft flutter and the odd wet spit."""
    dur = 4.0
    n, r = d.ns(dur), d.rng("steam_hiss")
    bank = d.Bank(n, 240, 14500, 3.5)
    p = np.clip(1.0 + 0.13 * d.drift(n, r, 1.1, ctrl=True) + 0.05 * d.drift(n, r, 9.0, ctrl=True), 0.4, None)

    def level(f):
        jet = d.hp_mag(f, 2100, 2) * d.lp_mag(f, 9000, 1) * d.tilt_mag(f, 3000, -1.5)
        nozzle = 0.55 * np.exp(-0.69 * (np.log2(f / (3150 * p)) / 0.28) ** 2) + 0.35 * np.exp(-0.69 * (np.log2(f / (5700 * p)) / 0.22) ** 2)
        plume = 0.24 * d.bp_mag(f, 300, 1000, 1)
        return p ** 1.6 * (jet * (0.75 + nozzle) + plume)

    x = d.air(n, r, bank, level, 1.9, 7.0, stereo=False)
    x /= d.rms(x)
    spit = _pool(r, 20, lambda q: d.burst(0.020, q, 1200, 6500, 0.0010, q.uniform(0.0025, 0.006)))
    ts = d.grain_times(r, dur, 5.0)
    _sprinkle(x, r, spit, ts, r.uniform(0.5, 1.6, len(ts)), ring=True)
    return x


def _cool_tick(i: int) -> np.ndarray:
    """Hot metal shrinking: one dry tick, sometimes answered."""
    r = d.rng(f"cool_tick_{i}")
    x = np.zeros(d.ns(0.22))
    base = (2350.0, 3120.0, 1880.0)[i - 1]
    f = base * np.array([1.0, 1.53, 2.17, 2.89, 3.71]) * (1 + 0.015 * r.standard_normal(5))
    tau = np.array([0.026, 0.017, 0.011, 0.007, 0.0045]) * r.uniform(0.8, 1.3)
    d.place(x, d.modes(0.17, f, tau, [1.0, 0.65, 0.5, 0.32, 0.2], r), d.ns(0.002), 0.75)
    d.place(x, d.burst(0.008, r, 1500, 9000, 0.0002, 0.0008), d.ns(0.002), 0.60)
    d.place(x, d.modes(0.03, [base * 0.31], [0.0040], [1.0]), d.ns(0.002), 0.30)
    if i != 2:
        d.place(x, d.modes(0.12, f * 1.02, tau * 0.7, [1.0, 0.65, 0.5, 0.32, 0.2], r), d.ns(0.002 + (0.034 if i == 1 else 0.058)), 0.28)
    return d.edges(x, 0.0008, 0.04)


# ---------------------------------------------------------------------------------------------
# gale and frost
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _gale_voice() -> np.ndarray:
    dur = 5.0
    n, r = d.ns(dur), d.rng("gale")
    bank = d.Bank(n, 45, 13000, 4.0)
    push = np.clip(1.0 + 0.13 * d.drift(n, r, 1.3, ctrl=True) + 0.05 * d.drift(n, r, 6.0, floor=3.0, ctrl=True), 0.5, None)
    # lips and cheeks: three resonances of a rounded mouth, never quite holding still
    f1 = 390.0 * 2.0 ** (0.09 * d.drift(n, r, 1.4, ctrl=True)) * push ** 0.3
    f2 = 880.0 * 2.0 ** (0.13 * d.drift(n, r, 1.1, ctrl=True)) * push ** 0.4
    f3 = 2450.0 * 2.0 ** (0.08 * d.drift(n, r, 1.7, ctrl=True))

    def level(f):
        mouth = (1.05 * np.exp(-0.69 * (np.log2(f / f1) / 0.26) ** 2) + 0.80 * np.exp(-0.69 * (np.log2(f / f2) / 0.25) ** 2)
                 + 0.42 * np.exp(-0.69 * (np.log2(f / f3) / 0.24) ** 2))
        rush = 0.46 * d.hp_mag(f, 110, 1) * (520.0 / max(f, 520.0)) ** 0.62
        lips = 0.12 * d.bp_mag(f, 3200, 7600, 1)
        thrust = 1.15 * d.bump_mag(f, 88, 0.6, 9.0) * d.lp_mag(f, 170, 2) * 0.30
        return (push ** 2.0 * (mouth + rush + lips) + push ** 1.4 * thrust) * d.lp_mag(f, 7800, 2)

    k = len(bank)
    rate = np.interp(np.arange(k), [0, k - 1], [4.0, 11.0])
    x = d.air(n, r, bank, level, 2.6, rate, stereo=False, tie=0.6)
    return d.unit(d.saturate(x, 1.5, ring=True))


def gale() -> np.ndarray:
    return _gale_voice()


def gale_start() -> np.ndarray:
    """Breath drawn in through the teeth, then the first shove of air."""
    r = d.rng("gale_start")
    dur = 0.54
    n = d.ns(dur)
    t = d.times(n)
    x = np.zeros(n)
    inhale = d.swept_air(0.150, r, lambda u: 1250 * (2900 / 1250) ** u, 0.75, lambda u: d.smoothstep(u / 0.5) * (1 - d.smoothstep((u - 0.72) / 0.28)))
    d.place(x, inhale, 0, 0.34)
    at = 0.145
    env = d.smoothstep((t - at) / 0.075) * (1 + 0.55 * np.exp(-np.maximum(t - at - 0.06, 0) / 0.08)) * (1 - d.smoothstep((t - 0.36) / 0.18))
    x += _gale_voice()[:n] * env * 0.26
    d.place(x, d.thump(0.36, 118, 66, 0.05, 0.085, attack=0.030), d.ns(at), 0.42)
    d.place(x, d.burst(0.26, r, 220, 1300, 0.024, 0.060), d.ns(at), 0.60)
    return d.edges(x, 0.004, 0.02)


def gale_end() -> np.ndarray:
    """The breath runs out and the air it moved keeps going for a moment."""
    r = d.rng("gale_end")
    dur = 0.85
    n = d.ns(dur)
    t = d.times(n)
    v = np.roll(_gale_voice(), -d.ns(2.1))[:n]
    soft = d.sos_lp(v, 480, 1)
    k = d.smoothstep(t / 0.30)
    x = (v * (1 - k) + 1.25 * soft * k) * np.exp(-t / 0.17) * 0.32
    away = d.swept_air(dur, r, lambda u: 760 * (250 / 760) ** u, 1.4, lambda u: d.smoothstep(u / 0.16) * (1 - u) ** 2.2)
    x += 0.40 * away
    return d.edges(x, 0.004, 0.08)


def _glints(r: np.random.Generator, count: int, lo=3100.0, hi=10500.0) -> list[np.ndarray]:
    """Tiny crystal notes: a few inharmonic partials, very short."""
    def one(q):
        f = lo * (hi / lo) ** q.uniform()
        tau = q.uniform(0.010, 0.050) * (4000 / f) ** 0.6
        return d.modes(min(0.20, 6 * tau), [f, f * q.uniform(1.31, 1.45), f * q.uniform(1.86, 2.1)], [tau, tau * 0.7, tau * 0.5],
                       [1, 0.5, 0.28], q, attack=0.0004)
    return _pool(r, count, one)


@lru_cache(maxsize=1)
def _frost_voice() -> np.ndarray:
    dur = 5.0
    n, r = d.ns(dur), d.rng("frost")
    bank = d.Bank(n, 420, 16000, 4.0)
    p = np.clip(1.0 + 0.12 * d.drift(n, r, 1.0, ctrl=True), 0.5, None)

    def level(f):
        return p ** 1.6 * (d.hp_mag(f, 3600, 2) * d.lp_mag(f, 11500, 1) + 0.13 * d.bp_mag(f, 600, 1500, 1))

    x = d.air(n, r, bank, level, 2.2, 8.0, stereo=False, tie=0.4)
    x = 0.62 * x / d.rms(x)
    # cold air sings in narrow threads
    pf = d.upsample(p, n)
    for base, spread, g in ((1905.0, 34.0, 0.12), (2870.0, 40.0, 0.17), (4360.0, 52.0, 0.17), (6620.0, 75.0, 0.12)):
        f = base * (0.90 + 0.10 * pf) * (1 + 0.012 * d.drift(n, r, 0.7))
        a = np.clip(0.5 + 0.65 * d.drift(n, r, 1.1), 0, 2.0) ** 1.6
        x += g * a * d.whistle(n, r, f, spread)
    # crystals forming
    glints = _glints(r, 40)
    ts = d.grain_times(r, dur, np.clip(34 * (1 + 0.45 * d.drift(n, r, 0.8, ctrl=True)), 6, None))
    _sprinkle(x, r, glints, ts, 0.10 + 1.25 * r.uniform(size=len(ts)) ** 2.4, ring=True)
    tick = _pool(r, 24, lambda q: d.burst(0.005, q, 4200, 13000, 0.0001, q.uniform(0.0002, 0.0007)))
    ts = d.grain_times(r, dur, 85)
    _sprinkle(x, r, tick, ts, 0.12 + 1.0 * r.uniform(size=len(ts)) ** 3, ring=True)
    return d.unit(x)


def frost() -> np.ndarray:
    return _frost_voice()


def frost_end() -> np.ndarray:
    """Breath stops; the last crystals set, a little lower each time."""
    r = d.rng("frost_end")
    dur = 0.95
    n = d.ns(dur)
    t = d.times(n)
    x = np.roll(_frost_voice(), -d.ns(1.2))[:n] * np.exp(-t / 0.085) * 0.28
    for i in range(13):
        at = 0.03 + 0.66 * (i / 13.0) ** 1.25 + r.uniform(0, 0.02)
        f = 6800 * (3000 / 6800) ** (at / 0.75) * r.uniform(0.85, 1.18)
        tau = r.uniform(0.022, 0.070)
        g = d.modes(min(0.30, dur - at), [f, f * 1.38, f * 1.93], [tau, tau * 0.6, tau * 0.45], [1, 0.45, 0.25], r, attack=0.0005)
        d.place(x, g, d.ns(at), 0.20 * r.uniform(0.35, 1.0) * np.exp(-1.1 * at))
    x += _crackle(r, dur, 26, lambda u: 0.02 + 0.6 * u ** 1.6, 0.16)
    return d.edges(x, 0.004, 0.10)


# ---------------------------------------------------------------------------------------------
# ice
# ---------------------------------------------------------------------------------------------

def _crackle(r: np.random.Generator, dur: float, count: int, when, size: float, lo=2200.0, hi=9800.0) -> np.ndarray:
    x = np.zeros(d.ns(dur))
    for _ in range(count):
        f = lo * (hi / lo) ** r.uniform()
        a = r.uniform() ** 2.4
        d.place(x, d.burst(0.008, r, f * 0.7, f * 1.4, 0.00015, 0.0004 + 0.0012 * a), d.ns(when(r.uniform())), size * (0.12 + 0.88 * a))
    return x


def _fracture(r: np.random.Generator, size: float) -> np.ndarray:
    """One crack. The split itself, the plate ringing, and high tones outrunning low ones through the sheet."""
    x = np.zeros(d.ns(0.30))
    d.place(x, d.burst(0.030, r, 900, 9500, 0.0001, 0.0013 + 0.0022 * size), 0, 0.95)
    f = np.sort(780 * (5200 / 780) ** r.uniform(size=7))
    d.place(x, d.modes(0.14, f, 0.020 * (900 / f) ** 0.6 * (0.6 + 0.8 * size), 0.34 * r.uniform(0.35, 1.0, 7), r), 0, 1.0)
    m = d.ns(0.055)
    u = np.arange(m) / m
    fall = 700 + 5200 * np.exp(-u * 7.0)
    chirp = np.sin(2 * np.pi * np.cumsum(fall) / d.SR) * np.exp(-u * 5.5) * np.minimum(u / 0.02, 1)
    d.place(x, d.let_go(chirp), d.ns(0.0008), 0.30 * size)
    d.place(x, d.thump(0.09, 260, 130, 0.010, 0.014, attack=0.001), 0, 0.50 * size)
    return x


def _ice_crackle(i: int) -> np.ndarray:
    r = d.rng(f"ice_crackle_{i}")
    dur = (0.42, 0.65, 0.85, 0.55)[i - 1]
    main = (1, 2, 3, 2)[i - 1]
    x = np.zeros(d.ns(dur))
    at = 0.004
    for k in range(main):
        size = (1.0 if k == 0 else r.uniform(0.35, 0.75))
        d.place(x, _fracture(r, size), d.ns(at), size)
        a = at
        x += _crackle(r, dur, int(9 + 10 * size), lambda u: min(a + 0.15 * u ** 2.0, dur - 0.02), 0.45 * size)
        at += r.uniform(0.11, 0.24)
    x += _crackle(r, dur, 16, lambda u: 0.02 + (dur - 0.10) * u ** 1.3, 0.16)
    return d.edges(x, 0.0008, 0.05)


def _ice_break(i: int) -> np.ndarray:
    r = d.rng(f"ice_break_{i}")
    dur = (1.15, 1.4)[i - 1]
    x = np.zeros(d.ns(dur))
    d.place(x, d.thump(0.34, 205, 74, 0.030, 0.060, attack=0.0015), d.ns(0.004), 0.60)
    d.place(x, d.burst(0.26, r, 240, 1900, 0.0008, 0.038), d.ns(0.004), 0.90)
    for k in range(4):
        d.place(x, _fracture(r, r.uniform(0.7, 1.0)), d.ns(0.004 + 0.012 * k + r.uniform(0, 0.012)), 0.72 * 0.88 ** k)
    x = d.saturate(x, 1.6)
    # shards: thick ones knock, thin ones ring
    for _ in range(46 if i == 1 else 64):
        at = 0.03 + (dur - 0.35) * r.uniform() ** 1.9
        thin = r.uniform()
        f = 850 * (6800 / 850) ** thin * r.uniform(0.9, 1.1)
        tau = r.uniform(0.007, 0.026) * (0.6 + 1.0 * thin)
        g = d.modes(min(0.18, 7 * tau), [f, f * 1.57, f * 2.31, f * 3.1], [tau, tau * 0.7, tau * 0.5, tau * 0.35], [1, 0.7, 0.45, 0.25], r, attack=0.0003)
        d.place(x, g, d.ns(at), 0.30 * r.uniform(0.2, 1.0) ** 1.4 * np.exp(-1.9 * at))
    x += _crackle(r, dur, 120, lambda u: 0.01 + (dur - 0.20) * u ** 2.1, 0.34)
    slush = d.swept_air(dur - 0.1, r, lambda u: 5200 * (2300 / 5200) ** u, 1.1, lambda u: np.minimum(u / 0.02, 1) * np.exp(-5.0 * u) * (1 - u))
    d.place(x, slush, d.ns(0.01), 0.22)
    return d.edges(x, 0.0008, 0.09)


# ---------------------------------------------------------------------------------------------
# weight in the hands
# ---------------------------------------------------------------------------------------------

def _stick_slip(dur: float, r: np.random.Generator, rate, load, jitter: float, f, tau, amp, edge: float = 0.5) -> np.ndarray:
    """Metal dragging on metal. The surfaces hold, let go, hold again; each release rings the body.

    rate(u): releases per second, load(u): how hard it is pressed, u = 0..1.
    """
    n = d.ns(dur)
    drive = np.zeros(n)
    t = 0.0
    held = 1.0
    while t < dur - 0.002:
        u = t / dur
        p = load(u)
        step = max(1.0 / max(rate(u), 1.0), 0.0015) * float(np.clip(1 + jitter * r.standard_normal(), 0.35, 2.6))
        if p > 0.01:
            m = d.ns(r.uniform(0.0003, 0.0008))
            pulse = np.hanning(m + 2)[1:-1] * (1 + edge * r.standard_normal(m))
            d.place(drive, pulse, int(t * d.SR), p * held)
        held = float(np.clip(step * max(rate(u), 1.0), 0.4, 1.8))
        t += step
    body = d.modes(0.45, f, tau, amp, r)
    x = d.convolve(drive, body, n)
    return d.let_go(x / max(np.max(np.abs(x)), 1e-9), 0.14)


_CHASSIS_F = np.array([168, 246, 331, 472, 655, 910, 1240, 1710, 2380, 3300], float)


def _lift_creak(i: int) -> np.ndarray:
    """A vehicle's weight coming off its springs."""
    r = d.rng(f"lift_creak_{i}")
    dur = (1.15, 1.40, 0.95)[i - 1]
    f = _CHASSIS_F * (1.0, 0.86, 1.16)[i - 1] * (1 + 0.03 * r.standard_normal(10))
    tau = np.array([0.060, 0.055, 0.050, 0.045, 0.036, 0.030, 0.022, 0.016, 0.011, 0.008])
    amp = np.array([0.45, 0.65, 0.90, 0.95, 1.00, 1.00, 0.95, 0.80, 0.60, 0.40])
    x = np.zeros(d.ns(dur))
    if i == 1:                                             # one long groan that climbs, then lets go
        g = _stick_slip(0.86, r, lambda u: 34 + 66 * d.smoothstep(u) + 9 * np.sin(17 * u), lambda u: np.sin(np.pi * min(1, u * 1.08)) ** 0.8, 0.11, f, tau, amp)
        d.place(x, g, d.ns(0.03), 0.95)
        d.place(x, _clunk(r, 0.8), d.ns(0.84), 0.55)
    elif i == 2:                                           # two low groans, the second deeper in the frame
        g = _stick_slip(0.55, r, lambda u: 58 - 22 * u + 6 * np.sin(23 * u), lambda u: np.sin(np.pi * u) ** 0.7, 0.14, f, tau, amp)
        d.place(x, g, d.ns(0.01), 0.85)
        g = _stick_slip(0.66, r, lambda u: 27 + 33 * u ** 1.5, lambda u: np.sin(np.pi * u) ** 0.6, 0.16, f * 0.92, tau * 1.2, amp)
        d.place(x, g, d.ns(0.58), 1.0)
        d.place(x, _clunk(r, 0.6), d.ns(0.53), 0.40)
    else:                                                  # quick strain and a spring that pings straight
        g = _stick_slip(0.50, r, lambda u: 70 + 85 * u, lambda u: d.smoothstep(u / 0.3) * (1 - d.smoothstep((u - 0.7) / 0.3)), 0.12, f, tau, amp)
        d.place(x, g, d.ns(0.01), 0.9)
        ping = d.modes(0.42, np.array([402, 655, 1013, 1530, 2210]), [0.10, 0.085, 0.06, 0.04, 0.025], [1, 0.8, 0.6, 0.4, 0.25], r, attack=0.001)
        d.place(x, ping, d.ns(0.46), 0.34)
        d.place(x, _clunk(r, 0.5), d.ns(0.455), 0.45)
    low = d.thump(0.5, 74, 52, 0.12, 0.12, attack=0.06)
    d.place(x, low, d.ns(0.02), 0.22)
    return d.edges(d.saturate(x, 1.5), 0.004, 0.07)


def _clunk(r: np.random.Generator, size: float) -> np.ndarray:
    """A joint taking up its slack."""
    x = np.zeros(d.ns(0.24))
    d.place(x, d.thump(0.14, 190, 98, 0.012, 0.024, attack=0.0012), 0, 0.75 * size)
    f = np.array([286, 431, 702, 1130, 1760, 2690]) * r.uniform(0.92, 1.08, 6)
    d.place(x, d.modes(0.20, f, [0.034, 0.030, 0.022, 0.015, 0.010, 0.006], [0.8, 0.75, 0.6, 0.45, 0.3, 0.18], r), 0, 0.42 * size)
    d.place(x, d.burst(0.03, r, 700, 4200, 0.0004, 0.004), 0, 0.42 * size)
    return x


def car_settle() -> np.ndarray:
    """Set down with care: tyres take it, springs dip and come back, small things find their places."""
    r = d.rng("car_settle")
    dur = 1.35
    x = np.zeros(d.ns(dur))
    for at, g in ((0.008, 1.0), (0.052, 0.7)):             # front pair, then rear
        d.place(x, d.thump(0.26, 118, 58, 0.024, 0.045, attack=0.004), d.ns(at), 0.62 * g)
        d.place(x, d.burst(0.18, r, 150, 760, 0.004, 0.030), d.ns(at), 0.95 * g)
        d.place(x, d.burst(0.05, r, 900, 3600, 0.002, 0.009), d.ns(at), 0.22 * g)
    d.place(x, _clunk(r, 0.9), d.ns(0.072), 0.55)
    f = _CHASSIS_F * 1.12
    tau = np.array([0.050, 0.048, 0.044, 0.038, 0.030, 0.024, 0.018, 0.013, 0.009, 0.006])
    amp = np.array([0.4, 0.6, 0.9, 1.0, 0.95, 0.8, 0.6, 0.4, 0.22, 0.12])
    dip = _stick_slip(0.30, r, lambda u: 112 - 50 * u, lambda u: np.sin(np.pi * u) ** 0.8, 0.12, f, tau, amp)
    d.place(x, dip, d.ns(0.085), 0.36)
    back = _stick_slip(0.26, r, lambda u: 62 + 62 * u, lambda u: np.sin(np.pi * u), 0.14, f * 1.05, tau, amp)
    d.place(x, back, d.ns(0.43), 0.20)
    d.place(x, d.thump(0.20, 92, 60, 0.03, 0.040, attack=0.010), d.ns(0.40), 0.28)
    for _ in range(9):                                     # trim, chain, a loose plate
        fr = r.uniform(900, 3600)
        d.place(x, d.modes(0.07, [fr, fr * 1.52, fr * 2.2], [0.013, 0.008, 0.005], [1, 0.6, 0.35], r), d.ns(0.06 + 0.55 * r.uniform() ** 1.3), 0.12 * r.uniform(0.3, 1))
    d.place(x, d.burst(0.40, r, 500, 2600, 0.03, 0.10), d.ns(0.50), 0.045)
    return d.edges(d.saturate(x, 1.4), 0.001, 0.12)


def _panel(r: np.random.Generator, count: int, lo: float, hi: float, tmax: float) -> np.ndarray:
    """Impulse response of crumpling sheet metal: many close, quickly damped modes."""
    f = np.sort(lo * (hi / lo) ** r.uniform(size=count))
    tau = tmax * (lo / f) ** 0.42 * r.uniform(0.4, 1.3, count)
    amp = (lo / f) ** 0.04 * r.uniform(0.2, 1.0, count)
    x = d.modes(min(0.9, tmax * 5), f, tau, amp, r)
    return x / np.max(np.abs(x))


def _crash(i: int) -> np.ndarray:
    r = d.rng(f"crash_{i}")
    dur = 1.45
    n = d.ns(dur)
    x = np.zeros(n)
    at = 0.004
    d.place(x, d.thump(0.50, (128, 104, 150)[i - 1], (44, 38, 52)[i - 1], 0.030, 0.085, attack=0.0015), d.ns(at), 0.46)
    d.place(x, d.thump(0.22, 310, 148, 0.018, 0.038, attack=0.001), d.ns(at), 0.50)
    d.place(x, d.burst(0.34, r, 260, 2100, 0.0006, 0.060), d.ns(at), 1.35)
    d.place(x, d.burst(0.16, r, 1500, 8500, 0.0003, 0.026), d.ns(at), 1.15)
    # metal: the first blow plus the folds that follow it
    panel = _panel(r, 90, (150, 118, 205)[i - 1], 6200, (0.13, 0.17, 0.10)[i - 1])
    drive = np.zeros(n)
    d.place(drive, _hann(0.0011), d.ns(at), 1.0)
    blows = ((0.075, 0.55), (0.150, 0.40), (0.31, 0.26), (0.52, 0.15)) if i == 1 else \
            ((0.10, 0.62), (0.26, 0.45), (0.47, 0.32), (0.74, 0.17)) if i == 2 else \
            ((0.05, 0.60), (0.115, 0.36), (0.21, 0.24))
    for t0, g in blows:
        t0 += r.uniform(-0.012, 0.012)
        d.place(drive, _hann(r.uniform(0.0009, 0.0018)), d.ns(t0), g)
        d.place(x, d.burst(0.16, r, 300, 3400, 0.0008, 0.026), d.ns(t0), 1.05 * g)
        d.place(x, d.thump(0.16, 170, 88, 0.014, 0.026, attack=0.0012), d.ns(t0), 0.42 * g)
    for _ in range(240):                                   # crumple: hundreds of small buckles
        t0 = at + 0.52 * r.uniform() ** 1.7
        d.place(drive, _hann(r.uniform(0.0003, 0.0008)), d.ns(t0), r.choice([-1, 1]) * 0.62 * r.uniform() ** 1.5 * np.exp(-2.6 * t0))
    metal = d.convolve(drive, panel, n)
    x += 1.45 * metal / np.max(np.abs(metal))
    x = d.saturate(x, 2.2)
    # glass and trim
    shards = _glints(r, 30, 2600, 9500)
    ts = 0.03 + (0.95 if i != 3 else 0.6) * r.uniform(size=(52, 60, 26)[i - 1]) ** 1.8
    _sprinkle(x, r, shards, ts, 0.46 * r.uniform(0.15, 1.0, len(ts)) ** 1.5 * np.exp(-1.6 * ts))
    x += _crackle(r, dur, 130, lambda u: 0.01 + 1.05 * u ** 2.0, 0.50, 1800, 9000)
    ir = d.space(d.rng(f"crash_space_{i}"), 0.45, 0.5, 0.22, predelay=0.012, early=9, early_span=0.07, stereo=False, bright=3000)
    x = x + 0.42 * d.convolve(x, ir, n)
    return d.edges(x, 0.0008, 0.16)


def _hann(width: float) -> np.ndarray:
    m = max(3, d.ns(width))
    return np.hanning(m + 2)[1:-1]


def scrape() -> np.ndarray:
    """Steel dragged over paving: chatter, a rough ringing body, grit underneath."""
    dur = 3.0
    n, r = d.ns(dur), d.rng("scrape")
    drive = np.zeros(n)
    press = np.clip(1 + 0.42 * d.drift(n, r, 2.2, ctrl=True), 0.15, None)
    ts = d.grain_times(r, dur, 95 * press)
    for t0 in ts:
        d.place(drive, _hann(r.uniform(0.0004, 0.0013)), d.ns(t0), r.choice([-1, 1]) * r.uniform(0.2, 1.0) ** 1.5, ring=True)
    rub = d.ring_noise(n, r, lambda f: d.bp_mag(f, 260, 6000, 1) * d.tilt_mag(f, 900, -1.5))
    pf = d.upsample(press, n)
    drive = drive / d.rms(drive) + 0.75 * rub * pf ** 1.3
    f = np.concatenate([_CHASSIS_F * 1.31, [612, 1475, 2040, 2890, 3950, 5150]])
    tau = 0.030 * (300 / f) ** 0.55
    body = d.modes(0.25, f, tau, r.uniform(0.35, 1.0, len(f)), r)
    x = d.convolve_ring(drive, body)
    x /= d.rms(x)
    rumble = d.ring_noise(n, r, lambda f: d.bp_mag(f, 70, 260, 1)) * pf
    grind = d.ring_noise(n, r, lambda f: d.bp_mag(f, 2200, 8000, 1)) * np.clip(1 + 0.6 * d.drift(n, r, 30.0), 0.05, None) * pf
    x = 0.85 * x + 0.40 * rumble + 0.30 * grind
    x = d.ring_filter(x, lambda f: d.lp_mag(f, 5600, 2) * d.bump_mag(f, 2300, 0.8, 5.0))
    return d.saturate(x, 1.7, ring=True)


def throw_whoosh() -> np.ndarray:
    """A heavy thing leaving the hands and turning over as it goes."""
    r = d.rng("throw_whoosh")
    dur = 1.05
    n = d.ns(dur)
    x = d.swept_air(dur, r, lambda u: 380 + 900 * d.pass_curve(u, 0.20, 0.16, 0.34, 1.0), 1.4,
                    lambda u: d.pass_curve(u, 0.20, 0.105, 0.24, 1.2) * (1 - d.smoothstep((u - 0.72) / 0.28)), floor=0.07, grit_db=2.6)
    u = np.arange(n) / n
    spin = 5.2 + 3.4 * u                                   # turns speed up as it tumbles free
    beat = 0.5 + 0.5 * np.cos(2 * np.pi * np.cumsum(spin) / d.SR - 1.3)
    x *= 0.62 + 0.55 * beat ** 1.6 * d.smoothstep((u - 0.12) / 0.2) + 0.38 * (1 - d.smoothstep((u - 0.12) / 0.2))
    x += 0.46 * d.shove(dur, r, 55, 190, 0.20, 0.10, 0.17)
    d.place(x, d.burst(0.10, r, 300, 1500, 0.020, 0.030), d.ns(0.09), 0.25)
    return d.edges(d.saturate(x, 1.5), 0.004, 0.09)


def _ricochet(i: int) -> np.ndarray:
    """Something small gives up against him: a dull tup and a short, muffled ting. No whine."""
    r = d.rng(f"ricochet_{i}")
    x = np.zeros(d.ns(0.26))
    f0 = (1560.0, 1930.0, 1290.0)[i - 1]
    d.place(x, d.thump(0.07, 330, 170, 0.008, 0.012, attack=0.0008), d.ns(0.002), 0.55)
    d.place(x, d.burst(0.05, r, 350, 1700, 0.0007, 0.0075), d.ns(0.002), 0.70)
    ting = d.modes(0.20, f0 * np.array([1.0, 1.42, 2.07, 2.76]), [0.027, 0.020, 0.012, 0.007], [1.0, 0.55, 0.30, 0.14], r, attack=0.0006)
    d.place(x, d.sos_lp(ting, 3200, 1), d.ns(0.002), 0.33)
    if i != 2:                                             # it drops to the ground
        d.place(x, d.modes(0.05, [f0 * 1.9, f0 * 2.7], [0.008, 0.005], [1, 0.5], r, attack=0.0004), d.ns(0.115 if i == 1 else 0.145), 0.085)
    return d.edges(x, 0.0008, 0.05)


# ---------------------------------------------------------------------------------------------
# quiet senses
# ---------------------------------------------------------------------------------------------

_XRAY = (164.81, 246.94, 329.63, 493.88, 587.33, 739.99, 987.77, 1479.98)


def xray_loop() -> np.ndarray:
    """Looking through walls: glass tones breathing in and out of phase over a hush of dust."""
    dur = 4.0
    n, r = d.ns(dur), d.rng("xray_loop")
    out = np.zeros((n, 2))
    for i, f in enumerate(_XRAY):
        g = 1.0 / (1 + 0.20 * i)
        for side in (0, 1):                                # a close pair, one leaning left and one right
            det = (0.25 if (i + side) % 2 else -0.25) * (1 + (i > 3))
            k = np.round((f + det) * dur) / dur
            swell = np.clip(0.62 + 0.42 * d.drift(n, r, 0.6), 0.05, None)
            tone = g * (1.0 if side == 0 else 0.62) * swell * np.sin(2 * np.pi * k * d.times(n) + r.uniform(0, 6.28))
            l, rr = d.pan(-0.38 if (i + side) % 2 else 0.38)
            out += tone[:, None] * np.array([l, rr])
    out /= d.rms(out)
    bank = d.Bank(n, 600, 9000, 3.0)
    hush = d.air(n, r, bank, lambda f: d.bump_mag(f, 1900, 1.0, 14.0) / 5.0, 2.5, 2.5, width=0.7)
    out += 0.34 * hush / d.rms(hush)
    motes = _glints(r, 16, 4200, 9000)
    ts = d.grain_times(r, dur, 7)
    for t0 in ts:
        l, rr = d.pan(r.uniform(-0.8, 0.8))
        g = 0.30 * r.uniform(0.2, 1) ** 1.5
        d.place(out, motes[int(r.integers(16))], d.ns(t0), (g * l, g * rr), ring=True)
    return out


def _xray_edge(opening: bool) -> np.ndarray:
    r = d.rng("xray_on" if opening else "xray_off")
    dur = 0.60 if opening else 0.55
    n = d.ns(dur)
    t = d.times(n)
    x = np.zeros(n)
    for i, f in enumerate(_XRAY):
        lag = 0.022 * i
        if opening:
            env = np.clip((t - lag) / (0.27 - lag * 0.4), 0, 1) ** 2.2 * np.exp(-np.maximum(t - 0.27, 0) / 0.16)
            bend = 1.0 - 0.055 * np.exp(-t / 0.07)
        else:
            env = np.minimum(t / 0.012, 1) * np.exp(-t / (0.20 - 0.017 * i))
            bend = 1.0 - 0.050 * d.smoothstep(t / 0.4)
        x += env * np.sin(2 * np.pi * np.cumsum(f * bend) / d.SR + r.uniform(0, 6.28)) / (1 + 0.20 * i)
    x /= np.max(np.abs(x))
    if opening:
        air = d.swept_air(dur, r, lambda u: 4200 * (700 / 4200) ** d.smoothstep(u / 0.5), 0.8, lambda u: d.smoothstep(u / 0.36) * np.exp(-4.0 * np.maximum(u - 0.40, 0)) * (1 - u))
        d.place(x, _glints(r, 1, 3900, 4100)[0], d.ns(0.272), 0.20)
    else:
        air = d.swept_air(dur, r, lambda u: 700 * (3400 / 700) ** u, 0.9, lambda u: d.smoothstep(u / 0.10) * (1 - u) ** 2)
    return d.edges(x * 0.72 + air * 0.30, 0.004, 0.06)


def _far(opening: bool) -> np.ndarray:
    """Distance folding up (or letting go): two breaths of narrow air glide together, then settle on felt."""
    r = d.rng("far_in" if opening else "far_out")
    dur = 0.50 if opening else 0.45
    n = d.ns(dur)
    u = np.arange(n) / n
    move = d.smoothstep(u / 0.72)
    if not opening:
        move = 1 - move
    x = np.zeros(n)
    for a, b, g in ((430.0, 1290.0, 1.0), (860.0, 1935.0, 0.6), (1720.0, 5160.0, 0.22)):
        f = a * (b / a) ** move
        lo = d.sos_lp(r.standard_normal((n + 4000, 2)), 34, 2)[4000:]
        lo /= np.std(lo)
        ph = 2 * np.pi * np.cumsum(f) / d.SR
        x += g * (lo[:, 0] * np.cos(ph) - lo[:, 1] * np.sin(ph))
    env = d.smoothstep(u / 0.30) * (1 - d.smoothstep((u - 0.58) / 0.36))
    x *= env / np.max(np.abs(x * env))
    air = d.swept_air(dur, r, lambda v: (500 * (3600 / 500) ** d.smoothstep(v / 0.7)) if opening else (3000 * (420 / 3000) ** d.smoothstep(v / 0.7)),
                      0.8, lambda v: d.smoothstep(v / 0.4) * (1 - d.smoothstep((v - 0.55) / 0.45)))
    x = 0.50 * x + 0.42 * air
    at = d.ns(0.355 if opening else 0.31)
    d.place(x, d.thump(0.09, 235, 165, 0.012, 0.020, attack=0.002), at, 0.34)
    d.place(x, d.modes(0.12, [1318.5 if opening else 987.8, 2637], [0.030, 0.014], [1, 0.3], attack=0.001), at, 0.13)
    return d.edges(x, 0.004, 0.04)


def listen_loop() -> np.ndarray:
    """The rest of the world behind a door: a low, close, muffled hush with slow pressure in it."""
    dur = 6.0
    n, r = d.ns(dur), d.rng("listen_loop")
    bank = d.Bank(n, 55, 2600, 4.0)
    c1 = 265.0 * 2.0 ** (0.16 * d.drift(n, r, 0.4, ctrl=True))
    c2 = 610.0 * 2.0 ** (0.14 * d.drift(n, r, 0.5, ctrl=True))

    def level(f):
        shell = 1.0 * np.exp(-0.69 * (np.log2(f / c1) / 0.42) ** 2) + 0.50 * np.exp(-0.69 * (np.log2(f / c2) / 0.32) ** 2)
        return (shell + 0.22 * d.hp_mag(f, 80, 1)) * d.lp_mag(f, 880, 2)

    x = d.air(n, r, bank, level, 2.0, 1.6, width=0.35, tie=0.7)
    x /= d.rms(x)
    t = d.times(n)
    press = 0.10 * np.sin(2 * np.pi * np.round(73.4 * dur) / dur * t) * np.clip(0.6 + 0.5 * d.drift(n, r, 0.5), 0, None)
    return x + press[:, None]


def _listen_edge(opening: bool) -> np.ndarray:
    r = d.rng("listen_on" if opening else "listen_off")
    dur = 0.70 if opening else 0.55
    if opening:                                            # the city is drawn down to a point
        x = d.swept_air(dur, r, lambda u: 3800 * (260 / 3800) ** d.smoothstep(u / 0.62), lambda u: 1.7 - 0.9 * d.smoothstep(u / 0.6),
                        lambda u: d.smoothstep(u / 0.10) * (1 - d.smoothstep((u - 0.48) / 0.52)) , grit_db=1.6, grit_rate=6.0)
        x = 0.62 * x
        d.place(x, d.thump(0.40, 98, 74, 0.08, 0.10, attack=0.05), d.ns(0.26), 0.34)
        d.place(x, d.modes(0.30, [246.9, 370.0], [0.09, 0.06], [1, 0.5], attack=0.03), d.ns(0.28), 0.14)
    else:                                                  # and handed back
        x = d.swept_air(dur, r, lambda u: 300 * (3600 / 300) ** d.smoothstep(u / 0.45), lambda u: 0.8 + 0.9 * d.smoothstep(u / 0.4),
                        lambda u: d.smoothstep(u / 0.28) * (1 - d.smoothstep((u - 0.34) / 0.66)) ** 1.3, grit_db=1.6, grit_rate=6.0)
        x = 0.60 * x
        d.place(x, d.modes(0.26, [370.0, 493.9], [0.07, 0.05], [1, 0.5], attack=0.02), d.ns(0.10), 0.12)
    return d.edges(x, 0.005, 0.07)


SOUNDS = {
    "heat_start": heat_start, "heat_loop": heat_loop, "heat_end": heat_end, "sizzle": sizzle, "steam_hiss": steam_hiss,
    **{f"cool_tick_{i}": (lambda i=i: _cool_tick(i)) for i in range(1, 4)},
    "gale_start": gale_start, "gale": gale, "gale_end": gale_end, "frost": frost, "frost_end": frost_end,
    **{f"ice_crackle_{i}": (lambda i=i: _ice_crackle(i)) for i in range(1, 5)},
    **{f"ice_break_{i}": (lambda i=i: _ice_break(i)) for i in range(1, 3)},
    **{f"lift_creak_{i}": (lambda i=i: _lift_creak(i)) for i in range(1, 4)},
    "car_settle": car_settle,
    **{f"crash_{i}": (lambda i=i: _crash(i)) for i in range(1, 4)},
    "scrape": scrape, "throw_whoosh": throw_whoosh,
    **{f"ricochet_{i}": (lambda i=i: _ricochet(i)) for i in range(1, 4)},
    "xray_on": lambda: _xray_edge(True), "xray_loop": xray_loop, "xray_off": lambda: _xray_edge(False),
    "far_in": lambda: _far(True), "far_out": lambda: _far(False),
    "listen_on": lambda: _listen_edge(True), "listen_loop": listen_loop, "listen_off": lambda: _listen_edge(False),
}
