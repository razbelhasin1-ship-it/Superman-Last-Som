"""Eight districts to stand in, and one quiet bed of music for the menu.

Each bed is a base of moving air plus a scatter of small events at different distances. The events are
kept ordinary and soft on purpose: a loop gives itself away through its loudest detail.
"""

from __future__ import annotations

import numpy as np

import bells
import city
import dsp as d
import flight
import nature
import powers


class Bed:
    """A stereo ring with a dry bus and a distance bus feeding one shared space."""

    def __init__(self, name: str, dur: float):
        self.dur = dur
        self.n = d.ns(dur)
        self.r = d.rng(name)
        self.out = np.zeros((self.n, 2))
        self.send = np.zeros((self.n, 2))

    def put(self, grain: np.ndarray, at: float, gain: float, pan: float = 0.0, far: float = 0.3) -> None:
        """Place a mono grain. far 0 = across the pavement, 1 = streets away (duller, more space, less dry)."""
        cut = 13000.0 * 0.10 ** far
        g = d.sos_lp(np.concatenate([grain, np.zeros(400)]), cut, 1)
        g = g / max(np.max(np.abs(g)), 1e-9)
        l, rr = d.pan(pan * (1 - 0.35 * far))
        dry = gain * (1 - 0.72 * far)
        d.place(self.out, g, d.ns(at), (dry * l, dry * rr), ring=True)
        wet = gain * (0.25 + 0.85 * far)
        d.place(self.send, g, d.ns(at), (wet * l, wet * rr), ring=True)

    def spread(self, count: int, jitter: float = 0.32, start: float = 0.0) -> np.ndarray:
        """Event times spaced round the ring, never bunched and never regular."""
        step = self.dur / count
        return (start + (np.arange(count) + self.r.uniform(-jitter, jitter, count)) * step) % self.dur

    def air(self, level, depth=2.2, rate=1.2, width=0.7, lo=40.0, hi=14000.0, tie=0.6) -> np.ndarray:
        bank = d.Bank(self.n, lo, hi, 3.0)
        y = d.air(self.n, self.r, bank, level, depth, rate, width=width, tie=tie)
        return y / d.rms(y)

    def settle(self, gain: float) -> None:
        """Lower everything laid down so far, so what comes next stands in front of it."""
        self.out *= gain

    def finish(self, rt_low: float, rt_high: float, bright: float, wet: float, early: int = 6, span: float = 0.09) -> np.ndarray:
        ir = d.space(d.rng(f"bedspace {self.dur} {rt_low} {bright}"), min(2.6, rt_low * 1.2), rt_low, rt_high, predelay=0.02,
                     early=early, early_span=span, bright=bright)
        return self.out + wet * d.convolve_ring(self.send, ir)


def _city_hush(top: float, warm: float = 160.0, steep: float = 1.0):
    """The far-off sum of everything on wheels."""
    return lambda f: d.hp_mag(f, 118, 1) * (warm / max(f, warm)) ** steep * d.lp_mag(f, top, 1)


def _pass_by(r: np.random.Generator, dur: float, tau: float, centre: float) -> np.ndarray:
    """One distant vehicle."""
    n = d.ns(dur)
    u = (np.arange(n) / n - 0.5) * dur
    near = 1 / (1 + (u / tau) ** 2)
    x = d.swept_air(dur, r, lambda v: centre * (1.08 - 0.16 * d.smoothstep(v)), 1.3, lambda v: np.ones_like(v), floor=0.05, grit_db=1.8, grit_rate=6)
    return x * near ** 1.2 * np.sin(np.pi * np.arange(n) / n) ** 0.6


def amb_harbor() -> np.ndarray:
    b = Bed("amb_harbor", 22.0)
    r = b.r
    swell = np.clip(1 + 0.24 * d.drift(b.n, r, 0.35, ctrl=True), 0.4, None)
    b.out += 0.024 * b.air(lambda f: swell ** 1.4 * d.bp_mag(f, 260, 3000, 1) * d.tilt_mag(f, 700, -3.0), 2.4, 1.6)
    b.out += 0.012 * b.air(_city_hush(480), 1.8, 0.7, width=0.5)
    b.settle(0.6)
    for i, at in enumerate(b.spread(11)):
        b.put(nature.slap(r, r.uniform(0.45, 1.0)), at, r.uniform(0.15, 0.34), r.uniform(-0.85, 0.85), r.uniform(0.15, 0.55))
    trickle = np.zeros((b.n, 2))
    nature.pour(trickle, r, nature.bubble_pool(r, 40, 340, 3000), d.grain_times(r, b.dur, 16), 0.075, spread=0.9)
    b.out += trickle
    # halyards tapping masts, each boat with its own note
    boats = [(r.uniform(980, 1900), r.uniform(-0.8, 0.8)) for _ in range(4)]
    for at in b.spread(15, 0.45):
        f, p = boats[int(r.integers(4))]
        for k in range(int(r.integers(1, 4))):
            g = d.modes(0.32, [f, f * 1.83, f * 2.74, f * 4.2], [0.070, 0.045, 0.026, 0.014], [1, 0.6, 0.4, 0.2], r, attack=0.0006)
            b.put(g, at + k * r.uniform(0.16, 0.24), 0.040 * r.uniform(0.4, 1.0), p, 0.45)
    for at, i in zip(b.spread(4, 0.4, 2.0), (1, 5, 3, 2)):
        b.put(city.SOUNDS[f"gull_{i}"](), at, 0.075 * r.uniform(0.6, 1), r.uniform(-0.9, 0.9), 0.85)
    for at, g in ((6.1, 1.0), (7.55, 0.6), (17.2, 0.8)):   # a bell buoy leaning on the swell
        b.put(bells.bell(587.33, 3.2, 1.5, soft=0.7, seed="buoy"), at, 0.040 * g, 0.55, 0.9)
    wood = np.array([172, 265, 381, 560, 830, 1210], float)
    for at in (3.4, 13.9):                                 # mooring line taking up
        g = powers._stick_slip(0.8, r, lambda u: 26 + 18 * u, lambda u: np.sin(np.pi * u), 0.2, wood, [0.03, 0.026, 0.02, 0.014, 0.009, 0.006], [0.8, 1, 0.8, 0.6, 0.35, 0.2])
        b.put(g, at, 0.055, -0.5, 0.4)
    return b.finish(1.5, 0.6, 2600, 0.40)


def amb_civic() -> np.ndarray:
    b = Bed("amb_civic", 20.0)
    r = b.r
    b.out += 0.024 * b.air(_city_hush(900, 230, 0.85), 1.9, 0.8)
    b.out += 0.0070 * b.air(lambda f: d.bp_mag(f, 1200, 5200, 1), 1.6, 6.0, width=0.8)          # a fountain across the square
    b.settle(0.42)
    for start, count, p0, p1, tempo, g in ((1.0, 13, -0.8, 0.5, 1.82, 1.0), (8.6, 11, 0.9, -0.1, 2.05, 0.75), (14.4, 9, -0.2, -0.9, 1.68, 0.85)):
        for k in range(count):                             # people crossing the stone
            u = k / (count - 1)
            step = flight.SOUNDS[f"step_stone_{1 + k % 6}"]()
            b.put(step, start + k / tempo + r.uniform(-0.012, 0.012), 0.27 * g * np.sin(np.pi * (0.12 + 0.76 * u)), p0 + (p1 - p0) * u, 0.45)
    for at, p in zip(b.spread(4, 0.35, 1.4), (-0.6, -0.5, 0.7, 0.65)):
        b.put(nature.coo(r), at, 0.040 * r.uniform(0.6, 1), p, 0.45)
    b.put(nature.wingbeats(r), 11.9, 0.13, 0.3, 0.35)
    for at in b.spread(6, 0.4, 0.5):                       # flag lines on the portico
        f = 1160 * r.uniform(0.97, 1.03)
        b.put(d.modes(0.25, [f, f * 1.86, f * 2.7], [0.055, 0.03, 0.018], [1, 0.6, 0.35], r, attack=0.0006), at, 0.045, 0.15, 0.5)
    b.put(_pass_by(r, 5.0, 0.9, 620), 5.2, 0.060, 0.4, 0.8)
    b.put(_pass_by(r, 5.0, 1.1, 540), 15.6, 0.050, -0.5, 0.85)
    return b.finish(2.1, 0.8, 3000, 0.42, early=9, span=0.13)


def amb_park() -> np.ndarray:
    b = Bed("amb_park", 24.0)
    r = b.r
    breeze = np.clip(0.72 + 0.50 * d.gusts(b.n, r, 5, rise=(1.0, 2.0), fall=(1.8, 3.6), ctrl=True), 0.3, None)
    b.out += 0.0165 * nature.leaves(b.n, r, breeze)
    b.out += 0.0070 * nature.leaves(b.n, r, np.roll(breeze, 500), dry=0.7)
    b.out += 0.0100 * b.air(_city_hush(420), 1.6, 0.6, width=0.45)
    b.settle(0.62)
    order = ("flute", "chips", "ripple", "coo", "seesaw", "chips", "flute", "ripple", "chips", "coo", "seesaw", "flute", "ripple", "chips")
    homes = {"flute": -0.55, "chips": 0.35, "ripple": 0.8, "coo": -0.85, "seesaw": 0.1}
    for at, kind in zip(b.spread(len(order), 0.38), order):
        far = r.uniform(0.25, 0.70)
        b.put(nature.SONGS[kind](r), at, r.uniform(0.045, 0.085) * (0.85 if kind == "seesaw" else 1.0), np.clip(homes[kind] + r.uniform(-0.15, 0.15), -1, 1), far)
    b.put(nature.wingbeats(r), 9.3, 0.045, -0.3, 0.35)
    return b.finish(1.1, 0.7, 4600, 0.30, early=5, span=0.07)


def amb_residential() -> np.ndarray:
    b = Bed("amb_residential", 22.0)
    r = b.r
    b.out += 0.0140 * b.air(_city_hush(560, 200, 0.95), 1.7, 0.6, width=0.55)
    breeze = np.clip(0.65 + 0.40 * d.gusts(b.n, r, 4, rise=(0.8, 1.6), fall=(1.6, 3.0), ctrl=True), 0.3, None)
    b.out += 0.0085 * nature.leaves(b.n, r, breeze)
    b.settle(0.55)
    for at, kind in zip(b.spread(9, 0.4, 0.6), ("chips", "seesaw", "chips", "flute", "chips", "coo", "seesaw", "chips", "ripple")):
        b.put(nature.SONGS[kind](r), at, r.uniform(0.040, 0.075), r.uniform(-0.8, 0.8), r.uniform(0.3, 0.7))
    for k in range(8):                                     # someone sweeping a step
        s = d.burst(0.42, r, 1300, 6200, 0.13 * r.uniform(0.8, 1.2), 0.085, power=1.4)
        b.put(s, 4.1 + 0.92 * k + r.uniform(-0.05, 0.05), 0.060 * r.uniform(0.7, 1.0), -0.6, 0.3)
    for k in range(2):                                     # bicycle bell, two flicks of the thumb
        for j in range(9):
            f = 2140.0
            b.put(d.modes(0.30, [f, f * 1.503, f * 2.41, f * 3.2], [0.10, 0.07, 0.04, 0.02], [1, 0.7, 0.4, 0.25], r, attack=0.0004),
                  14.2 + 0.34 * k + 0.021 * j, 0.012 * (0.6 + 0.4 * np.sin(np.pi * j / 8)), 0.55, 0.5)
    door = np.zeros(d.ns(0.5))
    d.place(door, d.thump(0.2, 150, 84, 0.02, 0.040, attack=0.002), 0, 0.7)
    d.place(door, d.burst(0.2, r, 180, 1200, 0.001, 0.026), 0, 0.9)
    d.place(door, d.modes(0.1, [1240, 2210, 3300], [0.012, 0.008, 0.005], [1, 0.6, 0.4], r), d.ns(0.055), 0.22)
    b.put(door, 12.3, 0.11, -0.35, 0.55)
    b.put(_pass_by(r, 5.5, 1.0, 600), 17.0, 0.065, 0.3, 0.7)
    for at, i in ((8.0, 6), (8.42, 8), (9.3, 7), (20.4, 8), (20.95, 5)):      # chimes on a back porch
        b.put(bells.bell(bells.SCALE[i - 1] * 2, 1.6, 0.55, soft=0.3, seed="porch"), at, 0.014 * r.uniform(0.6, 1), 0.85, 0.5)
    return b.finish(1.0, 0.5, 3600, 0.32, early=8, span=0.07)


def amb_downtown() -> np.ndarray:
    b = Bed("amb_downtown", 20.0)
    r = b.r
    flow = np.clip(1 + 0.18 * d.drift(b.n, r, 0.4, ctrl=True), 0.5, None)
    hush = _city_hush(1500, 210, 0.78)
    b.out += 0.050 * b.air(lambda f: flow * hush(f), 1.9, 1.1)
    t = d.times(b.n)
    vent = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in ((60, 0.7, 0), (120, 1.0, 1), (180, 0.5, 2), (240, 0.4, 0.5), (360, 0.2, 1.7)))
    b.out += (0.0040 * vent * np.clip(1 + 0.25 * d.drift(b.n, r, 0.5), 0.3, None))[:, None]
    b.settle(0.55)
    for i, at in enumerate(b.spread(9, 0.4)):
        b.put(_pass_by(r, r.uniform(2.8, 5.0), r.uniform(0.45, 0.9), r.uniform(560, 1050)), at, r.uniform(0.09, 0.19), r.uniform(-0.9, 0.9), r.uniform(0.3, 0.75))
    b.put(city.SOUNDS["horn_2"](), 3.7, 0.11, -0.7, 0.92)
    b.put(city.SOUNDS["horn_1"](), 13.3, 0.09, 0.75, 0.95)
    b.put(city.SOUNDS["bus_air"](), 9.1, 0.12, 0.45, 0.55)
    for k in range(7):
        b.put(city.cross_beep(), 15.4 + 0.5 * k, 0.030, -0.4, 0.6)
    steps = [flight.SOUNDS[f"step_stone_{i}"]() for i in range(1, 7)]
    for _ in range(4):                                     # a pavement's worth of walkers, never in step
        tempo, phase, p = r.uniform(1.7, 2.2), r.uniform(0, 1), r.uniform(-0.8, 0.8)
        beats = int(round(b.dur * tempo))
        weight = np.clip(0.55 + 0.6 * d.drift(b.n, r, 0.25, ctrl=True), 0, 1.4)
        for k in range(beats):
            at = (k + phase) * b.dur / beats
            b.put(steps[int(r.integers(6))], at + r.uniform(-0.015, 0.015), 0.10 * weight[int(at / b.dur * len(weight)) % len(weight)], p, 0.5)
    return b.finish(1.9, 0.7, 2600, 0.46, early=10, span=0.12)


def amb_industrial() -> np.ndarray:
    b = Bed("amb_industrial", 20.0)
    r = b.r
    b.out += 0.026 * b.air(_city_hush(1100, 200, 0.85), 2.0, 1.4, width=0.55)
    t = d.times(b.n)
    hum = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in ((50, 0.6, 0), (100, 1.0, 0.4), (150, 0.35, 1), (200, 0.5, 2.1), (300, 0.28, 0.2), (400, 0.16, 1.4)))
    b.out += (0.0042 * hum * np.clip(1 + 0.2 * d.drift(b.n, r, 0.4), 0.4, None))[:, None]
    b.settle(0.42)
    for k in range(32):                                    # a press breathing in the next shed
        at = k * b.dur / 32 + r.uniform(-0.012, 0.012)
        g = np.zeros(d.ns(0.4))
        d.place(g, d.thump(0.22, 96, 58, 0.02, 0.040, attack=0.006), 0, 0.5)
        d.place(g, d.burst(0.20, r, 170, 820, 0.008, 0.032), 0, 0.8)
        d.place(g, d.burst(0.22, r, 1200, 4200, 0.030, 0.045), d.ns(0.10), 0.18)
        b.put(g, at, 0.12 * (1.0 if k % 2 == 0 else 0.7), -0.55, 0.50)
    for at, f0, g in ((2.2, 420, 1.0), (3.35, 426, 0.7), (4.5, 420, 0.9), (11.8, 610, 0.6), (12.35, 604, 0.5), (16.7, 350, 0.9)):
        f = f0 * np.array([1, 1.52, 2.24, 3.02, 4.1, 5.5])
        hit = d.modes(0.9, f, [0.20, 0.17, 0.12, 0.08, 0.05, 0.03], [1, 0.8, 0.65, 0.45, 0.3, 0.18], r)
        d.place(hit, d.burst(0.08, r, 400, 3000, 0.0006, 0.010), 0, 0.7)
        b.put(hit, at + r.uniform(-0.03, 0.03), 0.20 * g, 0.6, 0.80)
    for at, p in ((7.3, 0.2), (18.2, -0.8)):
        u = np.arange(d.ns(1.5)) / d.ns(1.5)
        s = d.sos_bp(r.standard_normal(len(u)), 1500, 6500, 1) * d.smoothstep(u / 0.05) * np.exp(-3.4 * u) * (1 - u)
        b.put(s, at, 0.060, p, 0.45)
    for k in range(6):                                     # a crane reversing, far down the quay
        m = d.ns(0.26)
        u = np.arange(m) / m
        b.put(np.sin(2 * np.pi * 740 * u * 0.26) * np.sin(np.pi * u) ** 0.4, 8.9 + 0.86 * k, 0.018, 0.75, 0.75)
    for at, length in ((5.6, 0.8), (14.1, 1.2)):           # a weld
        m = d.ns(length)
        u = np.arange(m) / m
        z = d.sos_bp(r.standard_normal(m), 1500, 7000, 1) * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * 100 * u * length)) ** 2)
        b.put(z * np.minimum(u / 0.03, 1) * np.minimum((1 - u) / 0.05, 1), at, 0.022, -0.2, 0.6)
    return b.finish(2.2, 0.8, 2400, 0.46, early=9, span=0.12)


def amb_country() -> np.ndarray:
    b = Bed("amb_country", 24.0)
    r = b.r
    breeze = np.clip(0.60 + 0.55 * d.gusts(b.n, r, 5, rise=(1.0, 2.0), fall=(1.8, 3.4), ctrl=True), 0.25, None)

    def grass(f):
        return breeze ** 2.0 * d.bp_mag(f, 900, 6800, 1) * d.tilt_mag(f, 2500, -2.0) + 0.5 * breeze ** 1.3 * d.bump_mag(f, 300, 0.9, 12) * 0.25 * d.lp_mag(f, 900, 1)

    b.out += 0.0185 * b.air(grass, 2.8, 5.0, width=0.75)
    b.settle(0.66)
    for f, rate, p, g in ((4320.0, 1.25, -0.75, 0.0105), (4710.0, 0.92, 0.65, 0.0080), (4040.0, 1.54, 0.15, 0.0050)):
        c = nature.cricket(b.n, r, f, rate, 3 if p < 0.5 else 4)
        l, rr = d.pan(p)
        b.out += (g * c)[:, None] * np.array([l, rr])
    s = nature.stridulate(b.n, r, 6)
    l, rr = d.pan(-0.35)
    b.out += (0.012 * s)[:, None] * np.array([l, rr])
    for at in b.spread(5, 0.4, 1.0):                       # a lark somewhere up in the light
        song = np.concatenate([nature.ripple(r) for _ in range(int(r.integers(2, 5)))])
        b.put(song, at, 0.050 * r.uniform(0.6, 1), r.uniform(-0.5, 0.9), r.uniform(0.45, 0.75))
    for at, kind, p in ((3.0, "coo", -0.9), (10.8, "flute", 0.5), (15.9, "coo", -0.9), (20.6, "chips", 0.3)):
        b.put(nature.SONGS[kind](r), at, 0.046, p, 0.65)
    for at, length, p0, p1 in ((6.0, 2.6, -0.7, 0.4), (17.8, 2.1, 0.8, -0.2)):       # a bee going about its day
        m = d.ns(length)
        u = np.arange(m) / m
        f = 212 * (1 + 0.05 * np.sin(2 * np.pi * 1.7 * u * length) + 0.03 * np.sin(2 * np.pi * 5.1 * u * length + 1))
        ph = 2 * np.pi * np.cumsum(f) / d.SR
        z = sum(np.sin(h * ph) / h ** 0.7 for h in range(1, 12)) * np.exp(-((u - 0.5) / 0.2) ** 2)
        z = z / np.max(np.abs(z)) * 0.030
        a = (np.clip(p0 + (p1 - p0) * u, -1, 1) + 1) * np.pi / 4
        d.place(b.out, np.stack([z * np.cos(a), z * np.sin(a)], axis=1), d.ns(at), 1.0, ring=True)
    return b.finish(0.8, 0.5, 5000, 0.22, early=3, span=0.10)


def amb_altitude() -> np.ndarray:
    """Above the clouds. Almost nothing: thin air sliding by, and far below a city you can cover with a hand."""
    b = Bed("amb_altitude", 18.0)
    r = b.r
    v = np.clip(0.8 + 0.30 * d.gusts(b.n, r, 3, rise=(1.6, 2.6), fall=(2.4, 4.0), ctrl=True), 0.4, None)

    def thin(f):
        return v ** 1.6 * d.bp_mag(f, 420, 2600, 1) * d.tilt_mag(f, 900, -2.4) + 0.10 * v ** 2.4 * d.bp_mag(f, 3200, 9000, 1)

    b.out += 0.070 * b.air(thin, 1.7, 0.7, width=0.8, tie=0.75)
    b.out += 0.016 * b.air(_city_hush(260, 130, 1.0), 1.3, 0.4, width=0.35)
    for f, spread, g, p in ((702.0, 7.0, 0.0075, -0.4), (1054.0, 9.0, 0.0050, 0.5)):
        a = np.clip(0.4 + 0.6 * d.drift(b.n, r, 0.25), 0, 1.6) ** 1.4
        w = d.whistle(b.n, r, f * (1 + 0.02 * d.drift(b.n, r, 0.3)), spread) * a * g
        l, rr = d.pan(p)
        b.out += w[:, None] * np.array([l, rr])
    return b.out


# ---------------------------------------------------------------------------------------------
# menu
# ---------------------------------------------------------------------------------------------

E2, G2, A2, B2, C3, D3, E3, FS3, G3, A3, B3, D4, E4, FS4, G4, A4, B4 = (
    82.41, 98.00, 110.00, 123.47, 130.81, 146.83, 164.81, 185.00, 196.00, 220.00, 246.94, 293.66, 329.63, 369.99, 392.00, 440.00, 493.88)

# four slow fields of sound, twelve seconds apart, each melting into the next
FIELDS = ((E2, B2, G3, B3, FS4, B4), (C3, G3, B3, D4, E4, G4), (G2, D3, A3, B3, D4, A4), (A2, E3, G3, B3, E4, G4))


def menu_bed() -> np.ndarray:
    """Warm held air for the title screen. No tune: four chords that breathe, a few bells that answer nobody."""
    dur = 48.0
    n, r = d.ns(dur), d.rng("menu_bed")
    t = d.times(n)
    pad = np.zeros((n, 2))
    span = dur / len(FIELDS)
    for c, notes in enumerate(FIELDS):
        centre = (c + 0.5) * span
        s = (t - centre + dur / 2) % dur - dur / 2
        for k, f in enumerate(notes):
            # inner voices move first, the bass last, so changes seep in rather than land
            lag = (1.4, 0.4, -0.6, -1.3, 0.9, -0.2)[k]
            half, soft = span / 2, 3.4
            env = d.smoothstep((s - lag + half + soft / 2) / soft) * (1 - d.smoothstep((s - lag - half + soft / 2) / soft))
            if not env.any():
                continue
            level = (0.62, 0.70, 0.80, 0.80, 0.66, 0.44)[k]

            def amp(fh, h, f0=f):
                return h ** -0.95 * d.lp_mag(fh, 720, 1) * d.lp_mag(fh, 1500, 2) * (1.0 if h % 2 else 0.72)

            for det, p, share in ((-0.0021, -0.55, 0.52), (0.0, 0.0, 1.0), (0.0024, 0.55, 0.52)):
                v = share * d.noisy_harmonics(n, r, f * (1 + det), amp, 4200, 0.06, 0.020, carrier=0.80)
                breathe = np.clip(1 + 0.22 * d.drift(n, r, 0.16), 0.3, None)
                l, rr = d.pan(np.clip(p + 0.12 * (k - 2), -0.8, 0.8))
                pad += (v * env * breathe * level * 0.33)[:, None] * np.array([l, rr])
    pad /= d.rms(pad)

    bank = d.Bank(n, 160, 9000, 2.0)
    v = np.clip(0.7 + 0.5 * d.gusts(n, r, 7, rise=(1.5, 3.0), fall=(2.5, 5.0), ctrl=True), 0.3, None)
    wind = d.air(n, r, bank, lambda f: v ** 1.7 * d.bp_mag(f, 320, 1500, 1) * d.tilt_mag(f, 600, -2.5) + 0.05 * v ** 2.5 * d.bp_mag(f, 2600, 7000, 1), 2.0, 1.0, width=0.8)
    wind /= d.rms(wind)

    strokes = np.zeros((n, 2))
    for at, i, g, p in ((3.1, 4, 0.9, -0.4), (9.4, 6, 0.6, 0.5), (15.8, 2, 0.8, 0.1), (20.9, 7, 0.45, -0.6), (27.3, 5, 0.75, 0.4),
                        (33.0, 3, 0.7, -0.2), (39.9, 8, 0.40, 0.65), (44.2, 4, 0.55, -0.5)):
        x = bells.bell(bells.SCALE[i - 1] * 2.0, 5.0, 2.6, soft=0.80, seed="menu")
        x = d.sos_lp(x, 3000, 1)
        m = d.ns(0.010)
        x[:m] *= np.linspace(0, 1, m) ** 0.7
        l, rr = d.pan(p)
        d.place(strokes, x, d.ns(at), (g * l, g * rr), ring=True)

    hall = d.space(d.rng("menu_hall"), 4.6, 4.4, 1.8, predelay=0.035, early=6, early_span=0.12, bright=2600, density_rise=0.05)
    mix = 0.90 * pad + 0.42 * d.convolve_ring(pad, hall) + 0.15 * wind + 4.6 * strokes + 4.2 * d.convolve_ring(strokes, hall)
    mix = d.ring_filter(mix, lambda f: d.bp_mag(f, 48, 9500, 2))
    side = np.sqrt(np.mean(mix ** 2, axis=0))
    return mix * np.sqrt(side[0] * side[1]) / side         # the bells may sit off centre, the whole may not


SOUNDS = {
    "amb_harbor": amb_harbor, "amb_civic": amb_civic, "amb_park": amb_park, "amb_residential": amb_residential,
    "amb_downtown": amb_downtown, "amb_industrial": amb_industrial, "amb_country": amb_country, "amb_altitude": amb_altitude,
    "menu_bed": menu_bed,
}
