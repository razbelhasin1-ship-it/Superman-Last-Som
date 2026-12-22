"""Sources with a place in the city: traffic, trains, ferries, gulls, works, water, cloth, fans.

All mono, for AudioStreamPlayer3D. Machines are built from what makes them sound: firing cylinders into
an exhaust, wheels over rail joints, blades past a housing, so they keep their character when the game
bends their pitch.
"""

from __future__ import annotations

import numpy as np

import dsp as d
import flight
import nature


def _w(width: float) -> np.ndarray:
    m = max(3, d.ns(width))
    return np.hanning(m + 2)[1:-1]


# ---------------------------------------------------------------------------------------------
# road
# ---------------------------------------------------------------------------------------------

def _engine(n: int, r: np.random.Generator, cycles: int, cylinders: int, pipes, taus, amps, jitter: float, width: float) -> np.ndarray:
    """Four-stroke engine on the ring: every cylinder has its own habit, repeated every cycle."""
    dur = n / d.SR
    habit = 1 + 0.16 * r.standard_normal(cylinders)
    late = 0.018 * r.standard_normal(cylinders)
    drive = np.zeros(n)
    for c in range(cycles):
        for k in range(cylinders):
            at = (c + (k + late[k]) / cylinders) * dur / cycles
            d.place(drive, _w(width * r.uniform(0.9, 1.1)), d.ns(at), habit[k] * (1 + jitter * r.standard_normal()), ring=True)
    body = d.modes(0.25, pipes, taus, amps)
    x = d.convolve_ring(drive, body)
    return d.unit(d.undc(x, ring=True, fc=25))


def engine_car() -> np.ndarray:
    """A small four, idling a touch above lazy. 26 revolutions a second at pitch 1.0."""
    n, r = d.ns(3.0), d.rng("engine_car")
    x = _engine(n, r, 39, 4, [104, 176, 262, 398, 585, 860, 1290, 1900], [0.016, 0.014, 0.011, 0.008, 0.006, 0.0042, 0.003, 0.002],
                [0.34, 0.48, 0.62, 0.72, 0.78, 0.70, 0.52, 0.34], 0.07, 0.0013)
    t = d.times(n)
    tick = np.zeros(n)                                     # valve gear, twice per firing
    pool = [d.burst(0.008, r, 1700, 5200, 0.0003, r.uniform(0.0006, 0.0014)) for _ in range(12)]
    for i in range(39 * 8):
        d.place(tick, pool[i % 8], d.ns(i * 3.0 / 312 + r.uniform(0, 0.0006)), r.uniform(0.5, 1) * (1.0 if i % 2 else 0.6), ring=True)
    breath = d.ring_noise(n, r, lambda f: d.bp_mag(f, 260, 2600, 1) * d.tilt_mag(f, 500, -3))
    suck = 0.6 + 0.4 * np.cos(2 * np.pi * 52 * t + 1.0)
    fan = np.sin(2 * np.pi * 312 * t) * 0.5 + np.sin(2 * np.pi * 416 * t + 1) * 0.3
    x = d.saturate(x, 1.8, ring=True)
    x = d.unit(x) + 0.20 * d.unit(tick) + 0.24 * breath * suck + 0.035 * fan
    return d.ring_filter(x * d.lin(0.5 * d.drift(n, r, 1.5)), lambda f: d.lp_mag(f, 5200, 2))


def engine_bus() -> np.ndarray:
    """Six-cylinder diesel with a rattle in its panels. 16 revolutions a second at pitch 1.0."""
    n, r = d.ns(3.0), d.rng("engine_bus")
    x = _engine(n, r, 24, 6, [58, 96, 152, 231, 345, 520, 790], [0.030, 0.026, 0.020, 0.014, 0.010, 0.007, 0.005],
                [0.40, 0.52, 0.60, 0.70, 0.72, 0.66, 0.52], 0.09, 0.0018)
    x = d.unit(d.saturate(x, 2.1, ring=True))
    knock = np.zeros(n)                                    # diesel clatter: sharp, uneven, once per firing
    for i in range(144):
        f = r.uniform(1150, 1500)
        g = d.modes(0.016, [f, f * 1.72, f * 2.6], [0.0026, 0.0018, 0.0011], [1, 0.7, 0.4], r)
        d.place(knock, g, d.ns(i * 3.0 / 144 + r.uniform(0, 0.0012)), (0.75, 1.0, 0.6, 0.9, 0.7, 1.05)[i % 6] * r.uniform(0.6, 1.1), ring=True)
    t = d.times(n)
    rattle = d.ring_noise(n, r, lambda f: d.bump_mag(f, 640, 0.35, 20) * d.bp_mag(f, 300, 1500, 1)) * (0.5 + 0.5 * np.cos(2 * np.pi * 16 * t)) ** 4
    blow = d.ring_noise(n, r, lambda f: d.bp_mag(f, 180, 1400, 1) * d.tilt_mag(f, 400, -3))
    whine = d.whistle(n, r, 2350 + 12 * d.drift(n, r, 1.0), 9)
    x = x + 0.40 * d.unit(knock) + 0.16 * d.unit(rattle) + 0.22 * blow + 0.022 * whine
    return d.ring_filter(x, lambda f: d.lp_mag(f, 4600, 2))


def bus_air() -> np.ndarray:
    """Brakes let go of their air: a crack, a long breath, a click as the valve seats."""
    r = d.rng("bus_air")
    dur = 1.2
    n = d.ns(dur)
    t = d.times(n)
    jet = d.swept_air(dur, r, lambda u: 4600 * (2300 / 4600) ** (u ** 0.8), 1.0,
                      lambda u: np.minimum(u / 0.008, 1) * (0.55 * np.exp(-u / 0.10) + 0.55 * np.exp(-u / 0.34)) * (1 - d.smoothstep((u - 0.66) / 0.16)),
                      floor=0.10, grit_db=2.2, grit_rate=30)
    x = 0.85 * jet
    d.place(x, d.burst(0.05, r, 420, 2600, 0.0008, 0.010), 0, 0.55)
    low = d.sos_bp(r.standard_normal(n), 140, 620, 1)
    x += 0.10 * low / np.std(low) * np.exp(-t / 0.22)
    d.place(x, d.modes(0.05, [880, 1510, 2620], [0.008, 0.006, 0.004], [1, 0.7, 0.4], r), d.ns(0.955), 0.16)
    d.place(x, d.burst(0.10, r, 1800, 6000, 0.003, 0.020), d.ns(0.965), 0.08)
    return d.edges(x, 0.0008, 0.06)


def traffic_near() -> np.ndarray:
    """A two-way street at an easy pace. Six vehicles pass in eight seconds, no two alike."""
    dur = 8.0
    n, r = d.ns(dur), d.rng("traffic_near")
    nc = d.n_ctrl(n)
    tc = np.arange(nc) * dur / nc
    x = np.zeros(n)
    bank = d.Bank(n, 70, 9000, 3.0)
    cast = ((0.7, 0.62, 1.00, 1.0, 58), (1.95, 0.55, 0.72, 1.15, 71), (3.3, 0.85, 1.05, 0.72, 41),
            (4.35, 0.50, 0.62, 1.2, 77), (5.6, 0.70, 0.90, 0.95, 62), (7.05, 0.60, 0.80, 1.08, 66))
    for at, tau, g, tone, fire in cast:
        s = (tc - at + dur / 2) % dur - dur / 2            # seconds from closest approach, on the ring
        near = 1.0 / (1.0 + (s / tau) ** 2)
        near *= d.smoothstep((dur / 2 - np.abs(s)) / 1.0)
        dop = 1.0 - 0.045 * s / np.sqrt(s ** 2 + tau ** 2)
        c = 880 * tone * dop * (0.75 + 0.25 * near)

        def level(f, c=c, near=near):
            tyre = np.exp(-0.69 * (np.log2(f / c) / 1.05) ** 2) + 0.30 * d.hp_mag(f, 1800, 1) * near * d.lp_mag(f, 6000, 1)
            return near ** 1.15 * tyre + 0.35 * near * d.bump_mag(f, 135, 0.7, 12) * 0.25 * d.lp_mag(f, 300, 1)

        v = d.air(n, r, bank, level, 2.0, 9.0, stereo=False)
        env = np.clip(d.upsample(near, n), 0, None)
        ph = d.ring_phase(n, fire * np.clip(d.upsample(dop, n), 0.9, 1.1))
        hum = sum(np.sin(k * ph + r.uniform(0, 6.28)) * a for k, a in ((1, 0.8), (2, 1.0), (3, 0.6), (4, 0.55), (6, 0.35), (8, 0.22)))
        x += g * (v / np.max(np.abs(v)) * 1.0 + 0.085 * hum * env ** 1.2)
    # the street itself, never silent
    base = d.air(n, r, bank, lambda f: d.hp_mag(f, 110, 1) * (300.0 / max(f, 300.0)) ** 0.9, 2.2, 1.6, stereo=False)
    x += 0.050 * base / d.rms(base)
    for t0 in (2.62, 6.28):                                # a loose cover in the road
        for k, g in ((0.0, 1.0), (0.115, 0.7)):
            d.place(x, d.thump(0.16, 175, 92, 0.012, 0.026, attack=0.002), d.ns(t0 + k), 0.16 * g, ring=True)
            d.place(x, d.modes(0.12, [305, 540, 910, 1480], [0.026, 0.020, 0.013, 0.008], [1, 0.7, 0.5, 0.3], r), d.ns(t0 + k), 0.045 * g, ring=True)
    ir = d.space(d.rng("street_ring"), 0.6, 0.7, 0.3, predelay=0.012, early=6, early_span=0.06, stereo=False, bright=3000)
    return x + 0.22 * d.convolve_ring(x, ir)


def _horn(i: int) -> np.ndarray:
    """Friendly horns: a toot, a two-tone, a lorry, an old rubber bulb."""
    r = d.rng(f"horn_{i}")
    notes, blasts, dur, bright = (
        ((415.3, 523.3), ((0.0, 0.10), (0.17, 0.16)), 0.62, 1.0),
        ((370.0, 466.2), ((0.0, 0.42),), 0.80, 0.9),
        ((196.0, 246.9, 293.7), ((0.0, 0.55),), 1.05, 0.62),
        ((233.1,), ((0.0, 0.15), (0.235, 0.21)), 0.72, 0.5),
    )[i - 1]
    n = d.ns(dur)
    x = np.zeros(n)
    for at, length in blasts:
        m = d.ns(length + 0.05)
        t = d.times(m)
        env = d.smoothstep(t / 0.012) * (1 - d.smoothstep((t - length) / 0.035))
        b = np.zeros(m)
        for j, f0 in enumerate(notes):
            if i == 4:                                     # bulb horn: reed speaks late, sags as the air runs out
                f = f0 * (1 - 0.10 * np.exp(-t / 0.018) - 0.09 * (t / length) ** 2)
            else:
                f = f0 * (1 - 0.035 * np.exp(-t / 0.010)) * (1 + 0.0022 * np.sin(2 * np.pi * 6.1 * t + j))
            ph = 2 * np.pi * np.cumsum(f) / d.SR + r.uniform(0, 6.28)
            top = int(9500 / f0)
            for h in range(1, top):
                fh = h * f0
                a = h ** -0.55 * (0.55 + 1.2 * np.exp(-0.69 * (np.log2(fh / (2250 * bright ** 0.5)) / 0.55) ** 2)) * d.lp_mag(np.array([fh]), 4200 * bright, 2)[0]
                b += a * np.sin(h * ph + r.uniform(0, 6.28))
        rasp = d.sos_bp(r.standard_normal(m), 900, 4200, 1)
        b = b / np.max(np.abs(b)) + 0.035 * rasp / np.std(rasp) * (1.0 if i != 4 else 2.2)
        d.place(x, b * env, d.ns(at), 1.0)
    x = d.saturate(x, 1.5)
    ir = d.space(d.rng(f"horn_space{i}"), 0.5, 0.75, 0.32, predelay=0.018, early=8, early_span=0.08, stereo=False, bright=3200)
    return d.edges(x + 0.42 * d.convolve(x, ir, n), 0.002, 0.10)


# ---------------------------------------------------------------------------------------------
# rail
# ---------------------------------------------------------------------------------------------

def train() -> np.ndarray:
    """The elevated: five cars of steel on steel at 15 m/s, two bogies each, joints every car length."""
    dur, cars, speed, car = 6.0, 5, 15.0, 18.0
    n, r = d.ns(dur), d.rng("train")
    t = d.times(n)
    drive, sub = np.zeros(n), np.zeros(n)
    for c in range(cars):
        for m, axle in enumerate((0.0, 2.1, 12.5, 14.6)):
            at = (c * car + axle) / speed + r.uniform(-0.004, 0.004)
            g = (1.0, 0.82, 0.92, 0.74)[m] * r.uniform(0.85, 1.12)
            d.place(drive, _w(r.uniform(0.0007, 0.0012)), d.ns(at), g * r.uniform(0.8, 1.2), ring=True)
            d.place(drive, _w(0.0009), d.ns(at + 0.0075), 0.5 * g, ring=True)      # off one rail end, onto the next
            d.place(sub, d.thump(0.36, 124, 63, 0.022, 0.070, attack=0.003), d.ns(at), g, ring=True)
            d.place(sub, d.burst(0.16, r, 240, 1700, 0.001, 0.020), d.ns(at), 1.5 * g, ring=True)
            d.place(sub, d.burst(0.05, r, 1500, 6000, 0.0004, 0.006), d.ns(at), 0.6 * g, ring=True)
    rail = d.modes(0.4, [196, 318, 455, 702, 1060, 1540, 2210, 3150], [0.060, 0.055, 0.048, 0.040, 0.030, 0.022, 0.015, 0.010],
                   [0.8, 0.9, 1.0, 0.9, 0.75, 0.6, 0.42, 0.28], r)
    clack = d.convolve_ring(drive, rail)
    clack /= np.max(np.abs(clack))
    sub /= np.max(np.abs(sub))
    # wheels rolling: roughness at wheel-turn rate, a deck of girders humming below
    turn = 6.0
    roll = d.ring_noise(n, r, lambda f: d.bp_mag(f, 170, 2100, 1) * d.tilt_mag(f, 500, -2.0))
    roll *= 1 + 0.26 * np.cos(2 * np.pi * turn * t) + 0.16 * np.cos(2 * np.pi * 2 * turn * t + 1.2)
    deck = d.ring_noise(n, r, lambda f: d.bump_mag(f, 88, 0.30, 16) * d.bump_mag(f, 151, 0.22, 12) * d.bp_mag(f, 55, 330, 2) + 0.01)
    deck *= np.clip(1 + 0.4 * d.drift(n, r, 2.5), 0.2, None)
    whisk = d.ring_noise(n, r, lambda f: d.bp_mag(f, 2400, 7200, 1)) * (1 + 0.3 * np.cos(2 * np.pi * turn * t + 0.5))
    flange = np.zeros(n)
    for f, g in ((2715.0, 0.6), (4090.0, 0.3)):            # wheels just kissing the curve
        a = np.clip(d.drift(n, r, 1.1) - 0.7, 0, 1.6)
        flange += g * a * d.whistle(n, r, f * (1 + 0.004 * d.drift(n, r, 3.0)), 18)
    motor = d.noisy_harmonics(n, r, 104.0, lambda f, h: (0.9, 0.5, 1.0, 0.35, 0.3, 0.4)[h - 1] if h <= 6 else 0.0, 650, 0.6, 0.15, carrier=0.7)
    x = (0.95 * clack + 0.80 * sub + 0.072 * roll + 0.052 * d.unit(deck) + 0.014 * whisk + 0.022 * flange + 0.018 * motor)
    x = d.saturate(x, 1.35, ring=True)
    ir = d.space(d.rng("viaduct"), 0.5, 0.65, 0.3, predelay=0.010, early=8, early_span=0.05, stereo=False, bright=3000)
    return x + 0.26 * d.convolve_ring(x, ir)


def _blown(dur: float, r: np.random.Generator, parts, onset: float, fall: float, bright: float, air: float) -> np.ndarray:
    """Pipes or diaphragms blown together: [(pitch, start, end, level), ...]. Pitch settles up as they fill."""
    n = d.ns(dur)
    t = d.times(n)
    x = np.zeros(n)
    for f0, a, b, g in parts:
        s = t - a
        env = d.smoothstep(s / onset) * (1 - d.smoothstep((t - b) / fall))
        f = f0 * (1 - 0.055 * np.exp(-np.maximum(s, 0) / (onset * 0.55))) * (1 - 0.018 * d.smoothstep((t - b) / fall))
        f = f * (1 + 0.0016 * np.sin(2 * np.pi * 4.3 * t + f0))
        ph = 2 * np.pi * np.cumsum(f) / d.SR
        y = np.zeros(n)
        for h in range(1, int(min(48, 6500 / f0)) + 1):
            fh = f0 * h
            lv = h ** -0.72 * (0.7 + 0.9 * np.exp(-0.69 * (np.log2(fh / (560 * bright)) / 0.9) ** 2)) * d.lp_mag(np.array([fh]), 1900 * bright, 2)[0]
            y += lv * np.sin(h * ph + r.uniform(0, 6.28)) * np.clip(env, 0, 1) ** (1 + 0.05 * h)
        x += g * y / np.sqrt(np.mean(y[env > 0.9] ** 2))
        hiss = d.sos_bp(r.standard_normal(n), 700, 4500, 1)
        x += g * air * hiss / np.std(hiss) * env
    return x


def train_horn() -> np.ndarray:
    """Three open pipes stacked in fifths: bright, civil, gone round the corner in two seconds."""
    r = d.rng("train_horn")
    x = _blown(2.1, r, ((220.0, 0.010, 0.92, 0.8), (329.6, 0.030, 0.90, 1.0), (493.9, 0.055, 0.88, 0.62)), 0.075, 0.16, 1.9, 0.055)
    x = d.saturate(x / np.max(np.abs(x)), 1.5)
    ir = d.space(d.rng("horn_street"), 1.3, 1.5, 0.5, predelay=0.035, early=9, early_span=0.12, stereo=False, bright=2600)
    y = x + 0.42 * d.convolve(x, ir, len(x))
    t = d.times(len(y))
    return d.edges(y * (1 - d.smoothstep((t - 1.45) / 0.62)), 0.004, 0.05)


# ---------------------------------------------------------------------------------------------
# harbour
# ---------------------------------------------------------------------------------------------

def ferry_engine() -> np.ndarray:
    """A slow marine diesel felt through the deck: eight soft strokes a second and a turning screw."""
    dur = 5.0
    n, r = d.ns(dur), d.rng("ferry_engine")
    t = d.times(n)
    x = np.zeros(n)
    for i in range(40):
        at = (i + r.uniform(-0.03, 0.03)) * dur / 40
        g = (1.0, 0.78, 0.9, 0.7)[i % 4] * r.uniform(0.88, 1.1)
        d.place(x, d.thump(0.20, 96, 54, 0.016, 0.034, attack=0.006), d.ns(at), 0.60 * g, ring=True)
        d.place(x, d.burst(0.14, r, 130, 620, 0.007, 0.021), d.ns(at), 1.05 * g, ring=True)
        d.place(x, d.modes(0.05, [742, 1185, 1830], [0.006, 0.0045, 0.003], [1, 0.7, 0.4], r), d.ns(at + 0.004), 0.085 * g, ring=True)
    x = d.unit(d.saturate(x, 1.7, ring=True))
    hum = d.noisy_harmonics(n, r, 32.0, lambda f, h: (0.2, 0.9, 0.5, 1.0, 0.4, 0.5, 0.3, 0.35)[h - 1] if h <= 8 else 0.0, 280, 0.5, 0.08, carrier=0.75)
    screw = 0.62 + 0.38 * np.cos(2 * np.pi * 3.2 * t) + 0.15 * np.cos(2 * np.pi * 9.6 * t + 1)
    churn = d.ring_noise(n, r, lambda f: d.bp_mag(f, 210, 2300, 1) * d.tilt_mag(f, 500, -3.2)) * np.clip(screw, 0.1, None)
    pool = nature.bubble_pool(r, 40, 220, 1900)
    b = np.zeros(n)
    nature.pour(b, r, pool, d.grain_times(r, dur, 130), 0.5)
    return x + 0.30 * hum + 0.34 * churn + 0.22 * d.unit(b)


def ferry_horn() -> np.ndarray:
    """Two low notes across the water, the second landing on Old Merrin's own pitch."""
    r = d.rng("ferry_horn")
    x = _blown(4.0, r, ((61.74, 0.02, 1.02, 0.75), (123.5, 0.05, 1.00, 0.80), (82.41, 1.16, 2.52, 0.85), (164.8, 1.20, 2.50, 0.90)), 0.15, 0.24, 1.0, 0.045)
    x = d.saturate(x / np.max(np.abs(x)), 2.0)
    ir = d.space(d.rng("harbour"), 2.2, 2.3, 0.8, predelay=0.055, early=10, early_span=0.22, stereo=False, bright=1700)
    y = x + 0.50 * d.convolve(x, ir, len(x))
    t = d.times(len(y))
    return d.edges(y * (1 - d.smoothstep((t - 2.95) / 1.0)), 0.006, 0.06)


def _gull_note(r: np.random.Generator, dur: float, knots, rough: float, open_at: float = 0.4) -> np.ndarray:
    """One cry. knots = [(u, Hz)...]; the bill opens (brighter) around open_at; rough adds voice break."""
    n = d.ns(dur)
    u = np.arange(n) / n
    ku, kf = zip(*knots)
    f = np.exp(np.interp(u, ku, np.log(kf)))
    k = max(3, d.ns(0.010)) | 1
    f = np.convolve(np.pad(f, k // 2, mode="edge"), np.hanning(k + 2)[1:-1] / np.hanning(k + 2).sum(), mode="valid")
    f = f * (1 + 0.006 * np.interp(u, np.linspace(0, 1, 24), r.standard_normal(24)))
    ph = 2 * np.pi * np.cumsum(f) / d.SR
    mouth = np.exp(-((u - open_at) / 0.35) ** 2)
    x = np.zeros(n)
    for h in range(1, 12):
        fh = f * h
        res = 0.30 * np.exp(-0.69 * (np.log2(fh / 1250) / 0.55) ** 2) + 1.0 * np.exp(-0.69 * (np.log2(fh / (2500 + 700 * mouth)) / 0.38) ** 2) \
            + 0.42 * np.exp(-0.69 * (np.log2(fh / 5200) / 0.35) ** 2)
        x += (0.25 + res) * h ** -0.35 * np.sin(h * ph + r.uniform(0, 6.28)) * (fh < 12000)
    split = np.interp(u, np.linspace(0, 1, 9), np.clip(r.uniform(-0.4, 1.0, 9), 0, 1))
    x *= 1 - rough * split * (0.5 + 0.5 * np.sin(ph / 2 + 0.4))
    x += 0.10 * d.sos_bp(r.standard_normal(n), 1800, 6500, 1) * mouth
    env = np.minimum(u / 0.07, 1) ** 0.8 * np.minimum((1 - u) / 0.30, 1) ** 1.2
    return x * env / 3.0


def _gull(i: int) -> np.ndarray:
    r = d.rng(f"gull_{i}")

    def keow(length, top, rough=0.45):
        return _gull_note(r, length, ((0, top * 0.66), (0.10, top * 0.98), (0.35, top), (0.70, top * 0.78), (1, top * 0.52)), rough)

    def ha(length, top, rough=0.3):
        return _gull_note(r, length, ((0, top * 0.84), (0.25, top), (1, top * 0.70)), rough, 0.3)

    parts = {
        1: [(keow(0.46, 1560), 0.12), (keow(0.40, 1500), 0.0)],
        2: [(ha(0.115, 1380), 0.045), (ha(0.12, 1430), 0.045), (ha(0.12, 1400), 0.05), (ha(0.13, 1330), 0.055), (ha(0.15, 1240), 0.0)],
        3: [(_gull_note(r, 0.78, ((0, 900), (0.16, 1240), (0.45, 1330), (0.8, 1150), (1, 760)), 0.25, 0.5), 0.0)],
        4: [(keow(0.62, 1720, 0.6), 0.09), (ha(0.12, 1480), 0.04), (ha(0.12, 1440), 0.05), (ha(0.13, 1360), 0.0)],
        5: [(ha(0.085, 1120, 0.5), 0.07), (ha(0.085, 1160, 0.5), 0.08), (ha(0.10, 1080, 0.5), 0.0)],
    }[i]
    x = nature._string(r, parts)
    tail = d.ns(0.32)
    x = np.concatenate([np.zeros(d.ns(0.004)), x, np.zeros(tail)])
    ir = d.space(d.rng(f"gull_space{i}"), 0.5, 0.6, 0.4, predelay=0.03, early=5, early_span=0.10, stereo=False, bright=4200)
    return d.edges(x + 0.20 * d.convolve(x, ir, len(x)), 0.003, 0.09)


def water_lap() -> np.ndarray:
    """Small waves working at a stone quay. They come when they like."""
    dur = 8.0
    n, r = d.ns(dur), d.rng("water_lap")
    x = np.zeros(n)
    for at, size in ((0.45, 0.85), (1.60, 0.42), (2.75, 1.0), (4.05, 0.50), (4.95, 0.72), (6.35, 0.95), (7.30, 0.38)):
        d.place(x, nature.slap(r, size), d.ns(at - 0.1), 1.0, ring=True)
    pool = nature.bubble_pool(r, 48, 300, 3400)
    rate = np.clip(26 * (1 + 0.8 * d.drift(n, r, 0.7, ctrl=True)), 4, None)
    nature.pour(x, r, pool, d.grain_times(r, dur, rate), 0.20)
    low = d.ring_noise(n, r, lambda f: d.bp_mag(f, 120, 520, 1)) * np.clip(1 + 0.6 * d.drift(n, r, 0.8), 0.1, None)
    sheen = d.ring_noise(n, r, lambda f: d.bp_mag(f, 900, 4200, 1) * d.tilt_mag(f, 1500, -3)) * np.clip(1 + 0.5 * d.drift(n, r, 1.3), 0.1, None)
    return x + 0.022 * low + 0.016 * sheen


def wake() -> np.ndarray:
    """The sea torn open by someone flying a metre above it."""
    dur = 4.0
    n, r = d.ns(dur), d.rng("wake")
    bank = d.Bank(n, 90, 14500, 3.5)
    rip = np.clip(1 + 0.20 * d.drift(n, r, 2.2, ctrl=True), 0.4, None)

    def level(f):
        sheet = d.bp_mag(f, 650, 6800, 1) * d.tilt_mag(f, 1500, -2.0)
        trough = 0.85 * d.bump_mag(f, 235, 0.7, 12) * 0.25 * d.lp_mag(f, 700, 1)
        return rip ** 1.8 * (sheet + trough)

    x = d.unit(d.air(n, r, bank, level, 3.4, 18.0, stereo=False, tie=0.35))
    tear = np.zeros(n)                                     # the edge of the tear: ragged pulses, 30 to 45 a second
    t0 = 0.0
    while t0 < dur - 0.012:
        d.place(tear, d.burst(0.050, r, 480, 5200, 0.0016, r.uniform(0.005, 0.011)), d.ns(t0), r.uniform(0.25, 1.0), ring=True)
        t0 += r.uniform(0.020, 0.036)
    pool = nature.bubble_pool(r, 64, 420, 5200)
    spray = np.zeros(n)
    nature.pour(spray, r, pool, d.grain_times(r, dur, 620), 0.6)
    drops = np.zeros(n)
    fine = [d.burst(0.005, r, f * 0.7, f * 1.4, 0.0002, 0.0008) for f in r.uniform(3000, 9500, 24)]
    for t1 in d.grain_times(r, dur, 170):
        d.place(drops, fine[int(r.integers(24))], d.ns(t1), r.uniform() ** 2.4, ring=True)
    return 0.72 * x + 0.62 * d.unit(tear) + 0.34 * d.unit(spray) + 0.20 * d.unit(drops)


def _splash(i: int) -> np.ndarray:
    r = d.rng(f"splash_{i}")
    size = (0.75, 1.0)[i - 1]
    dur = (1.15, 1.45)[i - 1]
    n = d.ns(dur)
    x = np.zeros(n)
    d.place(x, d.burst(0.40, r, 260, 6500, 0.004, 0.055 + 0.04 * size), 0, 1.0)
    d.place(x, d.burst(0.40, r, 170, 900, 0.006, 0.060), 0, 0.95 * size)
    d.place(x, d.thump(0.34, 172, 84, 0.040, 0.060, attack=0.005), 0, 0.42 * size)
    # the hole closes: one big gulp
    f0 = 225 - 60 * size
    m = d.ns(0.24)
    g = d.modes(0.24, [f0, f0 * 2.02], [0.055, 0.030], [1, 0.35], glide=1 + 0.55 * d.smoothstep(np.arange(m) / m))
    d.place(x, g * np.minimum(np.arange(m) / (0.02 * d.SR), 1), d.ns(0.13 + 0.05 * size), 0.55 * size)
    crown = d.swept_air(dur - 0.05, r, lambda u: 2900 * (4300 / 2900) ** np.minimum(u * 2.4, 1), 1.0,
                        lambda u: d.smoothstep(u / 0.10) * np.exp(-4.3 * u) * (1 - u), floor=0.04, grit_db=3.5, grit_rate=30)
    d.place(x, crown, d.ns(0.03), 0.48)
    pool = nature.bubble_pool(r, 60, 480, 5200)
    ts = 0.10 + (dur - 0.28) * r.beta(1.5, 2.8, int(230 * size))
    nature.pour(x, r, pool, ts, 0.42 * np.exp(-1.2 * ts), ring=False)
    x += flight.grit(r, dur, int(80 * size), lambda u: 0.14 + (dur - 0.30) * u ** 1.5, lo=2400, hi=8500, size=0.14)
    return d.edges(d.saturate(x, 1.4), 0.0015, 0.12)


def fountain() -> np.ndarray:
    """A ring of jets falling into a stone basin."""
    dur = 6.0
    n, r = d.ns(dur), d.rng("fountain")
    bank = d.Bank(n, 160, 13500, 3.5)
    p = np.clip(1 + 0.09 * d.drift(n, r, 1.0, ctrl=True), 0.5, None)

    def level(f):
        return p ** 2 * (d.bp_mag(f, 900, 6200, 1) * d.tilt_mag(f, 2000, -1.2) + 0.26 * d.bump_mag(f, 430, 0.6, 9) * d.lp_mag(f, 900, 1) * 0.4)

    fall = d.unit(d.air(n, r, bank, level, 2.6, 14.0, stereo=False, tie=0.35))
    pool = nature.bubble_pool(r, 80, 620, 6800)
    b = np.zeros(n)
    nature.pour(b, r, pool, d.grain_times(r, dur, 1100), 0.6)
    big = np.zeros(n)
    nature.pour(big, r, nature.bubble_pool(r, 24, 240, 900), d.grain_times(r, dur, 42), 0.8)
    return 0.80 * fall + 0.42 * d.unit(b) + 0.16 * d.unit(big)


# ---------------------------------------------------------------------------------------------
# works, cloth, machinery, small signals
# ---------------------------------------------------------------------------------------------

def steelworks() -> np.ndarray:
    """Number Nine by day: furnace breath, a forge hammer that takes its time, chain, a far clang."""
    dur = 10.0
    n, r = d.ns(dur), d.rng("steelworks")
    t = d.times(n)
    dry = np.zeros(n)
    for at, g in ((0.8, 1.0), (2.35, 0.85), (3.9, 0.95), (6.9, 0.9), (8.45, 1.0)):      # the hammer
        at += r.uniform(-0.03, 0.03)
        for k, kg in ((0.0, 1.0), (0.17, 0.24)):
            d.place(dry, d.thump(0.5, 104, 46, 0.030, 0.090, attack=0.002), d.ns(at + k), 0.75 * g * kg, ring=True)
            d.place(dry, d.burst(0.24, r, 190, 1500, 0.0008, 0.034), d.ns(at + k), 0.90 * g * kg, ring=True)
            f = np.array([233, 392, 548, 815, 1190, 1730, 2480]) * r.uniform(0.985, 1.015, 7)
            d.place(dry, d.modes(0.75, f, [0.16, 0.15, 0.13, 0.10, 0.075, 0.05, 0.03], [0.8, 0.9, 0.8, 0.65, 0.5, 0.35, 0.2], r), d.ns(at + k), 0.24 * g * kg, ring=True)
    for at, f0, g in ((1.6, 610, 0.5), (4.85, 505, 0.7), (5.35, 760, 0.45), (7.75, 655, 0.5)):      # plate and hook
        f = f0 * np.array([1, 1.41, 2.13, 2.78, 3.65, 5.1])
        d.place(dry, d.modes(1.0, f, [0.24, 0.20, 0.15, 0.10, 0.07, 0.04], [1, 0.8, 0.7, 0.5, 0.35, 0.2], r), d.ns(at), 0.13 * g, ring=True)
    for i in range(26):                                    # chain running through a block
        f = r.uniform(1400, 3400)
        at = 5.55 + 0.045 * i + r.uniform(0, 0.012)
        d.place(dry, d.modes(0.05, [f, f * 1.6, f * 2.3], [0.007, 0.005, 0.003], [1, 0.6, 0.4], r), d.ns(at), 0.07 * r.uniform(0.4, 1) * np.sin(np.pi * (i + 1) / 27), ring=True)
    bank = d.Bank(n, 45, 7000, 3.0)
    lick = d.lin(1.3 * d.drift(n, r, 5.0, floor=1.0, ctrl=True) + 0.9 * d.drift(n, r, 0.5, ctrl=True))
    furnace = d.unit(d.air(n, r, bank, lambda f: lick * d.hp_mag(f, 70, 1) * (190.0 / max(f, 190.0)) ** 0.95, 2.6, 5.0, stereo=False))
    crane = d.noisy_harmonics(n, r, 98.0, lambda f, h: (0.7, 1.0, 0.4, 0.5, 0.3)[h - 1] if h <= 5 else 0.0, 500, 0.4, 0.1, carrier=0.7)
    crane *= np.clip(d.gusts(n, r, 1, rise=(1.2, 1.4), fall=(2.2, 2.6)), 0, 1)
    jet = d.ring_noise(n, r, lambda f: d.bp_mag(f, 1700, 6500, 1))
    puff = np.zeros(n)
    for at in (2.9, 9.1):
        u = np.arange(d.ns(0.8)) / d.ns(0.8)
        d.place(puff, d.smoothstep(u / 0.08) * np.exp(-3.4 * u) * (1 - u), d.ns(at), 1.0, ring=True)
    x = dry + 0.105 * furnace + 0.020 * crane + 0.042 * jet * puff
    ir = d.space(d.rng("shed"), 1.6, 1.9, 0.75, predelay=0.018, early=10, early_span=0.09, stereo=False, bright=2600)
    return d.saturate(0.8 * x + 0.62 * d.convolve_ring(x, ir), 1.5, ring=True)


def crowd() -> np.ndarray:
    import voice
    return voice.crowd_loop()


def flag_flap() -> np.ndarray:
    """A big flag on a pole: lighter and quicker than a cape, with a halyard tapping time."""
    dur = 4.0
    n, r = d.ns(dur), d.rng("flag_flap")
    x = np.zeros(n)
    pull = d.drift(n, r, 1.0)
    for i in range(40):
        at = (i + r.uniform(-0.28, 0.28)) * dur / 40
        size = float(np.clip(0.55 + 0.11 * pull[int(at * d.SR) % n] + 0.10 * r.standard_normal(), 0.25, 1.0))
        d.place(x, d.burst(0.12, r, 260, 1300 + 1500 * size, r.uniform(0.004, 0.008), r.uniform(0.012, 0.022)), d.ns(at), 0.9 * size, ring=True)
        d.place(x, d.burst(0.03, r, 1700, 7200, 0.0008, r.uniform(0.003, 0.006)), d.ns(at + 0.008), 0.75 * size ** 1.7, ring=True)
        d.place(x, d.burst(0.09, r, 110, 330, 0.006, 0.018), d.ns(at), 0.40 * size, ring=True)
    env = np.clip(d.ring_filter(np.abs(x), lambda f: d.lp_mag(f, 11, 1)), 0, None)
    env /= env.mean()
    x += 0.028 * d.ring_noise(n, r, lambda f: d.bp_mag(f, 1100, 6500, 1) * d.tilt_mag(f, 2000, -3)) * (0.3 + 0.7 * env)
    for at in (0.36, 0.98, 1.71, 2.22, 2.96, 3.55):
        f = 1210 * r.uniform(0.985, 1.015)
        d.place(x, d.modes(0.22, [f, f * 1.86, f * 2.71, f * 4.1], [0.050, 0.030, 0.018, 0.010], [1, 0.6, 0.4, 0.2], r, attack=0.0005), d.ns(at), 0.085 * r.uniform(0.4, 1), ring=True)
    return x


def roof_fan() -> np.ndarray:
    """Rooftop ventilator: six blades, one of them slightly proud."""
    dur = 3.0
    n, r = d.ns(dur), d.rng("roof_fan")
    t = d.times(n)
    turn = 9.0
    blade = 6 * turn
    hum = sum(a * np.sin(2 * np.pi * blade * k * t + p) for k, a, p in ((1, 0.9, 0.3), (2, 1.0, 1.1), (3, 0.62, 2.0), (4, 0.42, 0.2), (5, 0.30, 2.7), (6, 0.22, 1.6), (8, 0.14, 0.9)))
    hum *= 1 + 0.16 * np.cos(2 * np.pi * turn * t)
    beat = (0.5 + 0.5 * np.cos(2 * np.pi * blade * t)) ** 2
    wobble = 1 + 0.22 * np.cos(2 * np.pi * turn * t + 0.8)
    wash = d.ring_noise(n, r, lambda f: d.bp_mag(f, 230, 2600, 1) * d.tilt_mag(f, 600, -2.6))
    duct = d.ring_noise(n, r, lambda f: d.bump_mag(f, 415, 0.16, 18) * d.bp_mag(f, 200, 900, 1))
    bearing = d.whistle(n, r, 1480 * (1 + 0.002 * np.cos(2 * np.pi * turn * t)), 5) * (0.7 + 0.3 * np.cos(2 * np.pi * turn * t))
    mains = np.sin(2 * np.pi * 120 * t) + 0.5 * np.sin(2 * np.pi * 240 * t + 0.4)
    return 0.42 * d.unit(hum) + 0.72 * wash * (0.55 + 0.75 * beat) * wobble + 0.22 * d.unit(duct) + 0.045 * bearing + 0.07 * mains


def cross_beep() -> np.ndarray:
    """The crossing signal: a soft wooden note, not an alarm."""
    n = d.ns(0.12)
    t = d.times(n)
    f = 987.77
    x = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * f * 2 * t + 0.4) + 0.10 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t / 0.008)
    env = d.smoothstep(t / 0.004) * (0.72 + 0.28 * np.exp(-t / 0.02)) * (1 - d.smoothstep((t - 0.070) / 0.046))
    return d.edges(x * env, 0.001, 0.004)


SOUNDS = {
    "traffic_near": traffic_near, "engine_car": engine_car, "engine_bus": engine_bus, "bus_air": bus_air,
    **{f"horn_{i}": (lambda i=i: _horn(i)) for i in range(1, 5)},
    "train": train, "train_horn": train_horn, "ferry_engine": ferry_engine, "ferry_horn": ferry_horn,
    **{f"gull_{i}": (lambda i=i: _gull(i)) for i in range(1, 6)},
    "crowd": crowd, "cross_beep": cross_beep, "steelworks": steelworks, "fountain": fountain,
    "water_lap": water_lap, "wake": wake,
    **{f"splash_{i}": (lambda i=i: _splash(i)) for i in range(1, 3)},
    "flag_flap": flag_flap, "roof_fan": roof_fan,
}
