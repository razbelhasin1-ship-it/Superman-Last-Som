"""Body sounds: things going past, the cape, launches, the boom, landings and footsteps.

Low impacts are always built in three storeys, sub (feel), chest 150-600 Hz (what a phone speaker can
play) and contact detail above 1 kHz (what tells the ear it was cloth, stone or steel).
"""

from __future__ import annotations

import numpy as np

import dsp as d


# ---------------------------------------------------------------------------------------------
# passing things
# ---------------------------------------------------------------------------------------------

def _pass(name: str, dur: float, at: float, before: float, after: float, lo: float, hi: float, width: float,
          flange_ms: float, floor: float = 0.05, power: float = 1.4) -> np.ndarray:
    r = d.rng(name)

    def near(u):
        return d.pass_curve(u, at, before * 1.25, after * 1.35, 1.0)

    x = d.swept_air(dur, r, lambda u: lo * (hi / lo) ** near(u), width,
                    lambda u: d.pass_curve(u, at, before, after, power), floor=floor, grit_db=2.4)
    # sound also arrives off the object's own face: the path difference closes up at the nearest point
    n = len(x)
    u = np.arange(n) / n
    gap = flange_ms * (0.12 + np.sqrt(((u - at) / (before + after)) ** 2 + 0.01))
    return 0.72 * x + 0.42 * d.tap(x, gap * 1e-3 * d.SR, ring=False)


def whoosh_pass_1() -> np.ndarray:
    """A pole: thin and quick."""
    return d.edges(_pass("whoosh_1", 0.42, 0.40, 0.085, 0.13, 750, 3000, 1.0, 3.2), 0.004, 0.03)


def whoosh_pass_2() -> np.ndarray:
    """The corner of a wall: wider, with the low shove of displaced air."""
    x = _pass("whoosh_2", 0.60, 0.38, 0.10, 0.17, 320, 1500, 1.5, 5.0, floor=0.08)
    x += 0.40 * d.shove(0.60, d.rng("whoosh_2b"), 60, 170, 0.40, 0.09, 0.15)
    return d.edges(x, 0.004, 0.04)


def whoosh_pass_3() -> np.ndarray:
    """A run of railings or sign brackets: one rush, chopped finely."""
    x = _pass("whoosh_3", 0.55, 0.42, 0.13, 0.18, 620, 2500, 1.2, 2.4)
    r = d.rng("whoosh_3b")
    n = len(x)
    chop = np.zeros(n)
    t = 0.02
    while t < 0.53:
        g = np.exp(-np.arange(d.ns(0.05)) / d.SR / 0.0085)
        g[:d.ns(0.003)] *= np.linspace(0, 1, d.ns(0.003))
        d.place(chop, g, d.ns(t), r.uniform(0.7, 1.0))
        t += 0.034 * r.uniform(0.9, 1.1)
    chop /= chop.max()
    return d.edges(x * (0.30 + 0.95 * chop), 0.004, 0.03)


def whoosh_pass_4() -> np.ndarray:
    """Something vast sliding by: a low swell more felt than heard."""
    x = _pass("whoosh_4", 0.80, 0.42, 0.13, 0.20, 190, 780, 1.7, 8.5, floor=0.10, power=1.2)
    x += 0.60 * d.shove(0.80, d.rng("whoosh_4b"), 45, 150, 0.45, 0.14, 0.20)
    return d.edges(d.saturate(x, 1.4), 0.006, 0.06)


# ---------------------------------------------------------------------------------------------
# cloth
# ---------------------------------------------------------------------------------------------

def flap(r: np.random.Generator, size: float, weight: float = 1.0, crack: float = 1.0) -> np.ndarray:
    """One beat of heavy cloth. size 0..1. A push of air, the cloth's slap, then ripples to the hem."""
    n = d.ns(0.26)
    x = np.zeros(n)
    top = 520 + 1000 * size
    d.place(x, d.thump(0.16, 150 / weight, 74 / weight, 0.022, 0.030 + 0.012 * weight, attack=0.007), 0, 0.36 * size)
    d.place(x, d.burst(0.20, r, 120, top, r.uniform(0.006, 0.012), r.uniform(0.020, 0.036)), 0, 0.95 * size)
    snap = d.burst(0.06, r, 1100, 5200, 0.0012, r.uniform(0.0055, 0.0095))
    d.place(x, snap, d.ns(r.uniform(0.007, 0.015)), 0.85 * crack * size ** 1.8)
    at, g = 0.0, 0.55
    for _ in range(3):
        at += r.uniform(0.018, 0.030)
        d.place(x, d.burst(0.07, r, 240, 1500 + 1300 * size, 0.003, r.uniform(0.008, 0.015)), d.ns(at), g * size)
        g *= 0.55
    return x


def cape_flutter() -> np.ndarray:
    """Heavy cape in steady wind: uneven beats, rustle that follows them, an occasional good snap."""
    dur = 5.0
    n, r = d.ns(dur), d.rng("cape_flutter")
    x = np.zeros(n)
    pull = d.drift(n, r, 0.9)
    beats = 34
    for i in range(beats):
        at = (i + r.uniform(-0.26, 0.26)) * dur / beats
        here = pull[int(at * d.SR) % n]
        size = np.clip(0.52 + 0.17 * here + 0.13 * r.standard_normal(), 0.18, 1.0)
        if i % 11 == 7:
            size = min(1.0, size + 0.25)
        d.place(x, flap(r, size, weight=r.uniform(0.95, 1.2), crack=0.8), d.ns(at), 1.0, ring=True)
        if r.uniform() < 0.35:       # an under-beat from the other swallow tail
            d.place(x, flap(r, size * 0.45, crack=0.5), d.ns(at + r.uniform(0.05, 0.085)), 1.0, ring=True)
    env = d.ring_filter(np.abs(x), lambda f: d.lp_mag(f, 9, 1))
    env = np.clip(env / env.mean(), 0, None)
    rustle = d.ring_noise(n, r, lambda f: d.bp_mag(f, 850, 5200, 1) * d.tilt_mag(f, 1500, -3))
    crinkle = np.clip(1.0 + 0.5 * d.drift(n, r, 24.0), 0.1, None)
    x += rustle * crinkle * (0.25 + 0.75 * env) * 0.030
    push = d.ring_noise(n, r, lambda f: d.bp_mag(f, 110, 480, 1))
    x += push * (0.4 + 0.6 * env) * 0.050
    return d.saturate(x, 1.5, ring=True)


def _cape_snap(name: str, size: float, dur: float, lead: float, tails: int) -> np.ndarray:
    r = d.rng(name)
    n = d.ns(dur)
    x = np.zeros(n)
    # the cloth gathers, then runs out of slack
    gather = d.burst(lead + 0.02, r, 500, 3600, lead, 0.006, power=2.0)
    d.place(x, gather, 0, 0.16)
    at = d.ns(lead)
    d.place(x, d.thump(0.20, 175 - 45 * size, 70, 0.018, 0.034, attack=0.0025), at, 0.46 * size)
    d.place(x, d.burst(0.14, r, 160, 1300, 0.0018, 0.021), at, 1.0)
    d.place(x, d.burst(0.05, r, 1300, 6400, 0.0006, 0.0052), at, 1.05)
    d.place(x, d.burst(0.09, r, 900, 3600, 0.0010, 0.014), at + d.ns(0.002), 0.5)
    t, g = lead, 0.50
    for _ in range(tails):
        t += r.uniform(0.045, 0.075)
        d.place(x, flap(r, g, crack=0.7), d.ns(t), 0.85)
        g *= 0.62
    return d.edges(d.saturate(x, 1.6), 0.002, 0.03)


def cape_snap_1() -> np.ndarray:
    return _cape_snap("cape_snap_1", 0.80, 0.34, 0.022, 2)


def cape_snap_2() -> np.ndarray:
    return _cape_snap("cape_snap_2", 1.00, 0.42, 0.034, 3)


def cape_snap_3() -> np.ndarray:
    return _cape_snap("cape_snap_3", 0.65, 0.28, 0.016, 1)


def cape_snap_4() -> np.ndarray:
    return _cape_snap("cape_snap_4", 0.92, 0.46, 0.045, 3)


# ---------------------------------------------------------------------------------------------
# launch, brake, boom
# ---------------------------------------------------------------------------------------------

def grit(r: np.random.Generator, dur: float, count: int, when, lo=2600.0, hi=9500.0, size=1.0) -> np.ndarray:
    """Loose stone dust and chips: tiny dry ticks. `when(u)` maps uniform 0..1 to seconds."""
    x = np.zeros(d.ns(dur))
    for _ in range(count):
        t = when(r.uniform())
        a = r.uniform() ** 2.6
        f = lo * (hi / lo) ** r.uniform()
        g = d.burst(0.010, r, f * 0.72, f * 1.35, 0.00025, 0.0007 + 0.0016 * a)
        d.place(x, g, d.ns(t), size * (0.15 + 0.85 * a))
    return x


def launch_soft() -> np.ndarray:
    """Heels leave the stone: a scuff, then the air simply takes the weight."""
    r = d.rng("launch_soft")
    dur = 0.95
    x = d.swept_air(dur, r, lambda u: 240 + 640 * d.smoothstep(u / 0.55) - 260 * d.smoothstep((u - 0.55) / 0.45),
                    1.35, lambda u: d.smoothstep(u / 0.34) * (1 - d.smoothstep((u - 0.36) / 0.62)) ** 1.3, floor=0.04,
                    grit_db=2.0, grit_rate=7.0) * 0.75
    x += 0.26 * d.shove(dur, r, 60, 160, 0.30, 0.16, 0.26)
    d.place(x, d.burst(0.09, r, 1500, 5200, 0.018, 0.020), d.ns(0.004), 0.10)
    d.place(x, grit(r, 0.25, 9, lambda u: 0.01 + 0.18 * u), 0, 0.12)
    d.place(x, flap(r, 0.55, crack=0.3), d.ns(0.27), 0.34)
    d.place(x, flap(r, 0.35, crack=0.2), d.ns(0.45), 0.26)
    return d.edges(x, 0.004, 0.06)


def launch_hard() -> np.ndarray:
    """Compression, a stone-deep thump, chips jumping off the pavement, then a wall of rising air."""
    r = d.rng("launch_hard")
    dur = 1.4
    n = d.ns(dur)
    x = np.zeros(n)
    # compression: the ground takes the load for a few hundredths of a second
    d.place(x, d.burst(0.075, r, 90, 700, 0.055, 0.010, power=2.2), 0, 0.42)
    hit = 0.052
    d.place(x, d.thump(0.80, 132, 40, 0.045, 0.150, attack=0.003), d.ns(hit), 0.78)
    d.place(x, d.thump(0.24, 340, 158, 0.022, 0.046, attack=0.0015), d.ns(hit), 0.85)
    d.place(x, d.burst(0.34, r, 190, 1300, 0.0015, 0.060), d.ns(hit), 1.60)
    d.place(x, d.burst(0.10, r, 1200, 6500, 0.0006, 0.014), d.ns(hit), 0.95)
    x = d.saturate(x, 2.3)
    # rushing air: opens upward as he leaves, then thins behind him
    rush = d.swept_air(dur - hit, r,
                       lambda u: 300 * (2900 / 300) ** d.smoothstep(u / 0.30) * (900 / 2900) ** d.smoothstep((u - 0.32) / 0.68),
                       lambda u: 1.0 + 0.7 * d.smoothstep(u / 0.25),
                       lambda u: d.smoothstep(u / 0.16) * np.exp(-2.9 * np.maximum(u - 0.18, 0)) * (1 - d.smoothstep((u - 0.70) / 0.30)),
                       floor=0.10, grit_db=3.0, grit_rate=22.0)
    d.place(x, rush, d.ns(hit + 0.006), 1.85)
    d.place(x, flap(r, 0.95, crack=0.9), d.ns(hit + 0.085), 0.42)
    d.place(x, flap(r, 0.70, crack=0.6), d.ns(hit + 0.185), 0.30)
    # chips lift at once and patter back down later
    d.place(x, grit(r, 0.40, 26, lambda u: 0.055 + 0.20 * u ** 1.6), 0, 0.22)
    d.place(x, grit(r, dur, 34, lambda u: 0.42 + 0.70 * u ** 0.8, lo=1900, hi=7000), 0, 0.13)
    return d.edges(x, 0.002, 0.09)


def brake_whoomp() -> np.ndarray:
    """Stopping dead in the air: the wake catches up, folds round him and lets go."""
    r = d.rng("brake_whoomp")
    dur = 1.0
    x = d.swept_air(dur, r, lambda u: 1500 * (420 / 1500) ** d.smoothstep(u / 0.16) * (210 / 420) ** d.smoothstep((u - 0.2) / 0.8),
                    lambda u: 1.6 - 0.5 * u,
                    lambda u: np.minimum(u / 0.055, 1.0) ** 1.6 * np.exp(-5.2 * np.maximum(u - 0.055, 0)) + 0.16 * np.exp(-((u - 0.42) / 0.2) ** 2),
                    floor=0.06, grit_db=2.6, grit_rate=12.0)
    body = np.zeros(d.ns(dur))
    d.place(body, d.thump(0.70, 62, 44, 0.20, 0.12, attack=0.036), d.ns(0.012), 0.55)
    d.place(body, d.thump(0.40, 230, 118, 0.055, 0.065, attack=0.022), d.ns(0.018), 0.80)
    d.place(body, d.burst(0.46, r, 170, 900, 0.028, 0.085), d.ns(0.010), 1.40)
    x = 0.80 * x + d.saturate(body, 2.0) * 0.85
    d.place(x, flap(r, 1.0, weight=1.15, crack=0.8), d.ns(0.115), 0.55)
    d.place(x, flap(r, 0.6, crack=0.5), d.ns(0.235), 0.36)
    d.place(x, flap(r, 0.35, crack=0.3), d.ns(0.37), 0.28)
    return d.edges(x, 0.003, 0.08)


def sonic_boom() -> np.ndarray:
    """One low boom, then the city handing it from street to street until it is gone."""
    r = d.rng("sonic_boom")
    dur = 3.0
    n = d.ns(dur)
    t = d.times(n)
    lead = 0.012
    # pressure front: a sharp rise that relaxes through zero (blast-wave shape), softened by distance
    tau = 0.036
    tt = np.maximum(t - lead, 0.0)
    front = np.where(t > lead, (1.0 - tt / tau) * np.exp(-tt / tau), 0.0)
    front = d.sos_lp(front, 1500, 1)
    core = 1.0 * front
    d.place(core, d.thump(1.3, 70, 32, 0.10, 0.24, attack=0.006), d.ns(lead), 0.50)
    d.place(core, d.thump(0.40, 190, 92, 0.05, 0.075, attack=0.003), d.ns(lead), 0.70)
    d.place(core, d.burst(0.60, r, 150, 760, 0.0025, 0.095), d.ns(lead), 1.55)
    d.place(core, d.burst(0.22, r, 600, 2800, 0.0010, 0.032), d.ns(lead), 0.95)
    core = d.saturate(core, 2.4)

    # roll: facades answer in loose groups, each reply smeared, duller and wider than the last
    tail = np.zeros((n, 2))
    groups = ((0.20, 0.05, 4, 0.34), (0.44, 0.10, 7, 0.32), (0.84, 0.15, 8, 0.27), (1.32, 0.20, 8, 0.20),
              (1.88, 0.24, 6, 0.125))
    for at, spread, count, level in groups:
        for _ in range(count):
            ti = at + abs(r.normal(0, spread))
            top = float(np.clip(1900 * np.exp(-0.75 * ti), 330, 1900)) * r.uniform(0.8, 1.2)
            reply = d.burst(0.75, r, r.uniform(62, 105), top, 0.006 + 0.022 * ti * r.uniform(0.6, 1.4),
                            r.uniform(0.050, 0.085) + 0.045 * ti, order=1)
            g = level * r.uniform(0.45, 1.1)
            l, rr = d.pan(r.uniform(-0.75, 0.75))
            d.place(tail, reply, d.ns(ti), (g * l * 1.35, g * rr * 1.35))
    # diffuse rumble that churns as it dies
    churn = np.zeros((n, 2))
    for c in range(2):
        y = r.standard_normal(n)
        y = d.sos_bp(y, 70, 620, 1)
        y /= np.std(y)
        slow = np.interp(t, np.linspace(0, dur, 40), 1.0 + 0.42 * r.standard_normal(40))
        churn[:, c] = y * np.clip(slow, 0.2, 2) * d.smoothstep(t / 0.35) * np.exp(-t / 0.62)
    mix = churn.mean(axis=1, keepdims=True)
    churn = 0.55 * churn + 0.45 * mix
    out = np.stack([core, core], axis=1) * 0.92 + tail + 0.115 * churn
    out *= (1 - d.smoothstep((t - 2.25) / 0.74))[:, None]
    return d.edges(out, 0.002, 0.05)


# ---------------------------------------------------------------------------------------------
# touching the ground
# ---------------------------------------------------------------------------------------------

_street = None


def street(x: np.ndarray, wet: float = 0.30, seed: str = "street") -> np.ndarray:
    """A breath of outdoor stone around a dry one-shot: a few early returns, no ring."""
    r = d.rng(seed)
    ir = d.space(r, 0.16, 0.22, 0.10, predelay=0.006, early=7, early_span=0.05, stereo=False, bright=3500)
    return x + wet * d.convolve(x, ir, len(x))


def _sole(r: np.random.Generator, weight: float, hard: float) -> np.ndarray:
    """One contact of a boot on stone: body, slap, edge."""
    x = np.zeros(d.ns(0.12))
    f = np.array([148, 292, 560, 1080, 1950, 3300]) * r.uniform(0.88, 1.12, 6)
    tau = np.array([0.017, 0.011, 0.0070, 0.0042, 0.0026, 0.0016])
    amp = np.array([0.50, 0.55, 0.52, 0.46 * hard, 0.38 * hard, 0.24 * hard]) * r.uniform(0.75, 1.25, 6)
    ring = d.modes(0.10, f, tau, amp)
    d.place(x, np.convolve(ring, _tap_shape(0.0016 / max(hard, 0.4)))[:len(x)], 0, weight)
    d.place(x, d.burst(0.05, r, 380, 2300, 0.0010, 0.0085), 0, 0.72 * weight)
    d.place(x, d.burst(0.02, r, 1800, 6500, 0.0004, 0.0028), 0, 0.42 * weight * hard)
    return x


def _tap_shape(width: float) -> np.ndarray:
    m = max(3, d.ns(width))
    w = np.hanning(m + 2)[1:-1]
    return w / w.sum()


def _step_stone(i: int) -> np.ndarray:
    r = d.rng(f"step_stone_{i}")
    x = np.zeros(d.ns(0.30))
    gap = r.uniform(0.052, 0.082)
    d.place(x, _sole(r, 1.0, r.uniform(0.75, 1.05)), d.ns(0.003), 1.0)
    d.place(x, _sole(r, r.uniform(0.42, 0.62), r.uniform(0.55, 0.8)), d.ns(0.003 + gap), 1.0)
    d.place(x, d.burst(0.10, r, 900, 4200, 0.022, 0.022), d.ns(0.012 + gap * 0.4), r.uniform(0.05, 0.10))
    x += grit(r, 0.30, int(r.integers(7, 15)), lambda u: 0.006 + 0.17 * u, size=0.10)
    return d.edges(street(x, 0.30, f"stone{i}"), 0.001, 0.04)


def _step_grass(i: int) -> np.ndarray:
    r = d.rng(f"step_grass_{i}")
    x = np.zeros(d.ns(0.34))
    d.place(x, d.thump(0.14, 118, 72, 0.018, 0.026, attack=0.005), d.ns(0.006), 0.55)
    d.place(x, d.burst(0.14, r, 180, 780, 0.008, 0.026), d.ns(0.004), 0.42)
    gap = r.uniform(0.070, 0.105)
    for at, g, tau in ((0.004, 1.0, 0.050), (0.004 + gap, 0.62, 0.060)):
        d.place(x, d.burst(0.20, r, 1500, 7800, 0.018, tau * 0.8), d.ns(at), 0.22 * g)
        for _ in range(int(r.integers(34, 52))):          # blades bending and letting go
            t = at + r.beta(1.6, 3.4) * 0.17
            f = 1700 * (8200 / 1700) ** r.uniform()
            d.place(x, d.burst(0.012, r, f * 0.7, f * 1.4, 0.0008, r.uniform(0.0010, 0.0032)), d.ns(t),
                    g * 0.40 * r.uniform() ** 1.7)
    return d.edges(x, 0.002, 0.05)


def _step_metal(i: int) -> np.ndarray:
    r = d.rng(f"step_metal_{i}")
    n = d.ns(0.55)
    base = (204.0, 233.0, 187.0, 251.0)[i - 1]
    ratio = np.array([1.0, 1.58, 2.24, 2.92, 3.46, 4.11, 5.43, 6.79, 8.21, 10.3]) * (1 + 0.02 * r.standard_normal(10))
    tau = np.array([0.120, 0.095, 0.085, 0.064, 0.055, 0.042, 0.032, 0.025, 0.018, 0.013])
    amp = np.array([1.0, 0.62, 0.72, 0.42, 0.48, 0.32, 0.26, 0.17, 0.11, 0.07]) * d.lin(3.0 * r.standard_normal(10))
    plate = d.modes(0.5, base * ratio, tau, amp, r)
    drive = np.zeros(n)
    gap = r.uniform(0.055, 0.085)
    d.place(drive, _tap_shape(0.0009), d.ns(0.003), 1.0)
    d.place(drive, _tap_shape(0.0014), d.ns(0.003 + gap), r.uniform(0.40, 0.60))
    x = d.convolve(drive, plate, n)
    x /= np.max(np.abs(x))
    d.place(x, d.thump(0.10, 128, 88, 0.012, 0.018, attack=0.002), d.ns(0.003), 0.55)
    d.place(x, d.burst(0.05, r, 420, 2600, 0.001, 0.008), d.ns(0.003), 0.45)
    d.place(x, d.burst(0.05, r, 420, 2300, 0.001, 0.009), d.ns(0.003 + gap), 0.26)
    for _ in range(int(r.integers(2, 5))):                # a loose fixing answers
        f = r.uniform(1700, 3900)
        d.place(x, d.modes(0.06, [f, f * 1.47], [0.011, 0.007], [1, 0.6], r), d.ns(r.uniform(0.02, 0.17)), r.uniform(0.02, 0.07))
    return d.edges(x, 0.001, 0.12)


def _step_ice(i: int) -> np.ndarray:
    r = d.rng(f"step_ice_{i}")
    x = np.zeros(d.ns(0.36))
    gap = r.uniform(0.055, 0.080)
    d.place(x, d.thump(0.10, 160, 96, 0.012, 0.018, attack=0.002), d.ns(0.004), 0.55)
    for at, g in ((0.004, 1.0), (0.004 + gap, 0.6)):
        f = np.sort(r.uniform(1500, 7600, 9))
        d.place(x, d.modes(0.10, f, 0.020 * (1500 / f) ** 0.5 * r.uniform(0.6, 1.5, 9), 0.22 * r.uniform(0.3, 1.0, 9), r),
                d.ns(at), g)
        d.place(x, d.burst(0.05, r, 700, 5200, 0.0006, 0.0065), d.ns(at), 0.62 * g)
        for _ in range(int(r.integers(14, 24))):          # frost crushing under the boot
            t = at + r.exponential(0.028)
            fc = 2200 * (9500 / 2200) ** r.uniform()
            d.place(x, d.burst(0.008, r, fc * 0.75, fc * 1.3, 0.0002, r.uniform(0.0006, 0.0018)), d.ns(min(t, 0.30)),
                    g * 0.55 * r.uniform() ** 2.0)
    return d.edges(street(x, 0.20, f"ice{i}"), 0.001, 0.05)


def _land_soft(i: int) -> np.ndarray:
    r = d.rng(f"land_soft_{i}")
    x = np.zeros(d.ns(0.55))
    at = 0.004                                             # the game calls this at the moment of contact
    d.place(x, d.thump(0.26, 150, 76, 0.022, 0.040, attack=0.004), d.ns(at), 0.22)
    d.place(x, d.burst(0.18, r, 240, 1150, 0.003, 0.034), d.ns(at), 1.15)
    d.place(x, _sole(r, 0.80, 0.85), d.ns(at), 1.0)
    d.place(x, _sole(r, 0.55, 0.52), d.ns(at + r.uniform(0.026, 0.044)), 1.0)
    d.place(x, d.burst(0.12, r, 1300, 4600, 0.014, 0.024), d.ns(at + 0.01), 0.09)
    d.place(x, flap(r, 0.50, crack=0.25), d.ns(at + r.uniform(0.10, 0.14)), 0.38)
    d.place(x, flap(r, 0.28, crack=0.15), d.ns(at + r.uniform(0.21, 0.26)), 0.32)
    x += grit(r, 0.55, 8, lambda u: at + 0.02 + 0.22 * u, size=0.07)
    return d.edges(street(x, 0.34, f"land{i}"), 0.003, 0.06)


def land_heavy() -> np.ndarray:
    """Full weight onto stone: one blow, dust and chips thrown out and raining back."""
    r = d.rng("land_heavy")
    dur = 1.3
    x = np.zeros(d.ns(dur))
    at = 0.006
    d.place(x, d.thump(0.80, 112, 38, 0.034, 0.135, attack=0.002), d.ns(at), 0.80)
    d.place(x, d.thump(0.24, 300, 142, 0.018, 0.042, attack=0.0012), d.ns(at), 0.90)
    d.place(x, d.burst(0.34, r, 170, 1200, 0.0010, 0.060), d.ns(at), 1.60)
    d.place(x, d.burst(0.10, r, 1000, 6200, 0.0004, 0.014), d.ns(at), 1.00)
    d.place(x, _sole(r, 0.7, 1.0), d.ns(at), 0.7)
    x = d.saturate(x, 2.4)
    stone = d.modes(0.35, [210, 338, 521, 803, 1240], [0.055, 0.042, 0.030, 0.020, 0.013], [0.5, 0.45, 0.35, 0.22, 0.14], r)
    d.place(x, stone, d.ns(at), 0.40)
    dust = d.swept_air(0.95, r, lambda u: 2100 * (620 / 2100) ** u, 1.4, lambda u: np.minimum(u / 0.03, 1) * np.exp(-4.4 * u) * (1 - u) ** 0.5,
                       floor=0.05)
    d.place(x, dust, d.ns(at + 0.008), 0.36)
    d.place(x, grit(r, dur, 60, lambda u: 0.02 + 0.85 * u ** 1.7, lo=1500, hi=8000), 0, 0.30)
    for _ in range(11):                                   # larger chips skip on the paving
        t = 0.09 + 0.75 * r.uniform() ** 1.3
        f = r.uniform(1300, 3600)
        hop = r.uniform(0.035, 0.075)
        for k in range(3):
            tick = d.modes(0.03, [f, f * 1.7, f * 2.6], [0.0040, 0.0026, 0.0016], [1, 0.6, 0.35], r)
            d.place(x, tick, d.ns(t + hop * (1 - 0.5 ** k) * 2), 0.11 * 0.5 ** k * np.exp(-1.2 * t))
    d.place(x, flap(r, 0.95, weight=1.1, crack=0.7), d.ns(0.115), 0.40)
    d.place(x, flap(r, 0.5, crack=0.4), d.ns(0.25), 0.28)
    return d.edges(street(x, 0.42, "landh"), 0.001, 0.10)


def superspeed() -> np.ndarray:
    """Running faster than steps can be counted: footfalls blur into a drum roll inside tearing air."""
    dur, rate = 4.0, 24
    n, r = d.ns(dur), d.rng("superspeed")
    x = np.zeros((n, 2))
    lift = d.drift(n, r, 0.7)
    count = int(dur * rate)
    for i in range(count):
        at = (i + r.uniform(-0.07, 0.07)) / rate
        g = d.lin(1.6 * r.standard_normal() + 1.1 * lift[int(at * d.SR) % n]) * (1.0 if i % 2 == 0 else 0.84)
        foot = np.zeros(d.ns(0.07))
        d.place(foot, d.thump(0.07, 176, 86, 0.010, 0.013, attack=0.0015), 0, 0.85)
        d.place(foot, d.burst(0.05, r, 330, 2100, 0.0010, 0.0075), 0, 0.55)
        d.place(foot, d.burst(0.05, r, 1900, 6800, 0.0040, 0.0085), d.ns(0.006), 0.20)
        l, rr = d.pan(-0.22 if i % 2 == 0 else 0.22)
        d.place(x, foot, d.ns(at), (g * l, g * rr), ring=True)
    x = d.saturate(x, 1.6, ring=True)
    x /= d.rms(x)
    bank = d.Bank(n, 160, 15000, 3.0)
    v = 1.0 + 0.10 * d.drift(n, r, 1.1, ctrl=True)

    def level(f):
        return v ** 2 * d.hp_mag(f, 420, 1) * (700.0 / max(f, 700.0)) ** 0.45 * d.lp_mag(f, 7500, 1)

    a = d.air(n, r, bank, level, 2.4, 6.0, width=0.55)
    a /= d.rms(a)
    t = d.times(n)
    pulse = 1.0 + 0.24 * np.cos(2 * np.pi * rate * t) + 0.10 * np.cos(2 * np.pi * rate / 2 * t + 0.7)
    out = 0.78 * x + 0.80 * a * pulse[:, None]
    chips = np.zeros((n, 2))
    for t0 in d.grain_times(r, dur, 26):
        f = 2500 * (8500 / 2500) ** r.uniform()
        l, rr = d.pan(r.uniform(-0.8, 0.8))
        g = 0.9 * r.uniform() ** 2.2
        d.place(chips, d.burst(0.010, r, f * 0.75, f * 1.3, 0.0003, 0.0014), d.ns(t0), (g * l, g * rr), ring=True)
    return out + 0.55 * chips


SOUNDS = {
    "whoosh_pass_1": whoosh_pass_1, "whoosh_pass_2": whoosh_pass_2,
    "whoosh_pass_3": whoosh_pass_3, "whoosh_pass_4": whoosh_pass_4,
    "cape_flutter": cape_flutter,
    "cape_snap_1": cape_snap_1, "cape_snap_2": cape_snap_2, "cape_snap_3": cape_snap_3, "cape_snap_4": cape_snap_4,
    "launch_soft": launch_soft, "launch_hard": launch_hard, "brake_whoomp": brake_whoomp, "sonic_boom": sonic_boom,
    "land_soft_1": lambda: _land_soft(1), "land_soft_2": lambda: _land_soft(2), "land_heavy": land_heavy,
    **{f"step_stone_{i}": (lambda i=i: _step_stone(i)) for i in range(1, 7)},
    **{f"step_grass_{i}": (lambda i=i: _step_grass(i)) for i in range(1, 5)},
    **{f"step_metal_{i}": (lambda i=i: _step_metal(i)) for i in range(1, 5)},
    **{f"step_ice_{i}": (lambda i=i: _step_ice(i)) for i in range(1, 4)},
    "superspeed": superspeed,
}
