"""Interface sounds: a felt pad, a small piece of brass, a breath of cloth. Nothing beeps."""

from __future__ import annotations

import numpy as np

import dsp as d
import flight

G5, B5, D6, E6, G6, B6 = 783.99, 987.77, 1174.66, 1318.51, 1567.98, 1975.53


def _brass(r: np.random.Generator, f: float, tau: float, felt: float = 0.5, soft: float = 0.6) -> np.ndarray:
    """A small brass bar touched with felt. Partials follow a free bar, the mallet hides the bright ones."""
    dur = min(0.9, 7 * tau)
    x = d.modes(dur, [f, f * 1.004, f * 2.756, f * 5.404], [tau, tau * 0.9, tau * 0.34, tau * 0.14],
                [0.62, 0.38, 0.30 * (1 - soft * 0.6), 0.12 * (1 - soft)], attack=0.0016 + 0.0016 * soft)
    y = np.zeros(max(len(x), d.ns(0.06)))
    d.place(y, x, 0, 1.0)
    d.place(y, d.burst(0.05, r, 170, 820, 0.0018, 0.0075), 0, felt)
    return y


def ui_tap() -> np.ndarray:
    r = d.rng("ui_tap")
    x = np.zeros(d.ns(0.13))
    d.place(x, _brass(r, B5, 0.017, felt=0.75, soft=0.85), d.ns(0.001), 1.0)
    return d.edges(x, 0.001, 0.02)


def ui_confirm() -> np.ndarray:
    r = d.rng("ui_confirm")
    x = np.zeros(d.ns(0.52))
    d.place(x, _brass(r, B5, 0.055, felt=0.45), d.ns(0.001), 0.80)
    d.place(x, _brass(r, E6, 0.085, felt=0.30), d.ns(0.090), 1.0)
    return d.edges(x, 0.001, 0.08)


def _slide(name: str, up: bool) -> np.ndarray:
    r = d.rng(name)
    dur = 0.36
    lo, hi = 700.0, 2300.0
    x = 0.42 * d.swept_air(dur, r, (lambda u: lo * (hi / lo) ** d.smoothstep(u / 0.7)) if up else (lambda u: hi * (lo / hi) ** d.smoothstep(u / 0.7)), 0.9,
                           lambda u: d.smoothstep(u / 0.25) * (1 - d.smoothstep((u - 0.35) / 0.6)), grit_db=1.2, grit_rate=8)
    a, b = (G5, D6) if up else (D6, G5)
    d.place(x, _brass(r, a, 0.034, felt=0.5, soft=0.8), d.ns(0.020), 0.62)
    d.place(x, _brass(r, b, 0.045, felt=0.3, soft=0.8), d.ns(0.095), 0.55)
    return d.edges(x, 0.002, 0.05)


def suit_swap() -> np.ndarray:
    """Cloth thrown round the shoulders, a brass clasp, a glint."""
    r = d.rng("suit_swap")
    dur = 0.95
    x = np.zeros(d.ns(dur))
    sweep = d.swept_air(0.42, r, lambda u: 700 * (2400 / 700) ** np.sin(np.pi * u), 1.2, lambda u: np.sin(np.pi * np.minimum(u * 1.15, 1)) ** 1.6, grit_db=3.0, grit_rate=26)
    d.place(x, sweep, 0, 0.62)
    d.place(x, flight.flap(r, 0.75, crack=0.5), d.ns(0.115), 0.52)
    d.place(x, flight.flap(r, 0.42, crack=0.3), d.ns(0.205), 0.40)
    at = d.ns(0.305)
    d.place(x, d.modes(0.09, [1730, 2640, 4120], [0.011, 0.008, 0.005], [1, 0.7, 0.45], r, attack=0.0004), at, 0.34)
    d.place(x, d.burst(0.04, r, 320, 1500, 0.0008, 0.007), at, 0.42)
    for k, (f, g) in enumerate(((E6, 0.40), (B6, 0.26), (E6 * 2.245, 0.13))):
        d.place(x, _brass(r, f, 0.115 - 0.02 * k, felt=0.0, soft=0.5), at + d.ns(0.012 + 0.022 * k), g)
    return d.edges(x, 0.003, 0.14)


SOUNDS = {
    "ui_tap": ui_tap, "ui_confirm": ui_confirm,
    "ui_open": lambda: _slide("ui_open", True), "ui_close": lambda: _slide("ui_close", False),
    "suit_swap": suit_swap,
}
