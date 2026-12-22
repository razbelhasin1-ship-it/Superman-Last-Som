"""Synthesis toolkit for WINDHOVER's sound.

Two ideas carry most of the work:

* **Loops live on a ring.** Noise is drawn in the frequency domain, modulators are periodic, grains
  and reverb tails wrap past the end back to the start. A loop therefore has no seam to hide.
* **Nothing is static.** Textures are split into bands whose levels drift independently, driven by
  gust curves, so a held sound keeps moving the way air, water and machinery do.

Everything is seeded by name. The same source always renders the same samples.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import signal

SR = 44100
CTRL = 441  # control rate for modulators, divides SR exactly


# ---------------------------------------------------------------------------------------------
# basics
# ---------------------------------------------------------------------------------------------

def rng(name: str) -> np.random.Generator:
    """A generator that depends only on `name`."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8], "little")))


def ns(seconds: float) -> int:
    return int(round(seconds * SR))


def lin(db: float | np.ndarray) -> float | np.ndarray:
    return 10.0 ** (np.asarray(db) / 20.0)


def to_db(x: float | np.ndarray) -> float | np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def unit(x: np.ndarray) -> np.ndarray:
    """Scale to RMS 1."""
    return x / max(rms(x), 1e-12)


def times(n: int) -> np.ndarray:
    return np.arange(n) / SR


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------------------------
# magnitude shapes, used to colour spectra
# ---------------------------------------------------------------------------------------------

def hp_mag(f, fc, order=2):
    r = (np.maximum(f, 1e-6) / fc) ** (2 * order)
    return np.sqrt(r / (1.0 + r))


def lp_mag(f, fc, order=2):
    return 1.0 / np.sqrt(1.0 + (np.maximum(f, 1e-6) / fc) ** (2 * order))


def bp_mag(f, lo, hi, order=2):
    return hp_mag(f, lo, order) * lp_mag(f, hi, order)


def tilt_mag(f, f0, db_per_oct):
    return (np.maximum(f, 8.0) / f0) ** (db_per_oct / 6.0206)


def bump_mag(f, fc, width_oct, gain_db):
    """A bell of `gain_db` around fc. width_oct is the half-width at half height."""
    d = np.log2(np.maximum(f, 1.0) / fc) / width_oct
    return lin(gain_db * np.exp(-0.6931 * d * d))


def reso_mag(f, fc, q):
    """Magnitude of a two-pole resonance, 1.0 at the peak."""
    x = np.maximum(f, 1e-3) / fc
    return 1.0 / np.sqrt(1.0 + (q * (x - 1.0 / x)) ** 2)


# ---------------------------------------------------------------------------------------------
# periodic noise and modulators
# ---------------------------------------------------------------------------------------------

def _spectrum(n: int, r: np.random.Generator) -> np.ndarray:
    x = r.standard_normal(n // 2 + 1) + 1j * r.standard_normal(n // 2 + 1)
    x[0] = 0.0
    if n % 2 == 0:
        x[-1] = 0.0
    return x


def ring_noise(n: int, r: np.random.Generator, shape=None) -> np.ndarray:
    """Noise whose last sample leads into its first. `shape(f)` colours it. RMS 1."""
    x = _spectrum(n, r)
    if shape is not None:
        x *= shape(np.fft.rfftfreq(n, 1.0 / SR))
    return unit(np.fft.irfft(x, n))


def ring_filter(x: np.ndarray, shape) -> np.ndarray:
    """Zero-phase filter on the ring (or on padded one-shots). Accepts (n,) or (n, ch)."""
    n = x.shape[0]
    f = np.fft.rfftfreq(n, 1.0 / SR)
    m = shape(f)
    if x.ndim == 2:
        m = m[:, None]
    return np.fft.irfft(np.fft.rfft(x, axis=0) * m, n, axis=0)


def n_ctrl(n: int) -> int:
    return max(8, int(round(n * CTRL / SR)))


def upsample(c: np.ndarray, n: int) -> np.ndarray:
    """Band-limited periodic interpolation of a control curve to n samples."""
    nc = len(c)
    if nc == n:
        return c
    spec = np.fft.rfft(c)
    if nc % 2 == 0:
        spec = spec.copy()
        spec[-1] *= 0.5
    return np.fft.irfft(spec, n) * (n / nc)


def drift(n: int, r: np.random.Generator, rate: float, rolloff: float = 1.5, floor: float = 0.0,
          ctrl: bool = False) -> np.ndarray:
    """Periodic random curve, mean 0, std 1, energy mostly below `rate` Hz."""
    nc = n_ctrl(n)
    dur = n / SR
    x = _spectrum(nc, r)
    f = np.arange(len(x)) / dur
    x *= 1.0 / (1.0 + (f / max(rate, 1e-6)) ** 2) ** rolloff
    if floor > 0.0:
        x *= hp_mag(f, floor, 2)
    x[f > CTRL * 0.4] = 0.0
    c = np.fft.irfft(x, nc)
    c = (c - c.mean()) / max(c.std(), 1e-9)
    return c if ctrl else upsample(c, n)


def gusts(n: int, r: np.random.Generator, count: int, rise=(0.5, 1.2), fall=(1.2, 3.2),
          ctrl: bool = False) -> np.ndarray:
    """0..1 curve of `count` gusts that arrive faster than they leave, spread around the ring."""
    nc = n_ctrl(n)
    dur = n / SR
    t = np.arange(nc) * dur / nc
    out = np.zeros(nc)
    base = r.uniform(0.0, dur)
    for i in range(count):
        at = (base + (i + r.uniform(-0.28, 0.28)) * dur / count) % dur
        up, down = r.uniform(*rise), r.uniform(*fall)
        size = r.uniform(0.55, 1.0)
        for wrap in (-dur, 0.0, dur):
            d = t - at - wrap
            out += size * np.where(d < 0.0, np.exp(-((d / up) ** 2)), np.exp(-((np.maximum(d, 0) / down) ** 1.5)))
    out = (out - out.min()) / max(np.ptp(out), 1e-9)
    if ctrl:
        return out
    return np.clip(upsample(out, n), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# band-split time-varying filter
# ---------------------------------------------------------------------------------------------

class Bank:
    """Log-spaced bands with raised-cosine overlap; equal gains rebuild the input inside lo..hi.

    Outside that range the bank is silent.
    """

    def __init__(self, n: int, lo: float = 28.0, hi: float = 17000.0, per_oct: float = 3.0):
        self.n = n
        octs = np.log2(hi / lo)
        k = int(round(octs * per_oct)) + 1
        self.fc = lo * 2.0 ** (np.arange(k) * octs / (k - 1))
        f = np.fft.rfftfreq(n, 1.0 / SR)
        pos = np.log2(np.maximum(f, 1e-3) / lo) * (k - 1) / octs
        self.slices, self.weights = [], []
        for i in range(k):
            w = np.zeros(len(f))
            d = pos - i
            inside = np.abs(d) < 1.0
            w[inside] = 0.5 + 0.5 * np.cos(np.pi * d[inside])
            nz = np.flatnonzero(w)
            self.slices.append(slice(nz[0], nz[-1] + 1))
            self.weights.append(w[nz[0]:nz[-1] + 1])

    def __len__(self) -> int:
        return len(self.fc)

    def render(self, spectrum: np.ndarray, gains: np.ndarray) -> np.ndarray:
        """`gains` is (bands, control samples). Returns n samples, periodic."""
        out = np.zeros(self.n)
        buf = np.zeros(len(spectrum), dtype=complex)
        for i, (s, w) in enumerate(zip(self.slices, self.weights)):
            g = gains[i]
            if np.max(g) < 1e-5:
                continue
            buf[:] = 0.0
            buf[s] = spectrum[s] * w
            out += np.fft.irfft(buf, self.n) * upsample(g, self.n)
        return out


def band_turbulence(n: int, r: np.random.Generator, bank: Bank, depth_db, rate, tie: float = 0.5):
    """Independent level drift per band (dB), partly tied to its neighbours so it reads as one body."""
    k = len(bank)
    depth = np.broadcast_to(np.asarray(depth_db, float), (k,))
    rates = np.broadcast_to(np.asarray(rate, float), (k,))
    m = np.stack([drift(n, r, rates[i], ctrl=True) for i in range(k)])
    kern = np.array([tie ** 2, tie, 1.0, tie, tie ** 2])
    pad = np.pad(m, ((2, 2), (0, 0)), mode="reflect")
    m = sum(w * pad[i:i + k] for i, w in enumerate(kern))
    m /= m.std(axis=1, keepdims=True)
    return m * depth[:, None]


def air(n: int, r: np.random.Generator, bank: Bank, level, depth_db, rate, stereo: bool = True,
        width=0.6, tie: float = 0.5) -> np.ndarray:
    """Turbulent air. `level(f)` -> (control samples,) or scalar amplitude for a band centre.

    width 0 = mono, 1 = fully independent channels; may be a function of frequency.
    """
    nc = n_ctrl(n)
    base = np.stack([np.broadcast_to(np.asarray(level(f), float), (nc,)) for f in bank.fc])
    chans = 2 if stereo else 1
    common = _spectrum(n, r)
    shared = band_turbulence(n, r, bank, depth_db, rate, tie)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    w = np.broadcast_to(np.asarray(width(f) if callable(width) else width, float), f.shape)
    wk = np.array([float(width(np.array([fc]))[0]) if callable(width) else float(width) for fc in bank.fc])
    out = []
    for _ in range(chans):
        if stereo:
            side = _spectrum(n, r)
            spec = common * np.sqrt(1.0 - w) + side * np.sqrt(w)
            own = band_turbulence(n, r, bank, depth_db, rate, tie)
            turb = shared * np.sqrt(1.0 - 0.5 * wk)[:, None] + own * np.sqrt(0.5 * wk)[:, None]
        else:
            spec, turb = common, shared
        # keep the mean power of a band at base**2 whatever its depth of modulation
        g = lin(turb)
        g /= np.sqrt(np.mean(g * g, axis=1, keepdims=True))
        out.append(bank.render(spec, base * g))
    y = np.stack(out, axis=1) if stereo else out[0]
    # irfft noise level depends on n; bring white noise at gain 1 to RMS 1
    return y * np.sqrt(n) / np.sqrt(2.0)


# ---------------------------------------------------------------------------------------------
# tones on the ring
# ---------------------------------------------------------------------------------------------

def ring_phase(n: int, freq: np.ndarray | float) -> np.ndarray:
    """Phase (radians) of a frequency curve, nudged so it closes on a whole number of cycles."""
    freq = np.broadcast_to(np.asarray(freq, float), (n,))
    cycles = np.sum(freq) / SR
    fix = (np.round(cycles) - cycles) * SR / n
    ph = np.cumsum(freq + fix) / SR
    return 2.0 * np.pi * (ph - ph[0])


def whistle(n: int, r: np.random.Generator, freq: np.ndarray, spread: float) -> np.ndarray:
    """A narrow band of noise (width ~`spread` Hz) riding on a moving frequency. RMS ~1."""
    a = drift(n, r, spread, 1.0)
    b = drift(n, r, spread, 1.0)
    ph = ring_phase(n, freq)
    return a * np.cos(ph) - b * np.sin(ph)


def noisy_harmonics(n: int, r: np.random.Generator, f0: float, amp, fmax: float, spread0: float,
                    spread: float, carrier: float = 0.6) -> np.ndarray:
    """Harmonic drone whose partials wander, built directly from spectral lines with noise skirts.

    amp(f, h) gives partial levels, `spread0 + spread*h` the skirt width in Hz, `carrier` the share
    of steady tone.
    """
    dur = n / SR
    bins = n // 2 + 1
    x = np.zeros(bins, dtype=complex)
    b0 = max(1, int(round(f0 * dur)))
    h = 1
    while h * b0 / dur < fmax:
        c = h * b0
        a = float(amp(c / dur, h))
        wid = (spread0 + spread * h) * dur
        lo, hi = max(1, int(c - 4 * wid)), min(bins - 1, int(c + 4 * wid) + 1)
        k = np.arange(lo, hi)
        skirt = np.exp(-0.5 * ((k - c) / max(wid, 0.35)) ** 2)
        noise = (r.standard_normal(len(k)) + 1j * r.standard_normal(len(k))) * skirt
        noise /= max(np.sqrt(np.sum(np.abs(noise) ** 2)), 1e-9)
        x[lo:hi] += a * np.sqrt(1.0 - carrier ** 2) * noise
        x[c] += a * carrier * np.exp(2j * np.pi * r.uniform())
        h += 1
    return unit(np.fft.irfft(x, n))


# ---------------------------------------------------------------------------------------------
# grains and modes
# ---------------------------------------------------------------------------------------------

def place(buf: np.ndarray, grain: np.ndarray, at: int, gain=1.0, ring: bool = False) -> None:
    """Add a grain. On a ring it wraps; otherwise it is clipped at the end. gain may be (l, r)."""
    n = buf.shape[0]
    g = grain
    if buf.ndim == 2:
        gl, gr = (gain, gain) if np.isscalar(gain) else gain
        g = np.stack([grain * gl, grain * gr], axis=1) if grain.ndim == 1 else grain * np.array([gl, gr])
    else:
        g = grain * gain
    if ring:
        at %= n
        while len(g) > 0:
            m = min(n - at, len(g))
            buf[at:at + m] += g[:m]
            g = g[m:]
            at = 0
    else:
        if at < 0:
            g = g[-at:]
            at = 0
        m = min(n - at, len(g))
        if m > 0:
            buf[at:at + m] += g[:m]


def pan(p: float) -> tuple[float, float]:
    """Equal-power pan, p in -1..1."""
    a = (np.clip(p, -1, 1) + 1.0) * np.pi / 4.0
    return float(np.cos(a)), float(np.sin(a))


def let_go(x: np.ndarray, share: float = 0.3) -> np.ndarray:
    """Ease the last `share` of a grain down to zero so it never ends on a step."""
    m = max(2, int(len(x) * share))
    x[-m:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(m) + 1) / m)
    return x


def modes(dur: float, freqs, taus, amps, r: np.random.Generator | None = None, attack: float = 0.0,
          glide=None) -> np.ndarray:
    """Sum of decaying partials. `glide` is an optional (n,) frequency multiplier."""
    n = ns(dur)
    t = times(n)
    freqs = np.atleast_1d(np.asarray(freqs, float))
    taus = np.broadcast_to(np.asarray(taus, float), freqs.shape)
    amps = np.broadcast_to(np.asarray(amps, float), freqs.shape)
    out = np.zeros(n)
    phase_t = t if glide is None else np.cumsum(np.broadcast_to(glide, (n,))) / SR
    for f, tau, a in zip(freqs, taus, amps):
        if f >= SR * 0.47:
            continue
        ph = 0.0 if r is None else r.uniform(0, 2 * np.pi)
        out += a * np.exp(-t / tau) * np.sin(2 * np.pi * f * phase_t + ph)
    if attack > 0:
        m = max(2, ns(attack))
        out[:m] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
    return let_go(out)


def burst(dur: float, r: np.random.Generator, lo: float, hi: float, attack: float, tau: float,
          order: int = 2, power: float = 1.0) -> np.ndarray:
    """A puff of band-limited noise: quick rise, exponential fall. Peak about 1."""
    n = ns(dur)
    t = times(n)
    x = r.standard_normal(n + 2048)
    sos = signal.butter(order, [lo, min(hi, SR * 0.47)], "bandpass", fs=SR, output="sos")
    x = signal.sosfilt(sos, x)[2048:]
    x /= max(np.std(x), 1e-9) * 3.0
    env = np.minimum(t / max(attack, 1e-5), 1.0) ** power * np.exp(-np.maximum(t - attack, 0) / tau)
    return let_go(x * env)


def thump(dur: float, f_start: float, f_end: float, sweep_tau: float, tau: float,
          attack: float = 0.002) -> np.ndarray:
    """A falling low sine, the body of an impact."""
    n = ns(dur)
    t = times(n)
    f = f_end + (f_start - f_end) * np.exp(-t / sweep_tau)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / tau)
    m = max(2, ns(attack))
    x[:m] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
    return let_go(x)


def shove(dur: float, r: np.random.Generator, lo: float, hi: float, at: float, before: float, after: float) -> np.ndarray:
    """A swell of low pressure: band-limited noise under a lopsided bell curve peaking at `at` (0..1)."""
    n = ns(dur)
    u = np.arange(n) / n
    x = sos_bp(r.standard_normal(n + SR // 2), lo, hi, 2)[SR // 2:]
    env = np.exp(-((u - at) / np.where(u < at, before, after)) ** 2)
    y = x * env
    return let_go(y / max(np.max(np.abs(y)), 1e-9), 0.15)


def click(r: np.random.Generator, width: float, bright: float) -> np.ndarray:
    """A single short contact: raised-cosine pulse of `width` seconds with a noise edge."""
    m = max(4, ns(width))
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(m) / m)
    return w * (1.0 + bright * r.standard_normal(m))


def grain_times(r: np.random.Generator, dur: float, rate, ring: bool = True) -> np.ndarray:
    """Poisson event times (s). `rate` is a number or a control curve (events per second)."""
    if np.isscalar(rate):
        count = r.poisson(rate * dur)
        return np.sort(r.uniform(0, dur, count))
    curve = np.maximum(np.asarray(rate, float), 0.0)
    count = r.poisson(curve.mean() * dur)
    cdf = np.concatenate([[0.0], np.cumsum(curve)])
    cdf /= cdf[-1]
    return np.sort(np.interp(r.uniform(0, 1, count), cdf, np.linspace(0, dur, len(cdf))))


# ---------------------------------------------------------------------------------------------
# delays, space, dirt
# ---------------------------------------------------------------------------------------------

def tap(x: np.ndarray, delay: np.ndarray | float, ring: bool = True) -> np.ndarray:
    """Read x `delay` samples ago with cubic interpolation; delay may move."""
    n = len(x)
    pos = np.arange(n) - delay
    i = np.floor(pos).astype(np.int64)
    fr = pos - i
    if ring:
        p = [x[(i + k) % n] for k in (-1, 0, 1, 2)]
    else:
        z = np.concatenate([np.zeros(4), x, np.zeros(4)])
        p = [z[np.clip(i + k + 4, 0, n + 7)] for k in (-1, 0, 1, 2)]
    a = -0.5 * p[0] + 1.5 * p[1] - 1.5 * p[2] + 0.5 * p[3]
    b = p[0] - 2.5 * p[1] + 2.0 * p[2] - 0.5 * p[3]
    c = -0.5 * p[0] + 0.5 * p[2]
    return ((a * fr + b) * fr + c) * fr + p[1]


def space(r: np.random.Generator, dur: float, rt_low: float, rt_high: float, predelay: float = 0.0,
          early: int = 0, early_span: float = 0.05, stereo: bool = True, bright: float = 6000.0,
          density_rise: float = 0.0) -> np.ndarray:
    """Impulse response of a place: scattered early reflections, then a diffuse tail that dulls."""
    n = ns(dur)
    t = times(n)
    chans = 2 if stereo else 1
    out = np.zeros((n, chans))
    edges = [30, 250, 800, 2000, 5000, 12000]
    for c in range(chans):
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            u = i / (len(edges) - 2)
            rt = rt_low * (rt_high / rt_low) ** u
            sos = signal.butter(2, [lo, hi], "bandpass", fs=SR, output="sos")
            x = signal.sosfilt(sos, r.standard_normal(n))
            out[:, c] += x * np.exp(-6.908 * t / rt) * lp_mag(np.array([np.sqrt(lo * hi)]), bright, 1)[0]
        if density_rise > 0:
            out[:, c] *= 1.0 - np.exp(-t / density_rise)
    # unit gain through the middle of the spectrum, so "wet 0.3" means the same for noise and for tones
    h = np.abs(np.fft.rfft(out, axis=0))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    out /= np.sqrt(np.mean(h[(f > 150) & (f < 3000)] ** 2, axis=0, keepdims=True))
    pre = ns(predelay)
    ir = np.zeros((n + pre, chans))
    ir[pre:] = out
    if early > 0:
        for c in range(chans):
            at = np.sort(r.uniform(0.003, early_span, early))
            for a in at:
                m = ns(0.0012)
                w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(m) / m)
                w /= np.sum(w)
                i = ns(a)
                if i + m < len(ir):
                    ir[i:i + m, c] += w * r.choice([-1, 1]) * 0.45 * np.exp(-a / early_span)
    return ir if stereo else ir[:, 0]


def convolve_ring(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Convolution whose tail wraps round to the start. Mono x with stereo ir gives stereo."""
    n = x.shape[0]
    reps = int(np.ceil(ir.shape[0] / n))
    pad = np.zeros((reps * n,) + ir.shape[1:])
    pad[:ir.shape[0]] = ir
    wrapped = pad.reshape((reps, n) + ir.shape[1:]).sum(axis=0)
    fx, fi = np.fft.rfft(x, axis=0), np.fft.rfft(wrapped, axis=0)
    if x.ndim == 1 and ir.ndim == 2:
        fx = fx[:, None]
    if x.ndim == 2 and ir.ndim == 1:
        fi = fi[:, None]
    return np.fft.irfft(fx * fi, n, axis=0)


def convolve(x: np.ndarray, ir: np.ndarray, length: int | None = None) -> np.ndarray:
    """Plain convolution for one-shots, cut to `length` samples."""
    if x.ndim == 1 and ir.ndim == 2:
        y = np.stack([signal.fftconvolve(x, ir[:, c]) for c in range(ir.shape[1])], axis=1)
    elif x.ndim == 2 and ir.ndim == 1:
        y = np.stack([signal.fftconvolve(x[:, c], ir) for c in range(x.shape[1])], axis=1)
    elif x.ndim == 2:
        y = np.stack([signal.fftconvolve(x[:, c], ir[:, c]) for c in range(x.shape[1])], axis=1)
    else:
        y = signal.fftconvolve(x, ir)
    return y if length is None else fit(y, length)


def fit(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[0] >= n:
        return x[:n].copy()
    pad = np.zeros((n - x.shape[0],) + x.shape[1:])
    return np.concatenate([x, pad])


def saturate(x: np.ndarray, drive: float, ring: bool = False, bias: float = 0.0) -> np.ndarray:
    """Warm clipping at 4x rate. Adds the harmonics that let low sounds read on a phone speaker."""
    n = x.shape[0]
    pk = max(np.max(np.abs(x)), 1e-9)
    y = x / pk
    if ring:
        up = signal.resample(y, 4 * n, axis=0)
    else:
        up = signal.resample_poly(np.concatenate([y, np.zeros((256,) + y.shape[1:])]), 4, 1, axis=0)
    up = np.tanh(drive * (up + bias)) - np.tanh(drive * bias)
    up /= np.tanh(drive)
    if ring:
        out = signal.resample(up, n, axis=0)
    else:
        out = signal.resample_poly(up, 1, 4, axis=0)[:n]
    return out * pk


def sos_bp(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x, axis=0)


def sos_lp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "lowpass", fs=SR, output="sos"), x, axis=0)


def sos_hp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "highpass", fs=SR, output="sos"), x, axis=0)


# ---------------------------------------------------------------------------------------------
# swept air for one-shots
# ---------------------------------------------------------------------------------------------

def swept_air(dur: float, r: np.random.Generator, centre, width_oct, env, floor: float = 0.0,
              grit_db: float = 3.0, grit_rate: float = 18.0) -> np.ndarray:
    """Noise whose pass-band follows centre(u) with half-width width_oct(u) and level env(u), u=0..1.

    `floor` leaves a share of unswept broadband air underneath.
    """
    n = ns(dur)
    pad = ns(0.08)
    m = n + 2 * pad
    m += m % 2
    bank = Bank(m, 40.0, 16500.0, 4.0)
    nc = n_ctrl(m)
    u = np.clip((np.arange(nc) * m / nc - pad) / n, 0.0, 1.0)
    c = np.asarray(centre(u), float) * np.ones(nc)
    w = np.asarray(width_oct(u) if callable(width_oct) else width_oct, float) * np.ones(nc)
    turb = band_turbulence(m, r, bank, grit_db, grit_rate)
    gains = np.zeros((len(bank), nc))
    for i, fc in enumerate(bank.fc):
        d = np.log2(fc / c) / w
        gains[i] = (np.exp(-0.6931 * d * d) + floor) * lin(turb[i]) * (300.0 / max(fc, 300.0)) ** 0.25
    y = bank.render(_spectrum(m, r), gains)[pad:pad + n]
    y /= max(np.max(np.abs(y)), 1e-9)
    e = env(np.arange(n) / n)
    return y * e


def pass_curve(u: np.ndarray, at: float, before: float, after: float, power: float = 1.0) -> np.ndarray:
    """Loudness of something going by: 1 at closest approach, falling with distance either side."""
    s = np.where(u < at, before, after)
    return 1.0 / (1.0 + ((u - at) / s) ** 2) ** power


# ---------------------------------------------------------------------------------------------
# levels
# ---------------------------------------------------------------------------------------------

def _k_weight_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770 pre-filter (shelf, then low cut) for any sample rate."""
    k, q = np.tan(np.pi * 1681.974450955533 / sr), 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    k, q = np.tan(np.pi * 38.13547087602444 / sr), 0.5003270373238773
    a0 = 1.0 + k / q + k * k
    low = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.array([shelf, low])


def loudness(x: np.ndarray, sr: int = SR, ring: bool = False) -> float:
    """Gated programme loudness in LUFS. Material shorter than one gate block is measured whole."""
    y = x[:, None] if x.ndim == 1 else x
    if ring:
        lead = min(y.shape[0], sr)
        k = signal.sosfilt(_k_weight_sos(sr), np.concatenate([y[-lead:], y]), axis=0)[lead:]
    else:
        k = signal.sosfilt(_k_weight_sos(sr), y, axis=0)
    p = np.sum(k ** 2, axis=1)
    block = int(0.4 * sr)
    if len(p) < block:
        return float(-0.691 + 10 * np.log10(max(np.mean(p), 1e-12)))
    hop = block // 4
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, len(p) - block + 1, hop)
    z = (c[starts + block] - c[starts]) / block
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    keep = lk > -70.0
    if not keep.any():
        return -99.0
    gate = -0.691 + 10 * np.log10(np.mean(z[keep])) - 10.0
    keep &= lk > gate
    return float(-0.691 + 10 * np.log10(np.mean(z[keep])))


def true_peak(x: np.ndarray, ring: bool = False) -> float:
    """Peak in dBFS measured at 4x rate."""
    y = x[:, None] if x.ndim == 1 else x
    if ring:
        e = min(64, y.shape[0])
        y = np.concatenate([y[-e:], y, y[:e]])
    up = signal.resample_poly(y, 4, 1, axis=0)
    return float(to_db(max(np.max(np.abs(up)), np.max(np.abs(y)))))


def limit(x: np.ndarray, ceiling_db: float, ring: bool = False, hold: float = 0.004) -> np.ndarray:
    """Look-ahead peak limiter: turns the level down smoothly around peaks, never folds them."""
    c = lin(ceiling_db)
    pk = np.abs(x) if x.ndim == 1 else np.max(np.abs(x), axis=1)
    if pk.max() <= c:
        return x
    need = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    w = max(3, ns(hold)) | 1
    mode = "wrap" if ring else "nearest"
    from scipy.ndimage import convolve1d, minimum_filter1d
    g = minimum_filter1d(need, 2 * w + 1, mode=mode)
    k = np.hanning(2 * w + 3)[1:-1]
    g = convolve1d(g, k / k.sum(), mode=mode)
    return x * (g if x.ndim == 1 else g[:, None])


def edges(x: np.ndarray, fade_in: float = 0.002, fade_out: float = 0.005) -> np.ndarray:
    """Raised-cosine fades so a one-shot starts and ends on silence."""
    y = x.copy()
    a, b = max(2, ns(fade_in)), max(2, ns(fade_out))
    up = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    dn = 0.5 + 0.5 * np.cos(np.pi * (np.arange(b) + 1) / b)
    if y.ndim == 2:
        up, dn = up[:, None], dn[:, None]
    y[:a] *= up
    y[-b:] *= dn
    return y


def undc(x: np.ndarray, ring: bool = False, fc: float = 18.0) -> np.ndarray:
    """Remove DC and sub-sonic drift that only eats headroom."""
    if ring:
        return ring_filter(x, lambda f: hp_mag(f, fc, 3))
    n = x.shape[0]
    p = ns(0.25)
    pad = np.zeros((p,) + x.shape[1:])
    y = ring_filter(np.concatenate([pad, x, pad]), lambda f: hp_mag(f, fc, 2))
    return y[p:p + n]
