"""Speech helpers: local Kokoro voices, pitch tracking, phone alignment and take measurements.

Kokoro (82M, runs offline) is read from $KOKORO_DIR, default /opt/dl, files `kokoro.onnx` and
`voices.bin`. A voice is described by two blends: `timbre` drives the first half of the style vector
(how the voice sounds), `prosody` the second half (how it moves).
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from scipy import signal

KSR = 24000
KOKORO_DIR = os.environ.get("KOKORO_DIR", "/opt/dl")

# Kokoro is trained on single letters for the English diphthongs
_DIPHTHONGS = (("eɪ", "A"), ("aɪ", "I"), ("oʊ", "O"), ("əʊ", "Q"), ("aʊ", "W"), ("ɔɪ", "Y"),
               ("dʒ", "ʤ"), ("tʃ", "ʧ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"))


@lru_cache(maxsize=1)
def engine():
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    model = os.environ.get("KOKORO_MODEL", os.path.join(KOKORO_DIR, "kokoro.onnx"))
    sess = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(sess, os.path.join(KOKORO_DIR, "voices.bin"))


def available() -> bool:
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(os.path.join(KOKORO_DIR, "kokoro.onnx"))


def _blend(spec) -> np.ndarray:
    voices = engine().voices
    if isinstance(spec, str):
        return voices[spec]
    total = sum(spec.values())
    return sum(voices[k] * (w / total) for k, w in spec.items())


def style(timbre, prosody=None, row: int | None = None) -> np.ndarray:
    v = _blend(timbre).copy()
    if prosody is not None:
        v[:, :, 128:] = _blend(prosody)[:, :, 128:]
    if row is not None:
        v = np.repeat(v[row:row + 1], v.shape[0], axis=0)
    return v.astype(np.float32)


def phonemes(text: str, lang: str = "en-us") -> str:
    p = engine().tokenizer.phonemize(text, lang)
    for a, b in _DIPHTHONGS:
        p = p.replace(a, b)
    return p.replace("ː", "")


def say(text: str, timbre, prosody=None, speed: float = 1.0, lang: str = "en-us", row: int | None = None,
        is_phonemes: bool = False, trim: bool = True, timed: bool = False):
    """Speak at 24 kHz. Text goes through the phonemizer unless `is_phonemes`."""
    k = engine()
    ph = text if is_phonemes else phonemes(text, lang)
    a, _, tm = k.create_timed(ph, style(timbre, prosody, row), speed=speed, is_phonemes=True, trim=trim)
    a = np.asarray(a, dtype=np.float64)
    return (a, tm) if timed else a


# ---------------------------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------------------------

def level_track(x: np.ndarray, sr: int, hop: float = 0.005, win: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """Short-time level in dB (hop, centred windows) of the signal above 70 Hz."""
    y = signal.sosfiltfilt(signal.butter(2, 70, "highpass", fs=sr, output="sos"), x)
    h, w = int(hop * sr), int(win * sr) | 1
    p = signal.fftconvolve(y ** 2, np.hanning(w + 2)[1:-1] / np.hanning(w + 2).sum(), mode="same")
    at = np.arange(0, len(x), h)
    return at / sr, 10 * np.log10(np.maximum(p[at], 1e-12))


def bounds(x: np.ndarray, sr: int, drop: float = 38.0) -> tuple[float, float]:
    """Start and end (s) of audible speech: within `drop` dB of the loudest moment."""
    t, l = level_track(x, sr)
    idx = np.flatnonzero(l > l.max() - drop)
    return float(t[idx[0]]), float(t[idx[-1]] + 0.005)


def pitch(x: np.ndarray, sr: int, lo: float = 60.0, hi: float = 260.0, hop: float = 0.005):
    """f0 by normalised autocorrelation with a Viterbi path. Returns (t, f0 with NaN unvoiced, strength)."""
    dsr = 8000
    y = signal.resample_poly(x, dsr, sr) if sr % dsr else signal.resample_poly(x, 1, sr // dsr)
    y = signal.sosfiltfilt(signal.butter(3, [50, 1000], "bandpass", fs=dsr, output="sos"), y)
    win = int(0.040 * dsr)
    l0, l1 = int(dsr / hi), int(dsr / lo) + 1
    h = int(hop * dsr)
    pad = np.concatenate([np.zeros(win), y, np.zeros(win + l1 + 2)])
    starts = np.arange(0, len(y), h) + win - (win + l1) // 2
    idx = starts[:, None] + np.arange(win + l1)[None, :]
    fr = pad[np.clip(idx, 0, len(pad) - 1)]
    a = fr[:, :win]
    a = a - a.mean(axis=1, keepdims=True)
    e0 = np.sum(a * a, axis=1)
    lags = np.arange(l0, l1)
    ncc = np.zeros((len(fr), len(lags)))
    for j, lag in enumerate(lags):
        b = fr[:, lag:lag + win]
        b = b - b.mean(axis=1, keepdims=True)
        ncc[:, j] = np.sum(a * b, axis=1) / np.sqrt(e0 * np.sum(b * b, axis=1) + 1e-9)
    lvl = 10 * np.log10(e0 / win + 1e-12)
    cost = -(ncc - 0.02 * np.log2(lags / lags[0])[None, :])
    logl = np.log2(lags)
    trans = 1.6 * np.abs(logl[:, None] - logl[None, :])
    d = cost[0].copy()
    back = np.zeros(ncc.shape, dtype=np.int32)
    for i in range(1, len(fr)):
        tot = d[None, :] + trans
        back[i] = np.argmin(tot, axis=1)
        d = tot[np.arange(len(lags)), back[i]] + cost[i]
    path = np.zeros(len(fr), dtype=np.int32)
    path[-1] = int(np.argmin(d))
    for i in range(len(fr) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    f0 = np.zeros(len(fr))
    st = ncc[np.arange(len(fr)), path]
    for i, j in enumerate(path):
        shift = 0.0
        if 0 < j < len(lags) - 1:
            u, v, w = ncc[i, j - 1], ncc[i, j], ncc[i, j + 1]
            den = u - 2 * v + w
            shift = 0.5 * (u - w) / den if abs(den) > 1e-9 else 0.0
        f0[i] = dsr / (lags[j] + np.clip(shift, -1, 1))
    voiced = (st > 0.55) & (lvl > lvl.max() - 38)
    f0[~voiced] = np.nan
    return np.arange(len(fr)) * hop, f0, st


# ---------------------------------------------------------------------------------------------
# phone alignment
# ---------------------------------------------------------------------------------------------

def to16k(x: np.ndarray, sr: int) -> bytes:
    y = signal.resample_poly(x, 160, sr // 100) if sr % 100 == 0 else x
    y = y / max(np.max(np.abs(y)), 1e-9) * 0.7
    return (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()


def align(x: np.ndarray, sr: int, text: str):
    """Forced alignment with pocketsphinx. Returns [(word, start, end, [(phone, start, end), ...])] or None."""
    try:
        from pocketsphinx import Decoder
    except ImportError:
        return None
    words = "".join(c for c in text.lower() if c.isalpha() or c in "' ").strip()
    d = Decoder(samprate=16000, bestpath=False, loglevel="FATAL", beam=1e-80, wbeam=1e-60, pbeam=1e-80)
    lead = np.zeros(int(0.15 * sr))
    pcm = to16k(np.concatenate([lead, x, lead]), sr)
    d.set_align_text(words)
    d.start_utt()
    d.process_raw(pcm, full_utt=True)
    d.end_utt()
    if d.hyp() is None:
        return None
    d.set_alignment()
    d.start_utt()
    d.process_raw(pcm, full_utt=True)
    d.end_utt()
    out = []
    for w in d.get_alignment():
        s, e = w.start / 100 - 0.15, (w.start + w.duration) / 100 - 0.15
        ph = [(p.name, p.start / 100 - 0.15, (p.start + p.duration) / 100 - 0.15) for p in w]
        out.append((w.name, s, e, ph))
    return out


def recognise(x: np.ndarray, sr: int) -> tuple[str, float]:
    """Open-vocabulary decode, used as an intelligibility check."""
    from pocketsphinx import Decoder
    d = Decoder(samprate=16000, loglevel="FATAL")
    lead = np.zeros(int(0.2 * sr))
    d.start_utt()
    d.process_raw(to16k(np.concatenate([lead, x, lead]), sr), full_utt=True)
    d.end_utt()
    h = d.hyp()
    if h is None:
        return "", 0.0
    return h.hypstr, float(d.get_logmath().exp(h.prob))
