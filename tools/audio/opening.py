"""The one line the hero says: "Let's see what today brings."

The take was picked from 669 rendered candidates (12 voices and 14 blends, four phrasings, several tempi
and style rows). Every candidate was measured for pitch contour, voice quality, sibilance, clicks, length and
a free speech-recogniser decode. This one won because:

* the pitch falls in one unhurried line, 150 Hz on "see" to 73 Hz at the end, with a small lift on
  "brings" (about two semitones above "today") that keeps it curious and stops it sounding flat;
* "-ings" stays voiced to the end and only 12 dB under the loudest vowel. The calmer-sounding takes let
  it sink to -19 dB and half unvoiced, and it would vanish under wind on a phone speaker;
* it decodes word for word, and its only sharp transient is the lip release of the /b/.

The voice is a blend: even parts am_onyx and bm_george for the sound, bm_daniel softened by both for the
way it moves, rendered 5 % larger (pitch and formants together) for warmth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import dsp as d
import speech
import voice

TEXT = "Let's see what today brings."
TAKE = {
    "phonemes": "lˈɛts sˈi wʌt tədˈA bɹˈɪŋz.",
    "timbre": {"am_onyx": 0.5, "bm_george": 0.5},
    "prosody": {"bm_daniel": 0.5, "am_onyx": 0.25, "bm_george": 0.25},
    "row": 45,
    "speed": 1.1869275,
    "size": 0.95,             # below 1 = bigger speaker: lower pitch and formants together
}
LEAD, TAIL = 0.020, 0.230     # silence before the first phone, room after the last


def dry() -> np.ndarray:
    x = speech.say(TAKE["phonemes"], TAKE["timbre"], TAKE["prosody"], speed=TAKE["speed"], row=TAKE["row"], is_phonemes=True, trim=False)
    return voice.to_rate(x, TAKE["size"])


def master() -> np.ndarray:
    x = dry()
    a, b = speech.bounds(x, d.SR)
    i, j = d.ns(a - LEAD), d.ns(b + TAIL)
    x = d.fit(np.concatenate([np.zeros(max(0, -i)), x[max(0, i):]]), j - i)
    hold = np.interp(np.arange(len(x)) / d.SR, [0, LEAD * 0.5, LEAD, LEAD + b - a + 0.015, LEAD + b - a + 0.05], [0, 0, 1, 1, 0])
    x = x * hold

    def eq(f):
        return (d.hp_mag(f, 68, 2) * d.bump_mag(f, 185, 0.85, 2.4) * d.bump_mag(f, 520, 0.6, -1.4)
                * d.bump_mag(f, 2900, 0.8, 1.6) * d.bump_mag(f, 7600, 0.5, -1.0))

    pad = d.ns(0.2)
    x = d.ring_filter(np.concatenate([np.zeros(pad), x, np.zeros(pad)]), eq)[pad:-pad]
    # ride the level by hand, slowly: the last word comes up, the first vowel comes down, nothing pumps
    t, lv = speech.level_track(x, d.SR, win=0.09)
    top = np.percentile(lv, 95)
    want = np.clip(-0.34 * (lv - (top - 5)), -2.2, 4.0) * d.smoothstep((lv - (top - 34)) / 14)
    k = np.hanning(19)
    ride = np.convolve(np.pad(want, 9, mode="edge"), k / k.sum(), "valid")
    x = x * d.lin(np.interp(np.arange(len(x)) / d.SR, t, ride))
    # a small stone room, well behind him
    ir = d.space(d.rng("opening room"), 0.45, 0.42, 0.24, predelay=0.009, early=9, early_span=0.032, stereo=False, bright=3800)
    x = x + 0.115 * d.convolve(x, ir, len(x))
    return d.edges(d.undc(x), 0.004, 0.090)


# ---------------------------------------------------------------------------------------------
# lips
# ---------------------------------------------------------------------------------------------

def _flux(x: np.ndarray, hop: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """Rate of spectral change. Peaks where one phone turns into the next."""
    size, h = 512, d.ns(hop)
    y = np.concatenate([np.zeros(size), x, np.zeros(size)])
    at = np.arange(0, len(x), h)
    fr = y[at[:, None] + np.arange(size)[None, :] + size // 2] * np.hanning(size)
    f = np.fft.rfftfreq(size, 1 / d.SR)
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    cuts = np.geomspace(120, 10500, 19)
    lv = 10 * np.log10(np.stack([p[:, (f >= a) & (f < max(b, a + 90))].sum(axis=1) for a, b in zip(cuts[:-1], cuts[1:])], axis=1) + 1e-7)
    w = 5
    ahead = np.stack([lv[np.clip(np.arange(len(lv)) + k, 0, len(lv) - 1)] for k in range(1, w + 1)]).mean(axis=0)
    back = np.stack([lv[np.clip(np.arange(len(lv)) - k, 0, len(lv) - 1)] for k in range(1, w + 1)]).mean(axis=0)
    return at / d.SR, np.sqrt(np.mean((ahead - back) ** 2, axis=1))


def _half_way(x: np.ndarray, start: float, end: float) -> float:
    """Where the 1-3 kHz band climbs through the middle of its range between two times."""
    t, lv = speech.level_track(d.sos_bp(np.concatenate([x, np.zeros(400)]), 1000, 3000, 2), d.SR, hop=0.002, win=0.020)
    k = np.flatnonzero((t >= start) & (t <= end))
    low = k[np.argmin(lv[k])]
    high = low + int(np.argmax(lv[low:k[-1] + 1]))
    mid = (lv[low] + lv[high]) / 2
    return float(t[low + int(np.argmax(lv[low:high + 1] >= mid))])


def phones(x: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Forced alignment, then each border moved to the nearest real change in the spectrum."""
    al = speech.align(x, d.SR, TEXT)
    if al is None:
        raise RuntimeError("pocketsphinx is needed for lip timing: pip install -r tools/audio/requirements.txt")
    seq = [[{"UW": "AH"}.get(p, p), s, e, wi] for wi, (w, _, _, ph) in enumerate(q for q in al if q[0] not in ("<s>", "</s>", "<sil>", "(NULL)")) for p, s, e in ph if p != "SIL"]
    a, b = speech.bounds(x, d.SR, 36.0)
    t, fx = _flux(x)
    border = [q[1] for q in seq] + [seq[-1][2]]
    border[0], border[-1] = a, min(b, border[-1] + 0.05)
    names = [q[0] for q in seq]
    for i in range(1, len(seq)):
        if names[i] == names[i - 1]:
            continue                                       # a held consonant has no border inside it
        if names[i - 1] == "W":                            # a glide has no edge: the vowel starts half way up its rise
            border[i] = _half_way(x, border[i - 1], border[i + 1])
            continue
        # a stop's release is a sharper landmark than anything around it, so look further for one
        reach, pull = (0.036, 0.024) if names[i - 1] in "TDB" else (0.024, 0.014)
        w = np.abs(t - border[i]) <= reach
        border[i] = float(t[w][np.argmax(fx[w] * np.exp(-0.5 * ((t[w] - border[i]) / pull) ** 2))])
    for i in range(1, len(border)):
        border[i] = max(border[i], border[i - 1] + 0.012)
    out = [{"p": n, "t": round(s, 3), "d": round(e - s, 3)} for n, s, e in zip(names, border[:-1], border[1:])]
    words = []
    for wi, w in enumerate(TEXT.rstrip(".").split()):
        mine = [o for o, q in zip(out, seq) if q[3] == wi]
        words.append({"w": w, "t": mine[0]["t"], "d": round(mine[-1]["t"] + mine[-1]["d"] - mine[0]["t"], 3)})
    return out, words


# phone -> (mouth shape, weight, how early the lips get there in seconds)
_SHAPE = {
    "L": ("l", 0.70, 0.015), "EH": ("eh", 0.80, 0.010), "T": ("s", 0.50, 0.010), "S": ("s", 0.75, 0.015), "IY": ("ee", 0.85, 0.010),
    "W": ("wq", 0.90, 0.035), "AH": ("aa", 0.50, 0.010), "D": ("s", 0.45, 0.010), "B": ("mbp", 1.00, 0.020), "R": ("r", 0.70, 0.025),
    "IH": ("ih", 0.75, 0.010), "NG": ("kg", 0.50, 0.010), "Z": ("s", 0.65, 0.015),
}


def visemes(ph: list[dict], duration: float) -> list[dict]:
    keys = []                                              # [start, shape, weight]
    for i, p in enumerate(ph):
        shape, weight, early = _SHAPE[p["p"]]
        t = p["t"] - early
        if p["p"] == "AH" and ph[i - 1]["p"] == "T":       # the hurried vowel in "to-day"
            shape, weight = "ih", 0.35
        if p["p"] == "EY":
            raise AssertionError("EY is split below")
        keys.append([t, shape, weight])
    keys.append([ph[-1]["t"] + ph[-1]["d"] - 0.02, "rest", 1.0])
    out = [{"t": 0.0, "v": "rest", "w": 1.0}]
    for t, v, w in keys:
        t = max(t, 0.0)
        if v == out[-1]["v"]:
            out[-1]["w"] = max(out[-1]["w"], w)            # one closure, held
            continue
        if t <= out[-1]["t"] + 0.008:
            t = out[-1]["t"] + 0.008
        out.append({"t": t, "v": v, "w": w})
    for a, b in zip(out, out[1:] + [{"t": duration}]):
        a["d"] = b["t"] - a["t"]
    return [{"t": round(q["t"], 3), "d": round(q["d"], 3), "v": q["v"], "w": round(q["w"], 2)} for q in out]


_SHAPE["EY"] = ("eh", 0.75, 0.010)
_GLIDE = ("ee", 0.60, 0.52)                                # "day" closes towards ee after this share of the vowel


def _split_glide(ph: list[dict]) -> list[dict]:
    out = []
    for p in ph:
        if p["p"] == "EY":
            cut = p["d"] * _GLIDE[2]
            out += [{"p": "EY1", "t": p["t"], "d": cut}, {"p": "EY2", "t": p["t"] + cut, "d": p["d"] - cut}]
        else:
            out.append(p)
    return out


_SHAPE["EY1"], _SHAPE["EY2"] = _SHAPE["EY"], (_GLIDE[0], _GLIDE[1], 0.0)


def envelope(x: np.ndarray, hz: int = 60) -> list[float]:
    """Loudness of the voice at screen rate, 0..1, for jaw, chest and throat."""
    n = int(round(len(x) / d.SR * hz))
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    at = (np.arange(n) + 0.5) / hz * d.SR
    half = 0.6 * d.SR / hz
    lo, hi = np.clip(at - half, 0, len(x)).astype(int), np.clip(at + half, 0, len(x)).astype(int)
    e = np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1))
    return [round(float(v), 3) for v in np.clip(e / e.max(), 0, 1)]


def write_json(path: Path, x: np.ndarray) -> None:
    ph, words = phones(x)
    dur = len(x) / d.SR
    doc = {
        "text": TEXT, "duration": round(dur, 4),
        "speech_start": ph[0]["t"], "speech_end": round(ph[-1]["t"] + ph[-1]["d"], 3),
        "words": words, "phones": ph, "visemes": visemes(_split_glide(ph), dur),
        "envelope_hz": 60, "envelope": envelope(x),
    }
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
