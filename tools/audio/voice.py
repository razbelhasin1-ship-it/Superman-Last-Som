"""Everyone who speaks in Carillon.

Spoken by the local Kokoro model, then given a place to be: a street corner, a radio on a sill, a
loudspeaker on a quay, a carriage. All lines were written for this game. They are small talk on
purpose. Listen is for overhearing a city that is getting on fine.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

import bells
import dsp as d
import speech

# names the phonemizer would guess at
SAY = {
    "Windhover": "wˈɪndhˌʌvəɹ", "Carillon": "kˈæɹəlˌɑn", "Bellmead": "bˈɛlmˌid", "Sorrel": "sˈɔɹəl",
    "Saltmarket": "sˈɔltmˌɑɹkɪt", "Tannery": "tˈænəɹi",
}
SAY_GB = {"Windhover": "wˈɪndhˌɒvə", "Carillon": "kəɹˈɪljən", "Bellmead": "bˈɛlmˌid", "Sorrel": "sˈɒɹəl",
          "Saltmarket": "sˈɔːltmˌɑːkɪt", "Tannery": "tˈanəɹi"}

# file -> [(voice, speed, line, pause after, pitch), ...]
TALK = {
    "talk_01": [("bf_emma", 1.02, "Morning! Did the tomatoes survive the wind?", 0.22, 1.0), ("am_michael", 1.05, "Every last one.", 0, 1.0)],
    "talk_02": [("am_adam", 1.08, "Left a bit. Bit more. There, that's her.", 0.25, 0.97), ("bm_lewis", 1.05, "Right. Tea, then?", 0, 1.0)],
    "talk_03": [("af_bella", 1.08, "Did you follow the lecture?", 0.20, 1.0), ("am_puck", 1.05, "I followed the biscuits.", 0, 1.0)],
    "talk_04": [("bm_fable", 1.02, "Rye's just out. Careful, it's still singing.", 0, 0.98)],
    "talk_05": [("af_sky", 1.00, "Do the bells ever go to sleep?", 0.28, 1.19), ("af_heart", 1.00, "Only when you do.", 0, 1.0)],
    "talk_06": [("bf_isabella", 0.98, "Oh, listen. You can feel the big one in your ribs.", 0, 1.0)],
    "talk_07": [("am_eric", 1.10, "If we run, we'll make the eight forty.", 0.16, 1.0), ("bf_alice", 1.06, "If we walk, we'll make coffee.", 0, 1.0)],
    "talk_08": [("am_santa", 1.06, "Forty years on this bench. Never the same light twice.", 0, 1.0)],
    "talk_09": [("af_kore", 1.05, "Take the yellow ones. They last all week, and they never sulk.", 0, 1.0)],
    "talk_10": [("am_liam", 1.02, "He's up there again. Just hanging in the wind.", 0.24, 1.0), ("bf_lily", 1.00, "Good morning for it.", 0, 1.0)],
    "talk_11": [("af_aoede", 1.06, "Two coffees, one with far too much sugar. That'll be yours.", 0, 1.0)],
    "talk_12": [("bm_daniel", 1.05, "I've had half a tune in my head since breakfast. I want the other half.", 0, 1.0)],
    "talk_13": [("af_sarah", 1.05, "Mind the cobbles past the corner. They've just been washed.", 0, 1.0)],
    "talk_14": [("af_nova", 1.05, "Can you see the lighthouse from up here?", 0.18, 1.0), ("am_echo", 1.05, "On a clear day, it waves.", 0, 1.0)],
}
RADIO = {
    "radio_01": [("bf_emma", 1.05, "This is Wavelength House. A bright morning in Carillon, with a light wind off the Sound.", 0, 1.0)],
    "radio_02": [("bf_emma", 1.10, "Trains are on time, ferries are early, and the rest of us are about as usual.", 0, 1.0)],
    "radio_03": [("bf_emma", 1.05, "That was for the early shift. Next, something slow to go with your coffee.", 0, 1.0)],
}
FERRY = {
    "ferry_01": [("am_eric", 1.02, "Now boarding at slip two, for Sorrel Island. Mind the step, and mind the gulls.", 0, 0.98)],
    "ferry_02": [("af_kore", 1.05, "The Saltmarket ferry is ready when you are. Keep to the right of the gangway.", 0, 1.0)],
}
TRAIN = {
    "train_01": [("af_heart", 0.98, "Next stop, Bellmead. The Carillon.", 0, 1.0)],
    "train_02": [("af_heart", 1.00, "Next stop, Gull Harbor. Change here for the ferries.", 0, 1.0)],
    "train_03": [("af_heart", 1.00, "Next stop, Tannery Side. Let people off first, please.", 0, 1.0)],
}
HAIL = {
    "hail_01": [("am_puck", 1.02, "Morning, Windhover!", 0, 1.0)],
    "hail_02": [("bf_isabella", 1.02, "Lovely wind for it today!", 0, 1.0)],
    "hail_03": [("af_sky", 1.02, "Hey! Say hello to the gulls for me!", 0, 1.17)],
    "hail_04": [("am_adam", 1.05, "Mind the washing lines!", 0, 1.0)],
    "hail_05": [("af_bella", 1.02, "Windhover! Nice to see you down here!", 0, 1.0)],
    "hail_06": [("am_santa", 1.05, "Good morning, neighbour. Fine day for it.", 0, 1.0)],
}
LINES = {**TALK, **RADIO, **FERRY, **TRAIN, **HAIL}


def _phon(text: str, gb: bool) -> str:
    """Phonemes for a line, with the city's own names pinned."""
    table = SAY_GB if gb else SAY
    lang = "en-gb" if gb else "en-us"
    out, rest = "", text
    while rest:
        hits = [(rest.find(w), w) for w in table if w in rest]
        if not hits:
            out += speech.phonemes(rest, lang)
            break
        at, w = min(hits)
        if at > 0:
            out += speech.phonemes(rest[:at], lang).rstrip() + " "
        out += table[w]
        rest = rest[at + len(w):]
        if rest[:1] in ".,!?":
            out += rest[0]
            rest = rest[1:]
        rest = rest.lstrip()
        if rest:
            out += " "
    return " ".join(out.split())


def to_rate(x: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """24 kHz speech to the working rate; factor > 1 also raises pitch and shrinks the mouth (children)."""
    n = int(round(len(x) * d.SR / speech.KSR / factor))
    pad = 2048
    y = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    m = int(round(len(y) * d.SR / speech.KSR / factor))
    z = signal.resample(y, m)
    a = int(round(pad * d.SR / speech.KSR / factor))
    return z[a:a + n]


def _trim(x: np.ndarray) -> np.ndarray:
    a, b = speech.bounds(x, speech.KSR, 42.0)
    i, j = max(0, int((a - 0.03) * speech.KSR)), min(len(x), int((b + 0.06) * speech.KSR))
    y = x[i:j].copy()
    m = int(0.012 * speech.KSR)
    y[:m] *= np.linspace(0, 1, m)
    y[-m:] *= np.linspace(1, 0, m)
    return y


@lru_cache(maxsize=None)
def spoken(name: str):
    """Dry line at the working rate plus cues [(start, length, text)]."""
    parts, cues, at = [], [], 0.0
    for who, speed, text, pause, pitch in LINES[name]:
        x = speech.say(_phon(text, who[0] == "b"), who, speed=speed / pitch, is_phonemes=True)
        y = to_rate(_trim(x), pitch)
        y /= max(d.lin(d.loudness(y) + 20), 1e-6)           # everyone speaks at one level
        cues.append((round(at, 3), round(len(y) / d.SR, 3), text))
        parts += [y, np.zeros(d.ns(pause))]
        at += len(y) / d.SR + pause
    return np.concatenate(parts), cues


def transcript(name: str) -> str:
    return " ".join(p[2] for p in LINES[name])


# ---------------------------------------------------------------------------------------------
# places
# ---------------------------------------------------------------------------------------------

def _outdoors(name: str) -> np.ndarray:
    """Across a street: no boom, no sparkle, a little stone around it."""
    x, _ = spoken(name)
    r = d.rng(f"place {name}")
    x = np.concatenate([np.zeros(d.ns(0.02)), x, np.zeros(d.ns(0.30))])
    x = d.sos_lp(d.sos_hp(x, 210, 2), 5200, 2)
    ir = d.space(r, 0.55, 0.60, 0.32, predelay=0.012, early=8, early_span=0.06, stereo=False, bright=2800)
    y = x + 0.30 * d.convolve(x, ir, len(x))
    # moving air between the speaker and the ear makes the level lean slightly
    lean = d.lin(0.7 * np.interp(np.arange(len(y)), np.linspace(0, len(y), 12), r.standard_normal(12)))
    return d.edges(y * lean, 0.01, 0.12)


def _radio(name: str) -> np.ndarray:
    x, _ = spoken(name)
    r = d.rng(f"place {name}")
    x = np.concatenate([np.zeros(d.ns(0.06)), x, np.zeros(d.ns(0.16))])
    x = d.sos_lp(d.sos_hp(x, 290, 3), 3700, 3)
    x = d.saturate(x / np.max(np.abs(x)), 2.4)
    n = len(x)
    cone = 0.55 * d.sos_bp(x, 430, 620, 1) + 0.45 * d.sos_bp(x, 1500, 2300, 1)
    hiss = d.sos_bp(r.standard_normal(n), 600, 3600, 1)
    y = x + cone + 0.0085 * hiss / np.std(hiss) + 0.004 * np.sin(2 * np.pi * 120 * d.times(n))
    ir = d.space(r, 0.28, 0.30, 0.18, predelay=0.004, early=6, early_span=0.02, stereo=False, bright=3000)
    return d.edges(y + 0.16 * d.convolve(y, ir, n), 0.03, 0.08)


def _tannoy(name: str) -> np.ndarray:
    """Horn speakers on poles along a quay: honk, then the far poles arriving late."""
    x, _ = spoken(name)
    r = d.rng(f"place {name}")
    x = np.concatenate([np.zeros(d.ns(0.02)), x, np.zeros(d.ns(0.55))])
    x = d.sos_lp(d.sos_hp(x, 380, 3), 3600, 2)
    x = d.saturate(x / np.max(np.abs(x)), 1.9)
    x = x + 0.8 * d.sos_bp(x, 900, 1500, 1)
    y = x.copy()
    for delay, g, cut in ((0.135, 0.20, 2300), (0.262, 0.10, 1700), (0.395, 0.05, 1200)):
        e = d.sos_lp(x, cut, 1)
        k = d.ns(delay)
        y[k:] += g * e[:-k]
    ir = d.space(r, 1.1, 1.2, 0.5, predelay=0.03, early=6, early_span=0.12, stereo=False, bright=2000)
    return d.edges(y + 0.16 * d.convolve(x, ir, len(x)), 0.01, 0.20)


def _carriage(name: str) -> np.ndarray:
    """Two small bell notes, then a voice from the ceiling of a train."""
    x, cues = spoken(name)
    r = d.rng(f"place {name}")
    lead = CARRIAGE_LEAD
    n = d.ns(lead + 0.24) + len(x)
    y = np.zeros(n)
    for at, note, g in ((0.0, 7, 0.20), (0.21, 6, 0.22)):
        b = bells.bell(bells.SCALE[note - 1], 1.4, 0.42, soft=0.75, seed="carriage")
        d.place(y, b, d.ns(at + 0.004), g)
    d.place(y, x / np.max(np.abs(x)), d.ns(lead), 0.80)
    y = d.sos_lp(d.sos_hp(y, 240, 2), 4300, 2)
    y = y + 0.4 * d.sos_bp(y, 1100, 2100, 1)
    ir = d.space(r, 0.35, 0.36, 0.20, predelay=0.003, early=9, early_span=0.025, stereo=False, bright=3500)
    return d.edges(y + 0.28 * d.convolve(y, ir, n), 0.004, 0.12)


CARRIAGE_LEAD = 0.62
LEADS = {"talk": 0.02, "hail": 0.02, "radio": 0.06, "ferry": 0.02, "train": CARRIAGE_LEAD}


def cues(name: str) -> list[dict]:
    """Subtitle timing inside the finished file."""
    lead = LEADS[name.split("_")[0]]
    return [{"t": round(t + lead, 3), "d": length, "text": text} for t, length, text in spoken(name)[1]]


# ---------------------------------------------------------------------------------------------
# a crowd
# ---------------------------------------------------------------------------------------------

_CHATTER = (
    "the kettle was on and the window was open so we stayed a little longer than we meant to",
    "she said the boat would be along in a minute and then it really was along in a minute",
    "I would paint the door green but my brother would only paint it blue again",
    "there is a small place round the corner where they know how you like your eggs",
    "we could walk by the river and be home before the lamps come on",
    "he keeps the good umbrellas behind the counter and the bad ones by the door",
    "nobody told me it was going to be this warm and now I am carrying a coat",
)
_CAST = ("af_heart", "am_michael", "bf_emma", "bm_george", "af_bella", "am_eric", "bf_lily", "bm_lewis", "af_kore", "am_liam",
         "af_sarah", "bm_daniel", "bf_alice", "am_echo")


def crowd_loop() -> np.ndarray:
    """Ten seconds of a pavement talking. Real voices, but each one is cut into short breaths and
    shuffled, then fourteen of them are laid over each other, so there is tone and rhythm and no words."""
    dur = 10.0
    n, r = d.ns(dur), d.rng("crowd")
    out = np.zeros(n)
    for i, who in enumerate(_CAST):
        x = speech.say(_CHATTER[i % len(_CHATTER)], who, speed=r.uniform(0.95, 1.15), lang="en-gb" if who[0] == "b" else "en-us")
        x = to_rate(_trim(x), r.uniform(0.97, 1.04))
        x /= d.lin(d.loudness(x) + 20)
        t, lvl = speech.level_track(x, d.SR)
        # cut at the quietest moments, 0.18 to 0.42 s apart
        cuts, at = [0.0], 0.0
        while at < len(x) / d.SR - 0.45:
            w = (t > at + 0.18) & (t < at + 0.42)
            at = float(t[w][np.argmin(lvl[w])])
            cuts.append(at)
        pieces = [x[d.ns(a):d.ns(b)] for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 0.05]
        order = r.permutation(len(pieces))
        lane, at, k = np.zeros(n), r.uniform(0, dur), 0
        filled = 0.0
        while filled < dur * 0.80:
            p = pieces[order[k % len(pieces)]].copy()
            m = min(len(p) // 3, d.ns(0.014))
            p[:m] *= np.linspace(0, 1, m)
            p[-m:] *= np.linspace(1, 0, m)
            d.place(lane, p, d.ns(at % dur), 1.0, ring=True)
            step = len(p) / d.SR - 0.010 + (r.uniform(0.25, 0.9) if r.uniform() < 0.10 else 0.0)
            at += step
            filled += step
            k += 1
        far = r.uniform(0.0, 1.0)
        lane = d.ring_filter(lane, lambda f: d.bp_mag(f, 190, 4200 - 2300 * far, 1))
        out += lane * (1.0 - 0.45 * far)
    ir = d.space(d.rng("crowd_space"), 1.0, 1.0, 0.5, predelay=0.010, early=8, early_span=0.08, stereo=False, bright=2400)
    out /= d.rms(out)
    shuffle = np.zeros(n)                                  # soles on stone under the talk
    import flight
    for t0 in d.grain_times(r, dur, 5.5):
        s = flight.SOUNDS[f"step_stone_{int(r.integers(1, 7))}"]()
        d.place(shuffle, d.sos_lp(s, 2200, 1), d.ns(t0), r.uniform(0.2, 1.0), ring=True)
    return 0.70 * out + 0.70 * d.convolve_ring(out, ir) + 0.9 * shuffle


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------

_PLACE = {"talk": _outdoors, "hail": _outdoors, "radio": _radio, "ferry": _tannoy, "train": _carriage}
SOUNDS = {f"voice/{k}": (lambda k=k: _PLACE[k.split("_")[0]](k)) for k in LINES}


def write_lines(folder: Path) -> None:
    table = {f"{k}.ogg": transcript(k) for k in LINES}
    table["opening_line.wav"] = "Let's see what today brings."
    (folder / "lines.json").write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
