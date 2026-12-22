#!/usr/bin/env python3
"""Measure every shipped sound and fail on anything a player would hear as a fault.

    /opt/venv/bin/python tools/audio/check_audio.py [--quiet]

Works on the decoded files, never on what the builder thinks it wrote. Exit code 1 on any failure.

Loop seams get three tests, each judged against the same loop's own interior:
  jump    step from last to first sample, against the 99.9th percentile of all steps
  click   linear-prediction residual around the seam, against its 99.95th percentile elsewhere.
          A splice that the ear hears as a tick is a sample the signal's own past cannot predict
  tone    third-octave spectrum of a 46 ms frame across the seam, against its neighbours, compared
          with the same distance measured at every other place in the loop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import linalg, signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dsp as d                                                              # noqa: E402
import spec                                                                  # noqa: E402

OUT = HERE.parents[1] / "assets" / "audio"
VISEMES = {"rest", "aa", "eh", "ih", "ee", "oo", "ow", "mbp", "fv", "l", "s", "th", "r", "wq", "kg"}


# ---------------------------------------------------------------------------------------------
# seams
# ---------------------------------------------------------------------------------------------

def predictor(x: np.ndarray, order: int = 32) -> np.ndarray:
    """Prediction-error filter fitted to the whole loop."""
    ac = np.fft.irfft(np.abs(np.fft.rfft(x)) ** 2, len(x))[:order + 1]
    ac[0] *= 1.0 + 1e-7
    return np.concatenate([[1.0], -linalg.solve_toeplitz(ac[:order], ac[1:order + 1])])


def _residual(x: np.ndarray) -> np.ndarray:
    """What the predictor fails to predict, computed round the ring."""
    a = predictor(x)
    return signal.lfilter(a, [1.0], np.concatenate([x[-len(a):], x]))[len(a):]


def _third_octaves(x: np.ndarray, centres: np.ndarray, size: int = 2048) -> np.ndarray:
    """Band levels in dB of frames centred on `centres`, wrapping round the loop."""
    n = len(x)
    idx = (centres[:, None] + np.arange(size)[None, :] - size // 2) % n
    p = np.abs(np.fft.rfft(x[idx] * np.hanning(size)[None, :], axis=1)) ** 2
    f = np.fft.rfftfreq(size, 1 / d.SR)
    cuts = 80.0 * 2.0 ** (np.arange(0, 24) / 3.0)
    bands = [p[:, (f >= lo) & (f < hi)].sum(axis=1) for lo, hi in zip(cuts[:-1], cuts[1:]) if ((f >= lo) & (f < hi)).any()]
    lv = 10 * np.log10(np.stack(bands, axis=1) + 1e-9)
    # nobody hears a band 60 dB under the rest of the sound, so differences down there do not count
    return np.maximum(lv, np.median(lv.max(axis=1)) - 60.0)


SEAM_LIMITS = {"jump": 1.0, "click": 1.25, "tone": 1.25}


def seam_score(q: dict) -> float:
    """Worst of the three tests as a share of what is allowed."""
    return max(q[k] / top for k, top in SEAM_LIMITS.items())


def seam(x: np.ndarray) -> dict:
    """Ratios of the seam to the interior. 1.0 means as large as the interior's near-maximum."""
    chans = [x] if x.ndim == 1 else [x[:, 0], x[:, 1]]
    jump = click = 0.0
    for c in chans:
        step = np.abs(np.diff(np.concatenate([c, c[:1]])))
        jump = max(jump, float(step[-1] / max(np.percentile(step[:-1], 99.9), 1e-9)))
        r = np.abs(_residual(c))
        near = np.concatenate([r[-8:], r[:40]]).max()
        click = max(click, float(near / max(np.percentile(r[64:-64], 99.95), 1e-9)))
    m = x if x.ndim == 1 else x.mean(axis=1)
    n, hop = len(m), 1024
    at = np.arange(0, n - n % hop, hop)                    # at[0] == 0 is the seam
    lv = _third_octaves(m, at)
    ring = np.concatenate([lv[-3:], lv, lv[:3]])
    local = np.stack([np.delete(ring[i:i + 7], 3, axis=0).mean(axis=0) for i in range(len(lv))])
    dist = np.sqrt(np.mean((lv - local) ** 2, axis=1))
    return {"jump": jump, "click": click, "tone": float(dist[0] / np.percentile(dist[1:], 99))}


# ---------------------------------------------------------------------------------------------
# one file
# ---------------------------------------------------------------------------------------------

def check_file(s: spec.Sound) -> dict:
    path = OUT / s.file
    row = {"name": s.name, "bad": []}
    bad = row["bad"]
    if not path.exists():
        bad.append("missing")
        return row
    info = sf.info(path)
    x, sr = sf.read(path, dtype="float64")
    n = len(x)
    row.update(kb=path.stat().st_size / 1000, dur=n / sr, ch=info.channels)
    want = ("WAV", "PCM_16") if s.ext == "wav" else ("OGG", "VORBIS")
    if (info.format, info.subtype) != want:
        bad.append(f"format {info.format}/{info.subtype}")
    if sr != d.SR:
        bad.append(f"rate {sr}")
    if info.channels != s.channels:
        bad.append(f"channels {info.channels} not {s.channels}")
    lo, hi = s.seconds
    slack = 0.0005 if s.loop else 0.006
    if not lo - slack <= n / sr <= hi + slack:
        bad.append(f"duration {n / sr:.3f} not {lo:g}-{hi:g}")
    if s.ext == "wav" and not s.name.startswith("voice/") and n / sr >= 1.5:
        bad.append("long sound kept as wav")
    if not np.isfinite(x).all():
        bad.append("not finite")
        return row

    row["peak"] = d.true_peak(x, ring=s.loop)
    row["lufs"] = d.loudness(x, sr, ring=s.loop)
    flat = np.abs(x) >= 0.999
    if row["peak"] > spec.CEILING_DB + 0.01:
        bad.append(f"true peak {row['peak']:.2f} dB")
    if flat.any():
        bad.append(f"{int(flat.sum())} full-scale samples")
    dc = float(np.max(np.abs(np.mean(x, axis=0))))
    row["dc"] = float(d.to_db(dc))
    if dc > 0.001:
        bad.append(f"dc {row['dc']:.0f} dB")
    level = d.rms(x)
    if level < d.lin(-55):
        bad.append("silent")
    row["phone"] = d.loudness(signal.sosfilt(signal.butter(4, 300, "highpass", fs=sr, output="sos"), x, axis=0), sr, ring=s.loop) - row["lufs"]

    if s.lufs is not None and abs(row["lufs"] - s.lufs) > 1.0:
        bad.append(f"loudness {row['lufs']:.1f} not {s.lufs:g}")
    if s.peak is not None and not s.peak - 7.0 <= row["peak"] <= s.peak + 0.6:
        bad.append(f"peak {row['peak']:.1f} not near {s.peak:g}")

    if x.ndim == 2:
        c = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        fold = float(d.to_db(d.rms(x.mean(axis=1)) / np.sqrt(np.mean(x ** 2))))
        row["mono"] = fold
        if c < 0.0 or fold < -3.6:
            bad.append(f"thin in mono ({fold:.1f} dB)")
        tilt = float(d.to_db(d.rms(x[:, 0]) / d.rms(x[:, 1])))
        if abs(tilt) > 1.5:
            bad.append(f"leans {'left' if tilt > 0 else 'right'} {abs(tilt):.1f} dB")

    mag = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
    if s.loop:
        row.update(seam(x))
        for k, top in SEAM_LIMITS.items():
            if row[k] > top:
                bad.append(f"seam {k} {row[k]:.2f}")
        # a loop should breathe, but not have a hole or a lump that marks each time round
        t, lv = envelope(x, sr)
        row["swing"] = float(np.percentile(lv, 98) - np.percentile(lv, 2))
    else:
        head, tail = mag[:16].max(), mag[-16:].max()
        if max(head, tail) > 0.004:
            bad.append(f"edge click {float(d.to_db(max(head, tail))):.0f} dB")
        row["onset"] = float(np.argmax(mag > mag.max() * 0.1)) / sr * 1000
    return row


def envelope(x: np.ndarray, sr: int, win: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    p = x ** 2 if x.ndim == 1 else (x ** 2).mean(axis=1)
    m = int(win * sr)
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([p, p[:m]]))])
    at = np.arange(0, len(p), m // 4)
    return at / sr, 10 * np.log10((c[at + m] - c[at]) / m + 1e-12)


# ---------------------------------------------------------------------------------------------
# sidecars
# ---------------------------------------------------------------------------------------------

def _size() -> int:
    """Bytes of what is generated here, without the .import notes Godot keeps next to it."""
    return sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.suffix != ".import")


def check_sidecars(rows: list[dict]) -> list[str]:
    bad = []
    try:
        doc = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        listed = doc["sounds"]
        for s in spec.TABLE:
            e = listed.get(s.name)
            if e is None:
                bad.append(f"manifest: {s.name} not listed")
                continue
            row = next(r for r in rows if r["name"] == s.name)
            if "dur" in row and abs(e["duration"] - row["dur"]) > 0.001:
                bad.append(f"manifest: {s.name} is stale")
            if s.spatial and not (e.get("unit_size", 0) > 0 and e.get("max_distance", 0) > e["unit_size"]):
                bad.append(f"manifest: {s.name} has no usable distances")
        for k in listed:
            if k not in spec.BY_NAME:
                bad.append(f"manifest: unknown {k}")
    except (OSError, ValueError, KeyError) as err:
        bad.append(f"manifest: {err!r}")
    known = {s.file for s in spec.TABLE}
    for p in OUT.rglob("*"):
        if p.suffix in (".wav", ".ogg", ".mp3") and p.relative_to(OUT).as_posix() not in known:
            bad.append(f"stray file {p.relative_to(OUT)}")

    try:
        lines = json.loads((OUT / "voice" / "lines.json").read_text(encoding="utf-8"))
        for s in spec.TABLE:
            if s.name.startswith("voice/") and not str(lines.get(s.file[6:], "")).strip():
                bad.append(f"lines.json: no transcript for {s.file}")
    except (OSError, ValueError) as err:
        bad.append(f"lines.json: {err!r}")

    try:
        o = json.loads((OUT / "voice" / "opening_line.json").read_text(encoding="utf-8"))
        x, sr = sf.read(OUT / "voice" / "opening_line.wav", dtype="float64")
        dur = len(x) / sr
        if abs(o["duration"] - dur) > 0.002:
            bad.append("opening_line.json: wrong duration")
        said = o["speech_end"] - o["speech_start"]
        if not 1.45 <= said <= 1.60:
            bad.append(f"opening line: speech runs {said:.3f} s")
        want = "L EH T S S IY W AH T T AH D EY B R IH NG Z".split()
        if [p["p"] for p in o["phones"]] != want:
            bad.append("opening_line.json: phone list differs from the sentence")
        for kind in ("phones", "visemes"):
            last = -1.0
            for p in o[kind]:
                if p["t"] < last - 1e-6 or p["d"] <= 0 or p["t"] + p["d"] > dur + 1e-3:
                    bad.append(f"opening_line.json: {kind} out of order at {p['t']}")
                    break
                last = p["t"]
        for v in o["visemes"]:
            if v["v"] not in VISEMES or not 0 <= v["w"] <= 1:
                bad.append(f"opening_line.json: bad viseme {v}")
        if abs(len(o["envelope"]) - dur * o["envelope_hz"]) > 1.01 or not all(0 <= e <= 1 for e in o["envelope"]):
            bad.append("opening_line.json: envelope")
    except (OSError, ValueError, KeyError) as err:
        bad.append(f"opening_line.json: {err!r}")

    for fam in sorted({s.family for s in spec.TABLE if s.family}):
        ls = [r["lufs"] for r in rows if "lufs" in r and spec.BY_NAME[r["name"]].family == fam]
        if ls and max(ls) - min(ls) > 3.0:
            bad.append(f"{fam}: variants differ by {max(ls) - min(ls):.1f} LU")
    size = _size()
    if size > spec.BUDGET_BYTES:
        bad.append(f"size {size / 1e6:.2f} MB over {spec.BUDGET_BYTES / 1e6:g} MB")
    return bad


def run(quiet: bool = False) -> int:
    rows, last = [], None
    head = f"{'sound':<22s}{'s':>7s}{'ch':>3s}{'kB':>7s}{'LUFS':>7s}{'peak':>6s}{'DC':>5s}{'phone':>7s}{'mono':>6s}{'jump':>6s}{'click':>6s}{'tone':>6s}{'swing':>6s}{'onset':>7s}"
    for s in spec.TABLE:
        r = check_file(s)
        rows.append(r)
        if quiet and not r["bad"]:
            continue
        if s.category != last and not quiet:
            print(f"\n{s.category.upper()}\n{head}")
            last = s.category

        def cell(key, width, form):
            return f"{r[key]:>{width}{form}}" if key in r else " " * (width - 1) + "-"

        print(f"{s.name:<22s}{cell('dur', 7, '.3f')}{cell('ch', 3, 'd')}{cell('kb', 7, '.0f')}{cell('lufs', 7, '.1f')}{cell('peak', 6, '.1f')}"
              f"{cell('dc', 5, '.0f')}{cell('phone', 7, '.1f')}{cell('mono', 6, '.1f')}{cell('jump', 6, '.2f')}{cell('click', 6, '.2f')}"
              f"{cell('tone', 6, '.2f')}{cell('swing', 6, '.1f')}{cell('onset', 7, '.1f')}  {'FAIL ' + '; '.join(r['bad']) if r['bad'] else 'ok'}")
    extra = check_sidecars(rows)
    for e in extra:
        print("FAIL", e)
    size = _size()
    broken = sum(bool(r["bad"]) for r in rows)
    loops = [r for r in rows if "jump" in r]
    print(f"\n{len(rows)} sounds, {len(loops)} loops, {size / 1e6:.2f} MB of {spec.BUDGET_BYTES / 1e6:g}. "
          f"{broken} files and {len(extra)} sidecar checks failed.")
    if loops:
        print("worst seam: " + ", ".join(f"{k} {max(loops, key=lambda r: r[k])[k]:.2f} ({max(loops, key=lambda r: r[k])['name']})" for k in ("jump", "click", "tone"))
              + "   (1.0 = the interior's own near-maximum)")
    print("PASS" if not broken and not extra else "FAIL")
    return 1 if broken or extra else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="print only failures and the totals")
    sys.exit(run(ap.parse_args().quiet))
