#!/usr/bin/env python3
"""Render every sound in the game.

    /opt/venv/bin/python tools/audio/build_audio.py              everything, then the checker
    ... build_audio.py --only gale 'step_*' voice/talk_03        some of it (shell patterns)
    ... build_audio.py --skip-voice                              no speech model on this machine

Same source, same files, byte for byte on the same machine: noise is seeded by sound name and the Ogg
stream serial, which encoders draw at random, is pinned. Speech needs the Kokoro model (KOKORO_DIR,
default /opt/dl) and pocketsphinx for lip timing. Without the model the spoken files are left alone.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import fnmatch
import hashlib
import importlib
import io
import json
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_audio                                                           # noqa: E402
import dsp as d                                                              # noqa: E402
import spec                                                                  # noqa: E402

OUT = HERE.parents[1] / "assets" / "audio"
LEAD = 0.002          # silence ahead of a one-shot, where its fade-in lives
SPEECH = ("voice", "opening")


# ---------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------

_REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))


def _ogg_crc(page: bytes) -> int:
    """Ogg's CRC-32 (unreflected, no inversion) by way of zlib's reflected one."""
    c = zlib.crc32(page.translate(_REV8), 0xFFFFFFFF) ^ 0xFFFFFFFF
    return int(f"{c:032b}"[::-1], 2)


def pin_serial(data: bytes, name: str) -> bytes:
    """Replace the random stream serial by one derived from the file name and re-sign each page."""
    serial = struct.pack("<I", int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little"))
    out, at = bytearray(), 0
    while at < len(data):
        if data[at:at + 4] != b"OggS":
            raise ValueError(f"{name}: lost Ogg sync at byte {at}")
        segments = data[at + 26]
        body = sum(data[at + 27:at + 27 + segments])
        end = at + 27 + segments + body
        page = bytearray(data[at:end])
        stored = struct.unpack("<I", page[22:26])[0]
        page[22:26] = b"\0\0\0\0"
        if _ogg_crc(bytes(page)) != stored:
            raise ValueError(f"{name}: page checksum mismatch before patching")
        page[14:18] = serial
        page[22:26] = struct.pack("<I", _ogg_crc(bytes(page)))
        out += page
        at = end
    return bytes(out)


def encode(s: spec.Sound, x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if s.ext == "wav":
        sf.write(buf, np.round(np.clip(x, -1, 1) * 32767).astype(np.int16), d.SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    chans = 1 if x.ndim == 1 else x.shape[1]
    with sf.SoundFile(buf, "w", d.SR, chans, format="OGG", subtype="VORBIS", compression_level=1.0 - s.quality) as f:
        for i in range(0, len(x), 4096):               # the encoder overruns its stack on long single writes
            f.write(x[i:i + 4096])
    return pin_serial(buf.getvalue(), s.name)


def decode(data: bytes) -> np.ndarray:
    return sf.read(io.BytesIO(data), dtype="float64")[0]


# ---------------------------------------------------------------------------------------------
# levels
# ---------------------------------------------------------------------------------------------

def prepare(s: spec.Sound, x: np.ndarray) -> np.ndarray:
    """Channels, exact length, no DC, edges on silence. Level comes later."""
    if s.channels == 1 and x.ndim == 2:
        x = x.mean(axis=1)
    if (1 if x.ndim == 1 else x.shape[1]) != s.channels:
        raise ValueError(f"{s.name}: rendered with the wrong channel count")
    if not np.isfinite(x).all():
        raise ValueError(f"{s.name}: not finite")
    if s.loop:
        if len(x) != d.ns(s.seconds[0]):
            raise ValueError(f"{s.name}: loop is {len(x)} samples, wanted {d.ns(s.seconds[0])}")
        return d.undc(x, ring=True)
    n = len(x)
    x = d.undc(np.concatenate([np.zeros((d.ns(LEAD),) + x.shape[1:]), x]))[:n]
    return d.edges(x, LEAD, 0.005)


def settle(s: spec.Sound, x: np.ndarray, gain_db: float, ceiling: float) -> tuple[bytes, np.ndarray]:
    """Apply gain, hold peaks, encode, and look at what a player will really decode."""
    y = x * d.lin(gain_db)
    top = ceiling
    for _ in range(5):
        data = encode(s, d.limit(y, top, ring=s.loop))
        z = decode(data)
        over = d.true_peak(z, ring=s.loop) - max(ceiling + 0.3, spec.CEILING_DB - 0.4 if s.lufs is not None else -99)
        if over <= 0:
            return data, z
        top -= over + 0.1
    raise ValueError(f"{s.name}: cannot hold peak")


def _cuts(s: spec.Sound, x: np.ndarray, tries: int, deal: int = 0) -> list[int]:
    """Places to open the ring, best first.

    The ring has no seam, but a lossy encoder does not know it is a ring: its rounding error at the end
    need not meet its error at the start, and the step between them ticks once per lap. The ring can be
    opened anywhere, so look for places where the two errors happen to meet. Only the half second either
    side of a cut is encoded here, with the block grid where the full file would have it.
    """
    n, r = len(x), d.rng(f"cut {s.name} {deal}")
    head, tail = 9 * 2048, 8 * 2048 + n % 2048
    two = np.concatenate([x, x])
    mono = x if x.ndim == 1 else x.mean(axis=1)
    hum = np.convolve(np.concatenate([mono, mono[:2048]]) ** 2, np.ones(2048), "valid")[:n]
    calm = np.flatnonzero(hum[::64] <= np.percentile(hum[::64], 60)) * 64      # quiet moments round off less
    a = [check_audio.predictor(c) for c in (x.T if x.ndim == 2 else x[None])]
    scored = []
    for o in r.choice(calm, tries):
        o = int(o) + int(r.integers(64))
        z0 = decode(encode(s, two[(o - tail) % n:][:tail]))
        z1 = decode(encode(s, two[o % n:][:head]))
        z = np.concatenate([z0[-512:], z1[:512]])
        worst = 0.0
        for c, f in zip(z.T if z.ndim == 2 else z[None], a):
            e = np.abs(np.convolve(c, f, "valid"))         # valid[i] predicts sample i + len(f) - 1
            j = 512 - (len(f) - 1)
            worst = max(worst, float(e[j - 8:j + 40].max()))
        scored.append((worst, o % n))
    scored.sort()
    return [o for _, o in scored]


def settle_ring(s: spec.Sound, x: np.ndarray, gain_db: float) -> tuple[bytes, np.ndarray]:
    y = d.limit(x * d.lin(gain_db), -1.8, ring=True)
    best = None
    # more cuts first, a finer encoding only if that is not enough
    for deal, (finer, tries) in enumerate(((0.0, 160), (0.0, 480), (0.10, 480), (0.20, 640))):
        if best is not None and best[0] < 1.0 and finer:
            break
        q = replace(s, quality=min(1.0, s.quality + finer))
        for o in _cuts(q, y, tries, deal)[:6]:
            data = encode(q, np.roll(y, -o, axis=0))
            z = decode(data)
            if d.true_peak(z, ring=True) > spec.CEILING_DB - 0.1:
                continue
            score = check_audio.seam_score(check_audio.seam(z))
            if best is None or score < best[0]:
                best = (score, data, z)
            if score < 0.8:
                return data, z
    if best is None:
        raise ValueError(f"{s.name}: cannot hold peak")
    return best[1], best[2]


def level_family(members: list[tuple[spec.Sound, np.ndarray]]) -> list[tuple[spec.Sound, bytes, np.ndarray]]:
    out = []
    first = members[0][0]
    if first.lufs is not None:
        for s, x in members:
            gain = s.lufs - d.loudness(x, ring=s.loop)
            gain += s.lufs - d.loudness(d.limit(x * d.lin(gain), -1.8, ring=s.loop), ring=s.loop)      # limiting takes a little back
            out.append((s, *(settle_ring(s, x, gain) if s.loop else settle(s, x, gain, -1.8))))
        return out
    # one-shots: every variant at the same loudness, as high as the spikiest one allows
    loud = [d.loudness(x) for _, x in members]
    room = [s.peak - d.true_peak(x) + l for (s, x), l in zip(members, loud)]
    common = min(room) + first.squeeze
    for (s, x), l in zip(members, loud):
        data, z = settle(s, x, common - l, s.peak)
        out.append((s, data, z))
    return out


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------

def build_group(names: list[str]) -> list[dict]:
    group = [spec.BY_NAME[n] for n in names]
    t0 = time.time()
    if group[0].module == "opening":
        import opening
        x = opening.master()
        members = [(group[0], x)]
    else:
        table = importlib.import_module(group[0].module).SOUNDS
        members = [(s, prepare(s, table[s.name]())) for s in group]
    rows = []
    for s, data, z in level_family(members):
        path = OUT / s.file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if s.module == "opening":
            import opening
            opening.write_json(path.with_suffix(".json"), z)
        rows.append({"name": s.name, "bytes": len(data)})
    rows[0]["took"] = time.time() - t0
    return rows


def groups(selected: list[spec.Sound]) -> list[list[str]]:
    """Variants are levelled against each other, so a family is always built whole."""
    seen, out = set(), []
    for s in selected:
        key = s.family if s.family and s.lufs is None else s.name
        if key in seen:
            continue
        seen.add(key)
        out.append([q.name for q in spec.TABLE if (q.family if q.family and q.lufs is None else q.name) == key])
    return out


def write_manifest() -> None:
    entries = {}
    for s in spec.TABLE:
        path = OUT / s.file
        if not path.exists():
            continue
        x, sr = sf.read(path, dtype="float64")
        e = {"file": s.file, "category": s.category, "loop": s.loop, "duration": round(len(x) / sr, 4), "channels": s.channels,
             "volume_db": s.volume_db, "spatial": s.spatial}
        if s.spatial:
            e["unit_size"], e["max_distance"] = s.unit_size, s.max_distance
        if s.family:
            e["set"] = s.family
        e["lufs"] = round(d.loudness(x, sr, ring=s.loop), 1)
        e["peak_db"] = round(d.true_peak(x, ring=s.loop), 1)
        if not s.loop:                                     # when the loudest moment comes, to line it up with contact or closest approach
            t, lv = check_audio.envelope(x, sr, 0.030)
            e["peak_at"] = round(float(t[np.argmax(lv)]) + 0.015, 3)
        e.update(s.extra)
        entries[s.name] = e
    sets: dict[str, list[str]] = {}
    for s in spec.TABLE:
        if s.family and s.name in entries:
            sets.setdefault(s.family, []).append(s.name)
    doc = {"sample_rate": d.SR, "note": "Generated by tools/audio/build_audio.py. Ogg loops need loop=true at import or in code.",
           "sets": sets, "sounds": entries}
    (OUT / "manifest.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="PATTERN", help="names or shell patterns")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--skip-voice", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="only rewrite manifest.json after a change of mix levels in spec.py")
    args = ap.parse_args()

    if args.manifest:
        write_manifest()
        return check_audio.run(quiet=True)
    chosen = [s for s in spec.TABLE if not args.only or any(fnmatch.fnmatch(s.name, p) for p in args.only)]
    if args.only and not chosen:
        ap.error("nothing matches")
    import speech
    if args.skip_voice or not speech.available():
        spoken = [s.name for s in chosen if s.module in SPEECH or s.name == "crowd"]
        if spoken:
            print(f"speech model not used: {len(spoken)} spoken files left as they are")
        chosen = [s for s in chosen if s.name not in spoken]

    work = groups(chosen)
    # long renders first so two workers finish together; speech stays on one worker's model
    work.sort(key=lambda g: (-(spec.BY_NAME[g[0]].module in ("beds", *SPEECH)), -sum(spec.BY_NAME[n].seconds[1] for n in g)))
    t0, total = time.time(), 0
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    with ProcessPoolExecutor(max(1, args.jobs)) as pool:
        jobs = {pool.submit(build_group, g): g for g in work}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                rows = job.result()
            except Exception as err:                       # keep going, report at the end
                failed.append(f"{jobs[job][0]}: {err!r}")
                continue
            total += sum(r["bytes"] for r in rows)
            print(f"[{i:3d}/{len(jobs)}] {rows[0]['name']:<22s}{'+' + str(len(rows) - 1) if len(rows) > 1 else '':>4s} "
                  f"{sum(r['bytes'] for r in rows) / 1000:8.1f} kB  {rows[0]['took']:5.1f} s", flush=True)
    if any(s.module == "voice" for s in chosen):
        import voice
        voice.write_lines(OUT / "voice")
    write_manifest()
    print(f"{total / 1e6:.2f} MB written in {time.time() - t0:.0f} s")
    for f in failed:
        print("FAILED", f)
    if failed:
        return 1
    if args.no_check:
        return 0
    return check_audio.run()


if __name__ == "__main__":
    sys.exit(main())
