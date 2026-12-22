"""Mesh hand-over from Python to Godot. One file: 'WHM1', header length, JSON header, raw arrays.
tools/godot/build_mesh.gd turns these into native .res meshes."""
import json, struct
import numpy as np

KEYS = {"vertex": np.float32, "normal": np.float32, "tangent": np.float32, "uv": np.float32, "uv2": np.float32,
        "color": np.float32, "custom0": np.uint8, "bones": np.int32, "weights": np.float32, "index": np.int32}


def to_godot(v):
    """Blender metres (his left +X, front -Y, up +Z) -> Godot (right +X, front -Z, up +Y)."""
    v = np.asarray(v)
    return np.stack([-v[..., 0], v[..., 2], v[..., 1]], -1)


def write(path, surfaces, blend_names=(), lods=False, compress=True, meta=None):
    """surfaces: dicts with name, material, the arrays above, and optional blend: [(vertex, normal), ...]."""
    head = {"surfaces": [], "blend_names": list(blend_names), "lods": lods, "compress": compress, "meta": meta or {}}
    blob, off = [], 0
    def put(a, dt):
        nonlocal off
        b = np.ascontiguousarray(a, dt).tobytes()
        pad = (-len(b)) % 4
        blob.append(b + b"\0" * pad)
        r = [off, len(b)]
        off += len(b) + pad
        return r
    for s in surfaces:
        h = {"name": s["name"], "material": s.get("material", ""), "arrays": {}, "blend": []}
        for k, dt in KEYS.items():
            if s.get(k) is not None:
                h["arrays"][k] = put(s[k], dt)
        for v, n in s.get("blend", []):
            h["blend"].append([put(v, np.float32), put(n, np.float32)])
        head["surfaces"].append(h)
    j = json.dumps(head).encode()
    j += b" " * ((-len(j)) % 4)
    with open(path, "wb") as f:
        f.write(b"WHM1" + struct.pack("<I", len(j)) + j)
        for b in blob:
            f.write(b)


def top4(w):
    """Four strongest bone influences per vertex, normalised."""
    i = np.argsort(-w, axis=1)[:, :4]
    x = np.take_along_axis(w, i, 1)
    x = x / np.maximum(x.sum(1, keepdims=True), 1e-9)
    return i.astype(np.int32), x.astype(np.float32)


def tangents(v, n, uv, f):
    """Per-vertex tangents (xyz, w) for Godot's convention, UVs with v pointing down."""
    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-14, 1e-14, r)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    area = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    T, B = np.zeros_like(v), np.zeros_like(v)
    for k in range(3):
        np.add.at(T, f[:, k], unit(t) * area)
        np.add.at(B, f[:, k], unit(b) * area)
    T = unit(T - n * (T * n).sum(1, keepdims=True))
    # Godot's bitangent is cross(n, t) * w and points towards -v in image space (up)
    w = np.sign((np.cross(n, T) * -B).sum(1))
    return np.c_[T, np.where(w == 0, 1, w)]
