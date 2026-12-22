"""Loader for the CC0 MakeHuman base mesh, morph targets, game rig and weights.

Source checkouts (assets are CC0): makehumancommunity/makehuman and makehumancommunity/mpfb2.
Coordinates returned here are metres in Blender axes: +X = his left, -Y = forward, +Z = up.
"""
import json, os, re
import numpy as np

MH = os.environ.get("MAKEHUMAN_DIR", "/home/user/makehumancommunity/makehuman/makehuman/data")
MPFB = os.environ.get("MPFB_DIR", "/home/user/makehumancommunity/mpfb2/src/mpfb/data")


class Base:
    def __init__(self):
        v, vt, faces, fuv, fgrp = [], [], [], [], []
        groups, g = [], None
        for line in open(f"{MH}/3dobjs/base.obj"):
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                g = line.split()[1]
                if g not in groups:
                    groups.append(g)
            elif line.startswith("f "):
                idx = [t.split("/") for t in line.split()[1:]]
                faces.append([int(t[0]) - 1 for t in idx])
                fuv.append([int(t[1]) - 1 for t in idx])
                fgrp.append(groups.index(g))
        self.v0 = np.array(v)                    # MakeHuman space: decimetres, +Y up, +Z forward
        self.v = self.v0.copy()
        self.vt = np.array(vt)
        self.faces, self.fuv, self.fgrp, self.groups = faces, fuv, np.array(fgrp), groups

    def target(self, path, w):
        """Add a morph target ("dir/name" under data/targets) with weight w."""
        if abs(w) < 1e-6:
            return self
        i, d = load_target(path)
        self.v[i] += d * w
        return self

    def group_faces(self, *names):
        ids = [self.groups.index(n) for n in names]
        return [i for i, g in enumerate(self.fgrp) if g in ids]

    def group_verts(self, name):
        return sorted({v for f in self.group_faces(name) for v in self.faces[f]})

    def joint(self, name):
        return self.v[self.group_verts(name)].mean(axis=0)


_cache = {}


def load_target(path):
    if path not in _cache:
        ids, d = [], []
        for line in open(f"{MH}/targets/{path}.target"):
            if line[0] == "#" or not line.strip():
                continue
            p = line.split()
            ids.append(int(p[0]))
            d.append([float(x) for x in p[1:4]])
        _cache[path] = (np.array(ids, dtype=np.int64), np.array(d, dtype=float).reshape(-1, 3))
    return _cache[path]


def to_blender(v, scale, ground):
    """MakeHuman decimetres -> metres, Z up, soles at 0."""
    out = np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1) * scale
    out[..., 2] -= ground
    return out


def rig():
    return json.load(open(f"{MPFB}/rigs/standard/rig.game_engine.json"))


def weights():
    return json.load(open(f"{MPFB}/rigs/standard/weights.game_engine.json"))["weights"]
