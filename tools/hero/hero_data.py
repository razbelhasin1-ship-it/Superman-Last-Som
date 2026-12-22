"""Assemble and cache everything later stages need: morphed base, joints, weights, face shapes."""
import json, os
import numpy as np
import mh, body

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
UNITS = ["eye-left-closure", "eye-right-closure", "eye-left-slit", "eye-right-slit",
         "eye-left-opened-up", "eye-right-opened-up",
         "eyebrows-left-down", "eyebrows-right-down", "eyebrows-left-inner-up", "eyebrows-right-inner-up",
         "eyebrows-left-up", "eyebrows-right-up", "eyebrows-left-extern-up", "eyebrows-right-extern-up",
         "mouth-compression", "mouth-corner-puller", "mouth-depression", "mouth-depression-retraction",
         "mouth-elevation", "mouth-eversion", "mouth-open", "mouth-parling", "mouth-part-later",
         "mouth-protusion", "mouth-pursing", "mouth-retraction", "mouth-upward-retraction",
         "neck-platysma", "nose-compression", "nose-left-dilatation", "nose-right-dilatation"]


class Hero:
    pass


def load(rebuild=False):
    os.makedirs(CACHE, exist_ok=True)
    h = Hero()
    b, s, g = body.build()
    h.base = b
    h.v = body.coords(b, s, g)                       # metres, Blender axes, all 19158 verts
    h.scale, h.ground = s, g
    h.body_faces = b.group_faces("body")
    h.body_verts = np.array(b.group_verts("body"))
    # joints -> bone heads
    r = mh.rig()
    bones = r.get("bones", r)
    h.bones, h.parent, h.head, h.tail = [], [], [], []
    order = []
    def visit(n):
        order.append(n)
        for c in sorted(bones):
            if bones[c]["parent"] == n:
                visit(c)
    visit("Root")
    def end(e):
        if e["strategy"] == "CUBE":
            return h.v[b.group_verts(e["cube_name"])].mean(0)
        if e["strategy"] == "MEAN":
            ids = e.get("vertex_indices") or e.get("vertex_index")
            return h.v[ids].mean(0)
        raise ValueError(e)
    for n in order:
        h.bones.append(n)
        p = bones[n]["parent"]
        h.parent.append(order.index(p) if p else -1)
        if n == "Root":
            h.head.append(np.zeros(3)); h.tail.append(np.array([0, 0, 0.1]))
        else:
            h.head.append(end(bones[n]["head"])); h.tail.append(end(bones[n]["tail"]))
    # eyes get bones of their own
    for side, grp in (("l", "helper-l-eye"), ("r", "helper-r-eye")):
        ev = h.v[b.group_verts(grp)]
        c = (ev.max(0) + ev.min(0)) * 0.5
        h.bones.append("eye_" + side); h.parent.append(order.index("head"))
        h.head.append(c); h.tail.append(c + [0, -0.02, 0])
        setattr(h, "eye_r_" + side, float((ev.max(0) - ev.min(0))[0] * 0.5))
    h.head, h.tail = np.array(h.head), np.array(h.tail)
    w = np.zeros((len(h.v), len(h.bones)), np.float32)
    for n, lst in mh.weights().items():
        j = h.bones.index(n)
        for i, x in lst:
            if i < len(w):
                w[i, j] = x
    sm = w.sum(1, keepdims=True)
    h.w = np.where(sm > 0, w / np.maximum(sm, 1e-9), 0)
    # facial units, blended across the same ancestry mix as the body
    race = {"african": 0.44, "caucasian": 0.36, "asian": 0.20}
    h.unit = {}
    for u in UNITS:
        d = np.zeros_like(b.v)
        for rc, k in race.items():
            i, dd = mh.load_target(f"expression/units/{rc}/{u}")
            d[i] += dd * k
        h.unit[u] = np.stack([d[:, 0], -d[:, 2], d[:, 1]], 1) * s
    return h


def bone(h, name):
    return h.head[h.bones.index(name)]


if __name__ == "__main__":
    h = load()
    for n in ("pelvis", "spine_01", "spine_03", "neck_01", "head", "upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l", "ball_l", "eye_l"):
        print(n, bone(h, n).round(3))
    print("eye r", h.eye_r_l, "unweighted body verts", int((h.w[h.body_verts].sum(1) < 0.5).sum()))
