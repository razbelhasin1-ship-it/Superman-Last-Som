"""Build the shared hero parts: head, eyes, hands, curls, skeleton. Suits come from build_suit.py.

python tools/hero/build_hero.py [--size 2048]"""
import argparse, json, os, subprocess, sys
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from common import meshio as mio
import garment as gm, head as hh, paint as pt, parts as pa, sdfkit as sk
from textures import import_file

OUT = os.path.join(ROOT, "assets/hero")
TMP = os.path.join(ROOT, "build/mesh")


def surface(name, m, w, material="", blend=(), uv=True):
    """Common arrays of a skinned surface in Godot space. m holds Blender-space data, faces CCW outside."""
    v, n = mio.to_godot(m["v"]), mio.to_godot(m["n"])
    f = m["f"][:, [0, 2, 1]]                               # Godot front faces are clockwise
    bi, bw = mio.top4(w)
    s = {"name": name, "material": material, "vertex": v, "normal": n, "bones": bi, "weights": bw, "index": f.reshape(-1)}
    if uv and "uv" in m:
        t = np.c_[m["uv"][:, 0], 1 - m["uv"][:, 1]]
        s["uv"] = t
        s["tangent"] = mio.tangents(v, n, t, m["f"])
    if blend:
        s["blend"] = [(v + mio.to_godot(d), mio.to_godot(nn)) for d, nn in blend]
    return s


def unique_corners(v_ids, uv):
    key = np.c_[v_ids.reshape(-1), np.round(uv.reshape(-1, 2) * 65536).astype(np.int64)]
    u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return u[:, 0].astype(int), uv.reshape(-1, 2)[first], inv.reshape(-1, 3)


def blended_normals(V, tris, deltas, ids):
    out = []
    for d in deltas:
        q = V.copy(); q[d[0]] += d[1]
        out.append(sk.normals(q, tris)[ids])
    return out


def skeleton(h):
    P = mio.to_godot(h.head)
    return {"bones": [{"name": n, "parent": p, "pos": [round(float(x), 5) for x in (P[i] - (P[p] if p >= 0 else 0))]}
                      for i, (n, p) in enumerate(zip(h.bones, h.parent))]}


def helper(h, name):
    b = h.base
    tri = gm.tri_faces([b.faces[i] for i in b.group_faces(name)])
    ids, inv = np.unique(tri, return_inverse=True)
    return ids, inv.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--size", type=int, default=2048); ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    B = gm.Body(); h = B.h
    jobs = []
    if not a.only or "skeleton" in a.only:
        json.dump(skeleton(h), open(OUT + "/skeleton.json", "w"))
    if not a.only or "head" in a.only:
        H = hh.Head(B, a.size)
        col, rough, hgt = H.paint()
        nm = pt.normal_from_height(hgt, H.mu, H.mv)
        r = H.r
        pt.save_rgb(OUT + "/head_albedo.png", r.fill(col), r.fill(np.clip(1 - H.hair_mask, 0, 1)))
        pt.save_rgb(OUT + "/head_normal.png", r.fill(nm) * 0.5 + 0.5)
        ids, uv, f = unique_corners(H.tri, H.uv)
        n = B.n[ids]
        m = {"v": B.v[ids], "n": n, "uv": uv, "f": f}
        D = hh.shapes(B, np.arange(len(B.v)))
        # normals of the deformed face, computed on the welded mesh
        N0 = B.n
        bl = []
        for k, d in D.items():
            nn = sk.normals(B.v + d, B.tris)
            bl.append((d[ids], nn[ids]))
        rough_v = None
        surf = [surface("skin", m, B.w[ids], "res://assets/hero/skin.tres", bl)]
        # lashes
        L = {"v": [], "n": [], "f": [], "uv": []}; lid = []
        o = 0
        for s in "lr":
            for k in (1, 2):
                i, ff = helper(h, f"helper-{s}-eyelashes-{k}")
                L["v"].append(h.v[i]); L["n"].append(sk.normals(h.v[i], ff)); L["f"].append(ff + o); lid.append(i); o += len(i)
        lid = np.concatenate(lid); m = {k: np.concatenate(L[k]) for k in ("v", "n", "f")}
        hw = np.zeros((len(lid), len(h.bones)), np.float32); hw[:, B.bi["head"]] = 1
        surf.append(surface("lashes", m, hw, "res://assets/hero/lashes.tres", [(d[lid], m["n"]) for d in D.values()]))
        # teeth and tongue: vertex colour
        M = {"v": [], "n": [], "f": [], "c": []}; mid_ = []; o = 0
        for g, c in (("helper-upper-teeth", "#E9E0CC"), ("helper-lower-teeth", "#DDD3BD"), ("helper-tongue", "#A0524C")):
            i, ff = helper(h, g)
            M["v"].append(h.v[i]); M["n"].append(sk.normals(h.v[i], ff)); M["f"].append(ff + o); mid_.append(i)
            M["c"].append(np.tile([*pt.srgb(c), 1.0], (len(i), 1))); o += len(i)
        ids2 = np.concatenate(mid_); m = {k: np.concatenate(M[k]) for k in ("v", "n", "f")}
        hw = np.zeros((len(ids2), len(h.bones)), np.float32); hw[:, B.bi["head"]] = 1
        s = surface("mouth", m, hw, "res://assets/hero/mouth.tres", [(d[ids2], m["n"]) for d in D.values()])
        s["color"] = np.concatenate(M["c"]); surf.append(s)
        # beard and brow shells
        surf.append(fuzz(B, H, D))
        mio.write(TMP + "/hero_head.whm", surf, list(hh.SHAPES), lods=False, compress=False)
        jobs += [TMP + "/hero_head.whm", "res://assets/hero/hero_head.res"]
    if not a.only or "eyes" in a.only:
        mio.write(TMP + "/hero_eyes.whm", eyes(B), compress=False); jobs += [TMP + "/hero_eyes.whm", "res://assets/hero/hero_eyes.res"]
    if not a.only or "hair" in a.only:
        m = hh.curl_shells(B)
        s = surface("hair", m, head_weights(B, len(m["v"])), "res://assets/hero/curls.tres"); s.pop("tangent")
        s["uv"], s["uv2"], s["color"] = m["uv"], m["u2"], m["c"]
        mio.write(TMP + "/hair_curls.whm", [s])
        pt.save_rgb(OUT + "/curls.png", hh.curl_texture()); import_file(OUT + "/curls.png", mode=2, hq=True)
        jobs += [TMP + "/hair_curls.whm", "res://assets/hero/hair_curls.res"]
    if not a.only or "hands" in a.only:
        mio.write(TMP + "/hero_hands.whm", [hands(B, a.size // 2)], lods=True); jobs += [TMP + "/hero_hands.whm", "res://assets/hero/hero_hands.res"]
    if jobs:
        subprocess.run(["godot", "--headless", "--path", ROOT, "--script", "tools/godot/build_mesh.gd", "--", *jobs], check=True)


def head_weights(B, n):
    w = np.zeros((n, len(B.h.bones)), np.float32); w[:, B.bi["head"]] = 1
    return w


def trim_surface(name, m, w, material):
    """Vertex-coloured solids: COLOR = sRGB + glow, UV = metallic, roughness."""
    s = surface(name, m, w, material, uv=False)
    s["color"] = np.c_[m["col"], m["glow"]]
    s["uv"] = m["mr"]
    return s


def fuzz(B, H, D, layers=6, length=0.0046):
    """Short hair grown as shells from the skin of the jaw and brows."""
    v, n = B.v, B.n
    bf = np.clip(hh.beard_field(v) / 0.012, -1, 1)
    tri = H.tri
    face_ok = (v[tri][..., 1].mean(1) < 0.02) & (B.h.base.vt is not None)
    lips = np.zeros(len(v)); lm = hh.lip_mask(); S = lm.shape[0]
    q = H.tuv.reshape(-1, 2); val = lm[np.clip(((1 - q[:, 1]) * S).astype(int), 0, S - 1), np.clip((q[:, 0] * S).astype(int), 0, S - 1)]
    np.maximum.at(lips, tri.reshape(-1), val)
    dens = np.clip(bf * 1.2 + 0.15, 0, 1) * (1 - np.clip(lips * 1.6, 0, 1))
    ax = np.abs(v[:, 0]); t = (ax - 0.0125) / 0.0415
    lx, lz = H.brow_line(np.clip(t, 0, 1))
    br = 0.8 * np.clip(1.2 - np.abs(v[:, 2] - lz) / 0.0050, 0, 1) * ((t > -0.12) & (t < 1.12)) * (v[:, 1] < -0.06)
    dens = np.maximum(dens, br)
    isl = H.island == 0
    sel = (dens[tri].max(1) > 0.02) & face_ok & isl & (n[tri][..., 1].mean(1) < 0.35)
    ids, uv, f = unique_corners(tri[sel], H.uv[sel])
    len_ = np.where(br[ids] > 0.3, 0.22, 1.0) * length * (0.55 + 0.45 * np.clip(dens[ids], 0, 1))
    comb = np.stack([v[ids][:, 0] * 0.6, np.full(len(ids), 0.0), np.full(len(ids), -1.0)], 1)      # beard lies down
    out = {k: [] for k in ("v", "n", "uv", "f", "c", "u2")}
    o = 0
    for k in range(1, layers + 1):
        s = k / layers
        d = n[ids] * (len_ * s)[:, None] + comb * (len_ * 0.42 * s * s * np.where(br[ids] > 0.3, 0.1, 1))[:, None]
        out["v"].append(v[ids] + d); out["n"].append(n[ids]); out["uv"].append(uv); out["f"].append(f + o)
        out["c"].append(np.c_[np.tile(hh.HAIR, (len(ids), 1)), dens[ids]]); out["u2"].append(np.c_[np.full(len(ids), s), np.zeros(len(ids))])
        o += len(ids)
    allid = np.tile(ids, layers)
    m = {k: np.concatenate(out[k]) for k in ("v", "n", "uv", "f")}
    s = surface("fuzz", m, B.w[allid], "res://assets/hero/fuzz.tres", [(d[allid], m["n"]) for d in D.values()])
    s.pop("tangent")
    s["color"] = np.concatenate(out["c"]); s["uv2"] = np.concatenate(out["u2"])
    return s


def eyes(B, seg=20, rings=14):
    """Two eyeballs with a cornea bulge. UV is the planar view from the front, centred on the pupil."""
    out = []
    for s in "lr":
        c = B.j("eye_" + s); r = getattr(B.h, "eye_r_" + s) * 0.985
        v, n, uv = [], [], []
        for i in range(rings + 1):
            t = (i / rings) ** 1.25 * np.pi * 0.62                 # only the front is ever seen
            for j in range(seg):
                p = j / seg * 2 * np.pi
                d = np.array([np.sin(t) * np.cos(p), -np.cos(t), np.sin(t) * np.sin(p)])
                bul = 1 + 0.085 * np.exp(-(t / 0.42) ** 4)
                v.append(c + d * r * bul); n.append(d); uv.append([0.5 + 0.5 * np.sin(p + np.pi * 0) * t / 1.2 * 0 + 0.5 * np.cos(p) * t / 1.2, 0.5 + 0.5 * np.sin(p) * t / 1.2])
        f = []
        for i in range(rings):
            for j in range(seg):
                a, b = i * seg + j, i * seg + (j + 1) % seg
                f += [(a, b, b + seg), (a, b + seg, a + seg)]
        m = {"v": np.array(v), "n": np.array(n), "uv": np.array(uv), "f": np.array(f)}
        fa = np.cross(m["v"][m["f"][:, 1]] - m["v"][m["f"][:, 0]], m["v"][m["f"][:, 2]] - m["v"][m["f"][:, 0]])
        flip = (fa * m["n"][m["f"][:, 0]]).sum(1) < 0
        m["f"][flip] = m["f"][flip][:, [0, 2, 1]]
        w = np.zeros((len(v), len(B.h.bones)), np.float32); w[:, B.bi["eye_" + s]] = 1
        q = surface("eye_" + s, m, w, "res://assets/hero/eye.tres"); q.pop("tangent"); out.append(q)
    return out


def hands(B, size):
    """Left hand reduced for mobile, mirrored to the right; both share one texture."""
    import bpy
    t = B.tris
    S, E, W = B.j("upperarm_l"), B.j("lowerarm_l"), B.j("hand_l")
    at = ((B.v - E) @ (W - E)) / ((W - E) @ (W - E))
    ok = (B.v[:, 0] > 0.3) & (at > 0.70)
    body = np.zeros(len(B.v), bool); body[B.h.body_verts] = True
    sel = (ok & body)[t].all(1)
    tri, tuv = t[sel], B.tuv[sel]
    # keep the wrist part of the arm island and the hand island in one square
    hand_isl = (tuv[..., 1].max(1) < 0.20)
    uv = tuv.copy()
    a = tuv[hand_isl].reshape(-1, 2); lo, hi = a.min(0), a.max(0)
    k = 0.80 / max(hi - lo)
    uv[hand_isl] = (tuv[hand_isl] - lo) * k + 0.01
    a = tuv[~hand_isl].reshape(-1, 2); lo2, hi2 = a.min(0), a.max(0)
    k2 = min(0.98 / (hi2 - lo2).max(), 0.165 / (hi2 - lo2).min())
    q = (tuv[~hand_isl] - lo2)
    if (hi2 - lo2)[0] > (hi2 - lo2)[1]:
        uv[~hand_isl] = q * k2 + [0.01, 0.825]
    else:
        uv[~hand_isl] = q[..., ::-1] * k2 + [0.01, 0.825]
    r = pt.Raster(uv, size)
    P = r.fill(r.attr(B.v[tri])).astype(np.float32)
    old = r.fill(r.attr(tuv))
    from PIL import Image
    nail = np.asarray(Image.open(hh.MASKS % "fingernails").convert("L"), np.float32) / 255
    HH, WW = nail.shape
    nail = ndi.map_coordinates(ndi.gaussian_filter(nail, 1.2), [(1 - old[..., 1]) * HH - 0.5, old[..., 0] * WW - 0.5], order=1, mode="nearest")
    col = np.tile(hh.SKIN, (size, size, 1)).astype(np.float32)
    n1, n2 = pt.noise3(P, 40, 31), pt.noise3(P, 160, 33)
    col *= (1 + 0.05 * n1 + 0.04 * n2)[..., None]
    hgt = 0.05 * pt.noise3(P, 900, 35, 2)
    def tint(m, c, k):
        nonlocal col
        col = col * (1 - (m * k)[..., None]) + pt.srgb(c).astype(np.float32) * (m * k)[..., None]
    for b in ("index", "middle", "ring", "pinky", "thumb"):
        for j, rr in ((1, 0.013), (2, 0.010), (3, 0.008)):
            c = B.j(f"{b}_0{j}_l")
            d = np.exp(-(np.linalg.norm(P - c, axis=-1) / rr) ** 2)
            tint(d, "#7E4C34", 0.38)
            ax = B.j(f"{b}_0{min(j + 1, 3)}_l") - B.j(f"{b}_0{max(j - 1, 1)}_l"); ax /= np.linalg.norm(ax)
            s = (P - c) @ ax
            hgt += d * 0.16 * np.sin(s * 2 * np.pi / 0.0026)
    N = r.fill(r.attr(B.n[tri]))
    palm = pt.smooth(0.15, 0.75, -(N @ np.array([0.45, 0.25, 0.86])))
    tint(palm, "#BB8361", 0.55)
    tint(np.clip(nail, 0, 1), "#C29278", 0.8)
    tu, tb = pt.tangent_frames(B.v[tri], B.n[tri], uv)
    mu = r.fill(np.where(r.mask, (np.linalg.norm(tu, axis=1) / size * 1000)[r.tri], 0)); mv = r.fill(np.where(r.mask, (np.linalg.norm(tb, axis=1) / size * 1000)[r.tri], 0))
    pt.save_rgb(OUT + "/hand_albedo.png", r.fill(np.clip(col, 0, 1)), np.ones((size, size)))
    pt.save_rgb(OUT + "/hand_normal.png", r.fill(pt.normal_from_height(hgt, mu, mv)) * 0.5 + 0.5)
    ids, uv1, f = unique_corners(tri, uv)
    m = reduce_uv(B.v[ids], f, uv1, 2100)
    m["n"] = weld_normals(m["v"], m["f"])
    w = sk.Skinner(B.v, B.w, np.nonzero(ok & body)[0])(m["v"])
    w[:, [i for i, n in enumerate(B.h.bones) if n.endswith("_r")]] = 0
    mir = {"v": m["v"] * [-1, 1, 1], "n": m["n"] * [-1, 1, 1], "uv": m["uv"], "f": m["f"][:, ::-1]}
    wr = w.copy()
    for i, nme in enumerate(B.h.bones):
        if nme.endswith("_l"):
            j = B.h.bones.index(nme[:-2] + "_r"); wr[:, j] = w[:, i]; wr[:, i] = 0
    al, ar = surface("hands", m, w, "res://assets/hero/hands.tres"), surface("hands", mir, wr, "")
    o = len(al["vertex"])
    for k in ("vertex", "normal", "uv", "tangent", "bones", "weights"):
        al[k] = np.concatenate([al[k], ar[k]])
    al["index"] = np.concatenate([al["index"], ar["index"] + o])
    return al


def weld_normals(v, f):
    key = np.round(v * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    vv = np.zeros((inv.max() + 1, 3)); vv[inv] = v
    return sk.normals(vv, inv[f])[inv]


def reduce_uv(v, f, uv, target):
    """Collapse decimation that respects UV seams."""
    import bpy
    key = np.round(v * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    me = bpy.data.meshes.new("r"); me.from_pydata(v[first].tolist(), [], inv[f].tolist())
    l = me.uv_layers.new(); l.data.foreach_set("uv", uv[f.reshape(-1)].reshape(-1))
    o = bpy.data.objects.new("r", me); bpy.context.scene.collection.objects.link(o)
    d = o.modifiers.new("d", "DECIMATE"); d.ratio = min(1.0, target / len(f)); d.delimit = {"UV"}
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles()
    nv = np.empty(len(e.vertices) * 3); e.vertices.foreach_get("co", nv); nv = nv.reshape(-1, 3)
    lt = np.empty(len(e.loop_triangles) * 3, np.int32); e.loop_triangles.foreach_get("loops", lt)
    lv = np.empty(len(e.loops), np.int32); e.loops.foreach_get("vertex_index", lv)
    lu = np.empty(len(e.loops) * 2); e.uv_layers[0].data.foreach_get("uv", lu); lu = lu.reshape(-1, 2)
    ids, uu, ff = unique_corners(lv[lt].reshape(-1, 3), lu[lt].reshape(-1, 3, 2))
    out = {"v": nv[ids].copy(), "uv": uu, "f": ff}
    bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    return out


if __name__ == "__main__":
    main()
