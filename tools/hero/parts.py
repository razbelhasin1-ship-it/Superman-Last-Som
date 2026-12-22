"""Reusable solid wardrobe parts. Every function returns a dict: v, f, n, col (linear-ish sRGB 0-1),
mr (metallic, roughness), glow. Pieces are built for his left side and mirrored where they pair."""
import numpy as np
from scipy.spatial import ConvexHull
import sdfkit as sk, paint as pt


def part(lo, hi, res, fn, tris, paint, smooth=1, exact=True):
    v, f = sk.mesh_sdf(lo, hi, res, fn, tris, smooth)
    if exact:
        v, n = sk.project(v, fn)
    else:
        n = sk.normals(v, f)
    c, m = paint(v, n)
    return {"v": v, "f": f, "n": n, "col": np.clip(c, 0, 1), "mr": m, "glow": np.zeros(len(v))}


def mirror(p):
    q = {k: (x.copy() if isinstance(x, np.ndarray) else x) for k, x in p.items()}
    q["v"][:, 0] *= -1; q["n"][:, 0] *= -1; q["f"] = q["f"][:, ::-1]
    return q


def pair(p):
    return merge([p, mirror(p)])


def merge(ps):
    o, out = 0, {k: [] for k in ("v", "f", "n", "col", "mr", "glow")}
    for p in ps:
        for k in out:
            out[k].append(p[k] + o if k == "f" else p[k])
        o += len(p["v"])
    return {k: np.concatenate(x) for k, x in out.items()}


def flat(col, metal=0.0, rough=0.6):
    c = pt.srgb(col) if isinstance(col, str) else np.asarray(col)
    def f(v, n):
        return np.tile(c, (len(v), 1)), np.tile([metal, rough], (len(v), 1))
    return f


def mix(c, m, where, col, metal, rough):
    k = np.clip(where, 0, 1)[:, None]
    col = pt.srgb(col) if isinstance(col, str) else np.asarray(col)
    return c * (1 - k) + col * k, m * (1 - k) + np.array([metal, rough]) * k


# ---------------------------------------------------------------- boots

def boot(B, top=0.41, peak=0.055, pad=0.008, sole=0.020, heel=0.012, toe=0.004, tris=2600,
         paint=None, cuff=0.0, shape=None, res=0.0046):
    F = B.field("leg_l")
    ids = B.h.body_verts
    ft = B.smooth[ids[(B.foot_w[ids] > 0.45) & (B.v[ids, 0] > 0)]]
    hull = ConvexHull(ft); eq = hull.equations
    flat_pts = ft[ft[:, 2] < 0.05][:, :2]
    o2 = flat_pts[ConvexHull(flat_pts).vertices]
    calf = B.j("calf_l"); ank = B.j("foot_l")

    def axis_xy(z):
        t = (z - ank[2]) / (calf[2] - ank[2])
        return ank[0] + (calf[0] - ank[0]) * t, ank[1] + (calf[1] - ank[1]) * t + 0.018

    def top_at(p):
        cx, cy = axis_xy(p[..., 2])
        a = np.arctan2(p[..., 0] - cx, -(p[..., 1] - cy))       # 0 = front
        return top + peak * np.maximum(np.cos(a), 0) ** 6 - peak * 0.35 * np.maximum(np.cos(a - np.pi), 0) ** 3

    def fn(p):
        s = p.shape[:-1]
        q = p.reshape(-1, 3)
        h = (q @ eq[:, :3].T + eq[:, 3]).max(1).reshape(s)
        leg = F(p, 0.06) - pad - cuff * np.clip((p[..., 2] - top + 0.09) / 0.09, 0, 1) ** 2
        up = sk.smin(leg, h - 0.006 - toe * np.clip((-p[..., 1] - 0.12) / 0.08, 0, 1), 0.028)
        up = sk.smax(up, p[..., 2] - top_at(p), 0.003)
        up = np.maximum(up, 0.012 - p[..., 2])
        o = sk.polygon2d(p[..., 0], p[..., 1], o2) - 0.0095
        z0 = -sole + heel * np.clip((-p[..., 1] - 0.0) / 0.05, 0, 1) * 0.55
        sl = sk.smax(o, np.maximum(p[..., 2] - 0.013, z0 - p[..., 2]), 0.004)
        d = np.minimum(up, sl)
        return shape(p, d) if shape else d

    def default_paint(v, n):
        c, m = flat("#222B35", 0.0, 0.45)(v, n)
        edge = pt.smooth(0.0105, 0.0075, np.abs(v[:, 2] - top_at(v) + 0.002))
        c, m = mix(c, m, edge, "#F0A32A", 0.75, 0.34)
        c, m = mix(c, m, (v[:, 2] < 0.0145).astype(float), "#33201A", 0.0, 0.7)
        return c, m
    lo = np.array([0.10, -0.26, -sole - 0.012]); hi = np.array([0.31, 0.09, top + max(peak, 0) + 0.03])
    return pair(part(lo, hi, res, fn, tris, paint or default_paint)), top_at


# ---------------------------------------------------------------- forearms

def arm_frame(B):
    S, E, W = B.j("upperarm_l"), B.j("lowerarm_l"), B.j("hand_l")
    ax = (W - E) / np.linalg.norm(W - E)
    out = np.array([1.0, 0.0, 0.25]); out -= ax * (out @ ax); out /= np.linalg.norm(out)
    return S, E, W, ax, out, np.cross(ax, out)


def bracer(B, t0=0.40, t1=0.93, pad=0.0055, spike=0.16, flare=0.006, tris=1500, paint=None, res=0.0036, shape=None):
    F = B.field("arm_l")
    S, E, W, ax, o, side = arm_frame(B)
    L = np.linalg.norm(W - E)

    def coords(p):
        d = p - E
        t = (d @ ax) / L
        a = np.arctan2(d @ side, d @ o)          # 0 = outer edge of the forearm
        return t, a

    def start(a):
        return t0 - spike * np.maximum(np.cos(a), 0) ** 5

    def fn(p):
        t, a = coords(p)
        d = F(p, 0.05) - pad - flare * np.clip((t0 + 0.12 - t) / 0.2, 0, 1.4) ** 2
        d = sk.smax(d, (start(a) - t) * L, 0.002)
        d = sk.smax(d, (t - t1) * L, 0.002)
        return shape(p, d, t, a) if shape else d

    def default_paint(v, n):
        t, a = coords(v)
        c, m = flat("#222B35", 0.0, 0.45)(v, n)
        e = np.minimum(np.abs(t - start(a)), np.abs(t - t1)) * L
        c, m = mix(c, m, pt.smooth(0.0085, 0.006, e), "#F0A32A", 0.75, 0.34)
        return c, m
    lo = np.minimum(E, W) - 0.085; hi = np.maximum(E, W) + 0.085
    return pair(part(lo, hi, res, fn, tris, paint or default_paint)), coords, start


# ---------------------------------------------------------------- waist, neck, chest

def belt(B, z=1.045, drop=0.010, half=0.018, pad=0.0075, tris=1500, paint=None, res=0.0045):
    F = B.field("torso")
    def line(p):
        return z + drop * p[..., 1] / 0.12
    def fn(p):
        return sk.smax(F(p, 0.05) - pad, np.abs(p[..., 2] - line(p)) - half, 0.003)
    def dp(v, n):
        c, m = flat("#33201A", 0.0, 0.42)(v, n)
        e = half - np.abs(v[:, 2] - line(v))
        return mix(c, m, pt.smooth(0.0062, 0.004, e), "#F0A32A", 0.75, 0.34)
    # only the outer shell matters: carve the inside away so it costs no triangles
    def shell(p):
        return np.maximum(fn(p), -(F(p, 0.05) - 0.0005))
    return part([-0.23, -0.19, z - 0.05], [0.23, 0.15, z + 0.05], res, shell, tris, paint or dp)


def plate(B, pts, z_off=0.0, lift=0.0035, thick=0.0045, bevel=0.0018, front=True, tris=900, paint=None,
          res=0.0016, mirror_x=False, field="torso", hole=None):
    """A flat shape cut from metal or leather and laid on the chest or back."""
    F = B.field(field)
    P = np.asarray(pts, float) + [0, z_off]
    s = -1.0 if front else 1.0
    def fn(p):
        x = np.abs(p[..., 0]) if mirror_x else p[..., 0]
        d2 = sk.polygon2d(x, p[..., 2], P)
        if hole is not None:
            d2 = np.maximum(d2, -sk.polygon2d(x, p[..., 2], np.asarray(hole) + [0, z_off]))
        h = F(p, 0.05)
        d = sk.smax(d2, np.abs(h - lift - thick * 0.5) - thick * 0.5, bevel * 2)
        return np.maximum(d, -(p[..., 1] * s) - 0.0)
    xm = np.abs(P[:, 0]).max() + 0.01
    lo = [-xm if mirror_x else P[:, 0].min() - 0.01, -0.19 if front else 0.0, P[:, 1].min() - 0.01]
    hi = [xm if mirror_x else P[:, 0].max() + 0.01, 0.0 if front else 0.16, P[:, 1].max() + 0.01]
    return part(lo, hi, res, fn, tris, paint or flat("#F0A32A", 0.8, 0.3))


def collar(B, base=1.525, top=1.655, front_drop=0.115, gap=0.42, gap_top=0.95, lean=0.22, off=0.013, thick=0.0045,
           tris=1700, paint=None, res=0.0038, point=0.02):
    """Standing collar, open at the throat. gap/gap_top: half opening angle at its base and top."""
    Fh, Ft = B.field("head"), B.field("torso")
    def ang(p):
        return np.arctan2(np.abs(p[..., 0]), -(p[..., 1] + 0.022))
    def rim(p):
        a = ang(p)
        back = pt.smooth(0.5, 2.0, a)
        return top - front_drop * (1 - back) + point * np.exp(-((a - gap_top) / 0.25) ** 2)
    def fn(p):
        a = ang(p)
        z = p[..., 2]
        r = Fh(p, 0.09)
        k = np.clip((z - 1.56) / 0.1, -0.3, 1.2)
        d = np.abs(r - (off + lean * 0.1 * np.maximum(k, 0))) - thick * 0.5
        d = sk.smax(d, z - rim(p), 0.002)
        g = gap + (gap_top - gap) * np.clip((z - base) / (top - base), 0, 1)
        d = sk.smax(d, (g - a) * 0.075, 0.002)
        return np.maximum(d, -(Ft(p, 0.05) + 0.002) * (z < 1.60) - 1.0 * (z >= 1.60))
    def dp(v, n):
        c, m = flat("#2B3642", 0.0, 0.6)(v, n)
        c, m = mix(c, m, (Fh(v, 0.09) < off + lean * 0.1 * np.maximum(np.clip((v[:, 2] - 1.56) / 0.1, -0.3, 1.2), 0)).astype(float), "#E8DCC3", 0.0, 0.6)
        return mix(c, m, pt.smooth(0.006, 0.004, rim(v) - v[:, 2]), "#F0A32A", 0.75, 0.34)
    return part([-0.14, -0.15, base - 0.03], [0.14, 0.13, top + 0.04], res, fn, tris, paint or dp)


def tube(path, r, col, metal=0.0, rough=0.7, res=0.0045, tris=900, r_end=None, ripple=0.0, waves=0.0, squash=None):
    path = np.asarray(path, float)
    n = len(path)
    def fn(p):
        d = np.full(p.shape[:-1], 1e9)
        q = p if squash is None else p
        for i in range(n - 1):
            r0 = r if r_end is None else r + (r_end - r) * abs(2 * i / (n - 1) - 1)
            r1 = r if r_end is None else r + (r_end - r) * abs(2 * (i + 1) / (n - 1) - 1)
            d = np.minimum(d, sk.capsule(q, path[i], path[i + 1], r0, r1))
        if ripple:
            d = d + ripple * np.sin(p[..., 0] * waves + p[..., 2] * waves * 0.7)
        return d
    lo, hi = path.min(0) - r * 1.6, path.max(0) + r * 1.6
    return part(lo, hi, res, fn, tris, flat(col, metal, rough))


def stud(c, axis, r, depth, col="#F0A32A", metal=0.8, rough=0.3, ring=True, inner="#33201A", tris=360, res=0.0016):
    c, axis = np.asarray(c, float), np.asarray(axis, float) / np.linalg.norm(axis)
    def fn(p):
        d = sk.cylinder(p, c, axis, r, depth)
        d = sk.smax(d, sk.ellipsoid(p, c - axis * depth * 1.2, (r * 1.35,) * 3), 0.002)
        if ring:
            d = np.maximum(d, -sk.torus(p, c + axis * depth * 0.95, axis, r * 0.62, r * 0.09))
        return d
    def paint(v, n):
        cc, m = flat(col, metal, rough)(v, n)
        if ring:
            dd = v - c
            rad = np.linalg.norm(dd - (dd @ axis)[:, None] * axis, axis=1)
            cc, m = mix(cc, m, pt.smooth(r * 0.58, r * 0.52, rad), inner, 0.1, 0.4)
        return cc, m
    return part(c - r * 1.5 - 0.004, c + r * 1.5 + 0.004, res, fn, tris, paint)
