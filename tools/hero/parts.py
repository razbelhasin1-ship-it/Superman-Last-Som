"""Reusable solid wardrobe parts.

A part is a dict: v, n, f, col (sRGB 0-1), mr (metallic, roughness), glow. Pieces that pair are built
for his left side and mirrored. Two ways to build one:
  * solid(): a signed-distance shape around the body, for boots, bracers, plates;
  * sheet() / sweep(): clean quad strips, for belts, collars, lapels, straps, cords.
Colour borders are cut into the mesh (regions), so trims stay crisp at any distance."""
import numpy as np
from scipy.spatial import ConvexHull
import garment as gm, sdfkit as sk, paint as pt

SAFF, BAR, SLATE, INK = "#F0A32A", "#33201A", "#2B3642", "#222B35"


def ink(c, metal=0.0, rough=0.6, glow=0.0):
    c = pt.srgb(c) if isinstance(c, str) else np.asarray(c, float)
    return np.array([*c, metal, rough, glow])


LEATHER = lambda c: ink(c, 0.0, 0.45)
METAL = lambda c=SAFF: ink(c, 0.85, 0.32)


def labelled(m, lab, pal):
    """Give every face its palette entry; vertices are split only along colour borders."""
    f = m["f"]
    key = f.reshape(-1).astype(np.int64) * 64 + np.repeat(lab, 3)
    u, inv = np.unique(key, return_inverse=True)
    i, l = u // 64, u % 64
    pal = np.stack(pal)
    return {"v": m["v"][i], "n": m["n"][i], "f": inv.reshape(-1, 3), "col": pal[l, :3], "mr": pal[l, 3:5], "glow": pal[l, 5]}


def regions(m, base, regs):
    """regs: [(g, ink)] painted in order wherever g(v) < 0."""
    lab = np.zeros(len(m["f"]), int)
    pal = [base]
    for g, c in regs:
        old = lab
        m = dict(m, lab=np.zeros(len(m["v"])))
        # remember labels through the cut by cutting each label separately
        parts, labs = [], []
        r = g(m["v"])
        for l in np.unique(old):
            s = gm.subset(dict(m, g=r), old == l)
            q, inside = gm.cut(s, s["g"])
            parts.append(q); labs.append(np.where(inside, len(pal), l))
        o = 0
        out = {k: [] for k in parts[0]}
        for q in parts:
            for k in out:
                out[k].append(q[k] + o if k == "f" else q[k])
            o += len(q["v"])
        m = {k: np.concatenate(x) for k, x in out.items() if k not in ("lab", "g")}
        lab = np.concatenate(labs)
        pal.append(c)
    return labelled(m, lab, pal)


def solid(lo, hi, res, fn, tris, base, regs=(), smooth=1, exact=True):
    v, f = sk.mesh_sdf(lo, hi, res, fn, tris, smooth)
    if exact:
        v, n = sk.project(v, fn)
    else:
        n = sk.normals(v, f)
    return regions({"v": v, "n": n, "f": f}, base, list(regs))


def mirror(p):
    q = {k: x.copy() for k, x in p.items()}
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


# ---------------------------------------------------------------- strips and tubes

def wrap(F, c, d, off, r0=0.015, r1=0.32, n=110):
    """Walk in from far away along rays c + r*d and stop where the body field equals off."""
    c, d = np.broadcast_arrays(np.asarray(c, float), np.asarray(d, float))
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    r = np.linspace(r1, r0, n)
    p = c[..., None, :] + d[..., None, :] * r[:, None]
    g = F(p, 0.12) - np.asarray(off, float)[..., None] if np.ndim(off) else F(p, 0.12) - off
    hit = g < 0
    i = np.where(hit.any(-1), hit.argmax(-1), n - 1)
    i = np.maximum(i, 1)
    a, b = np.take_along_axis(g, (i - 1)[..., None], -1)[..., 0], np.take_along_axis(g, i[..., None], -1)[..., 0]
    t = np.clip(a / np.where(np.abs(a - b) < 1e-9, 1e-9, a - b), 0, 1)
    rr = r[i - 1] + (r[i] - r[i - 1]) * t
    return c + d * rr[..., None]


def wrap_out(F, c, d, off, r0=0.02, r1=0.20, n=90):
    """Walk outwards from inside the body and stop at the first point where the field reaches off."""
    c, d = np.broadcast_arrays(np.asarray(c, float), np.asarray(d, float))
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    r = np.linspace(r0, r1, n)
    g = F(c[..., None, :] + d[..., None, :] * r[:, None], 0.12) - off
    hit = g > 0
    i = np.maximum(np.where(hit.any(-1), hit.argmax(-1), n - 1), 1)
    a, b = np.take_along_axis(g, (i - 1)[..., None], -1)[..., 0], np.take_along_axis(g, i[..., None], -1)[..., 0]
    t = np.clip(-a / np.where(np.abs(b - a) < 1e-9, 1e-9, b - a), 0, 1)
    return c + d * (r[i - 1] + (r[i] - r[i - 1]) * t)[..., None]


def relax(G, it=2, closed=True):
    """Even out a strip along its length."""
    for _ in range(it):
        a, b = np.roll(G, 1, 0), np.roll(G, -1, 0)
        if not closed:
            a[0], b[-1] = G[0], G[-1]
        G = G * 0.5 + (a + b) * 0.25
    return G


def sheet(G, t, paint, closed=False, flip=False, inside=None, crown=0.0):
    """A strip with thickness. G is (along, across, 3). paint: list of (upto, ink) across 0..1, or a
    function (u, v) -> ink. inside: ink of the back face. crown: extra bulge in the middle."""
    nu, nv = G.shape[:2]
    if closed:
        du = np.roll(G, -1, 0) - np.roll(G, 1, 0)
    else:
        du = np.gradient(G, axis=0)
    dv = np.gradient(G, axis=1)
    N = np.cross(du, dv)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    if flip:
        N = -N
    v = np.linspace(0, 1, nv)
    tt = np.broadcast_to(t, (nu, nv)) if np.ndim(t) else np.full((nu, nv), t)
    O = G + N * (tt * 0.5 + crown * (1 - (2 * v - 1) ** 2))[..., None]
    I = G - N * (tt * 0.5)[..., None]
    pal, lab = [], []
    V, NN, F, L = [], [], [], []
    def ink_id(c):
        for i, p in enumerate(pal):
            if np.array_equal(p, c):
                return i
        pal.append(c)
        return len(pal) - 1
    vb = v if callable(paint) else v
    def col(iu, iv):
        if callable(paint):
            return paint((iu + 0.5) / max(nu if closed else nu - 1, 1), (vb[iv] + vb[iv + 1]) * 0.5)
        m = (vb[iv] + vb[iv + 1]) * 0.5
        for up, c in paint:
            if m <= up:
                return c
        return paint[-1][1]
    ring = nu if closed else nu - 1
    base = 0
    for surf, nrm, inner in ((O, N, False), (I, -N, True)):
        V.append(surf.reshape(-1, 3)); NN.append(nrm.reshape(-1, 3))
        for i in range(ring):
            j = (i + 1) % nu
            for k in range(nv - 1):
                a, b, c, d = i * nv + k, j * nv + k, j * nv + k + 1, i * nv + k + 1
                q = [(a, b, c), (a, c, d)]
                if inner != flip:
                    q = [(x, z, y) for x, y, z in q]
                F += [(base + x, base + y, base + z) for x, y, z in q]
                L += [ink_id(inside if inner and inside is not None else col(i, k))] * 2
        base += nu * nv
    # rounded rims
    def rim(ids, out, colr):
        nonlocal base
        Oe, Ie = O.reshape(-1, 3)[ids], I.reshape(-1, 3)[ids]
        No = N.reshape(-1, 3)[ids]
        mid = (Oe + Ie) * 0.5 + out * (np.linalg.norm(Oe - Ie, axis=1, keepdims=True) * 0.42)
        n = len(ids)
        V.append(np.concatenate([Oe, mid, Ie]))
        s = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        NN.append(np.concatenate([s(No * 0.7 + out), s(out), s(-No * 0.7 + out)]))
        m = n if closed and colr[1] else n - 1
        for i in range(m):
            j = (i + 1) % n
            for r in (0, 1):
                a, b, c, d = base + r * n + i, base + r * n + j, base + (r + 1) * n + j, base + (r + 1) * n + i
                fa = np.cross(V[-1][r * n + j] - V[-1][r * n + i], V[-1][(r + 1) * n + j] - V[-1][r * n + i])
                q = [(a, b, c), (a, c, d)] if fa @ out[i] > 0 else [(a, c, b), (a, d, c)]
                F.extend(q); L.extend([ink_id(colr[0](i))] * 2)
        base += 3 * n
    idx = np.arange(nu * nv).reshape(nu, nv)
    un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    clampi = lambda i: min(i, ring - 1)
    rim(idx[:, 0], -un(dv[:, 0]), (lambda i: col(clampi(i), 0), True))
    rim(idx[:, -1], un(dv[:, -1]), (lambda i: col(clampi(i), nv - 2), True))
    if not closed:
        rim(idx[0], -un(du[0]), (lambda k: col(0, min(k, nv - 2)), False))
        rim(idx[-1], un(du[-1]), (lambda k: col(ring - 1, min(k, nv - 2)), False))
    return labelled({"v": np.concatenate(V), "n": np.concatenate(NN), "f": np.array(F)}, np.array(L), pal)


def sweep(path, r, c, sides=8, closed=False, squash=1.0, up=(0, 0, 1), caps=True, r_fn=None):
    """A tube along a path. r_fn(t, a) scales the radius for ripples and twists."""
    P = np.asarray(path, float)
    n = len(P)
    T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    A = np.cross(T, np.asarray(up, float)); A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    B = np.cross(A, T)
    a = np.arange(sides) / sides * 2 * np.pi
    R = np.broadcast_to(np.asarray(r, float), (n,))
    tt = np.linspace(0, 1, n)
    k = r_fn(tt[:, None], a[None]) if r_fn else np.ones((n, sides))
    D = A[:, None] * np.cos(a)[:, None] + B[:, None] * (np.sin(a) * squash)[:, None]
    V = P[:, None] + D * (R[:, None] * k)[..., None]
    N = A[:, None] * np.cos(a)[:, None] * squash + B[:, None] * np.sin(a)[:, None]
    N = N / np.linalg.norm(N, axis=-1, keepdims=True)
    f = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        for s in range(sides):
            q = (s + 1) % sides
            f += [(i * sides + s, i * sides + q, j * sides + q), (i * sides + s, j * sides + q, j * sides + s)]
    v, nn = V.reshape(-1, 3), N.reshape(-1, 3)
    fa = np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]])
    if fa @ nn[f[0][0]] < 0:
        f = [(x, z, y) for x, y, z in f]
    if caps and not closed:
        for e, i in ((0, 0), (1, n - 1)):
            o = len(v)
            d = T[i] * (1 if e else -1)
            v = np.concatenate([v, V[i], (P[i] + d * R[i] * 0.45)[None]]); nn = np.concatenate([nn, np.tile(d, (sides + 1, 1))])
            for s in range(sides):
                q = (o + s, o + (s + 1) % sides, o + sides)
                fa = np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[0]])
                f.append(q if fa @ d > 0 else (q[0], q[2], q[1]))
    f = np.array(f)
    return labelled({"v": v, "n": nn, "f": f}, np.zeros(len(f), int), [c])


def disc(c, axis, r, depth, col=None, inner=None, rings=(1.0, 0.86, 0.66, 0.58), seg=18, dome=0.25):
    """A stud, button or boss turned on a lathe: outer rim, groove, domed centre."""
    col = METAL() if col is None else col
    inner = ink(BAR, 0.1, 0.4) if inner is None else inner
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    A = np.cross(ref, axis); A /= np.linalg.norm(A)
    B = np.cross(axis, A)
    prof = [(rings[0], -1.0, col), (rings[0], 0.7, col), (rings[1], 1.0, col), (rings[2], 1.0, col), (rings[3], 0.55, inner),
            (rings[3] * 0.55, 0.55 + dome, inner), (0.0, 0.62 + dome, inner)]
    return lathe(np.asarray(c, float), axis, A, B, [(p[0] * r, p[1] * depth, p[2]) for p in prof], seg)


def lathe(c, axis, A, B, prof, seg):
    a = np.arange(seg) / seg * 2 * np.pi
    ring = A * np.cos(a)[:, None] + B * np.sin(a)[:, None]
    v, n, f, lab, pal = [], [], [], [], []
    for i in range(len(prof) - 1):
        (r0, h0, c0), (r1, h1, c1) = prof[i], prof[i + 1]
        nr, nh = h1 - h0, r0 - r1
        l = max(np.hypot(nr, nh), 1e-9)
        nn = ring * (nr / l) + axis * (nh / l)
        o = len(v) * seg
        v += [c + ring * r0 + axis * h0, c + ring * r1 + axis * h1]; n += [nn, nn]
        for s in range(seg):
            q = (s + 1) % seg
            t = [(o + s, o + q, o + seg + q), (o + s, o + seg + q, o + seg + s)]
            f += t; lab += [len(pal)] * 2
        pal.append(c1)
    v, n, f = np.concatenate(v), np.concatenate(n), np.array(f)
    fa = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(fa, axis=1)
    bad = (fa * n[f[:, 0]]).sum(1) < 0
    f[bad] = f[bad][:, [0, 2, 1]]
    keep = area > 1e-12
    return labelled({"v": v, "n": n, "f": f[keep]}, np.array(lab)[keep], pal)


# ---------------------------------------------------------------- where things sit on him

def neck_ring(B, n=48, off=0.004, z=1.553, slope=0.50, y0=-0.025, field="torso", a0=0.0):
    """Points around the base of the neck, starting at the throat and running to his left."""
    a = a0 + np.arange(n) / n * 2 * np.pi
    c = np.array([0, y0, z])
    d = np.stack([np.sin(a), -np.cos(a), -np.cos(a) * slope], -1)
    return wrap_out(B.field(field), c, d, off), a


def neckline(z=1.552, slope=0.50, y0=-0.025, v=0.0, vw=0.05):
    """Keep-function for Layer.export: below the neck plane, with an optional V at the throat."""
    def g(p):
        front = pt.smooth(0.0, -0.05, p[:, 1])
        dip = v * np.clip(1 - np.abs(p[:, 0]) / vw, 0, 1) * front
        d = p[:, 2] - (z + slope * (p[:, 1] - y0)) + dip
        return np.where(np.abs(p[:, 0]) < 0.2, d, -0.05)
    return g


def wrist_cut(B, t=0.92):
    E, W = B.j("lowerarm_l"), B.j("hand_l")
    ax = W - E; L = np.linalg.norm(ax); ax = ax / L
    def g(p):
        q = p * [1, 1, 1]; q[:, 0] = np.abs(q[:, 0])
        return np.where(q[:, 0] > 0.30, (q - E) @ ax - t * L, -0.05)
    return g


def sleeve_cut(B, t):
    """Trim the arms at t on the shoulder(0) - elbow(1) - wrist(2) scale."""
    S, E, W = B.j("upperarm_l"), B.j("lowerarm_l"), B.j("hand_l")
    a, b = (S, E) if t <= 1 else (E, W)
    k = t if t <= 1 else t - 1
    ax = b - a; L = np.linalg.norm(ax); ax = ax / L
    def g(p):
        q = p.copy(); q[:, 0] = np.abs(q[:, 0])
        side = np.clip((q[:, 0] - 0.165) / 0.03, 0, 1) * (q[:, 2] > 1.12)
        return np.where(side > 0, (q - a) @ ax - k * L, -0.05)
    return g


def hem_cut(z, tilt=0.0):
    """Trim the legs at height z."""
    return lambda p: np.where(p[:, 2] < 0.95, z + tilt * p[:, 1] - p[:, 2], -0.05)


# ---------------------------------------------------------------- boots

def boot(B, top=0.41, peak=0.055, pad=0.008, sole=0.020, heel=0.012, toe=0.004, tris=2400, base=None, regs=None,
         cuff=0.0, shape=None, res=0.0050, trim=METAL(), sole_ink=None, dip=0.35, band=0.0065, width=0.0095, sole_h=0.0135):
    F = B.field("leg_l")
    ids = B.h.body_verts
    ft = B.smooth[ids[(B.foot_w[ids] > 0.45) & (B.v[ids, 0] > 0)]]
    eq = ConvexHull(ft).equations
    flat_pts = ft[ft[:, 2] < 0.05][:, :2]
    o2 = flat_pts[ConvexHull(flat_pts).vertices]
    calf, ank = B.j("calf_l"), B.j("foot_l")

    def axis_xy(z):
        t = (z - ank[2]) / (calf[2] - ank[2])
        return ank[0] + (calf[0] - ank[0]) * t, ank[1] + (calf[1] - ank[1]) * t + 0.018

    def top_at(p):
        cx, cy = axis_xy(p[..., 2])
        a = np.arctan2(p[..., 0] - cx, -(p[..., 1] - cy))       # 0 = front
        return top + peak * np.maximum(np.cos(a), 0) ** 6 - peak * dip * np.maximum(np.cos(a - np.pi), 0) ** 3

    def fn(p):
        s = p.shape[:-1]
        q = p.reshape(-1, 3)
        h = np.full(len(q), 0.05)
        low = q[:, 2] < 0.17
        h[low] = (q[low] @ eq[:, :3].T + eq[:, 3]).max(1)
        h = h.reshape(s)
        leg = F(p, 0.06) - pad - cuff * np.clip((p[..., 2] - top + 0.09) / 0.09, 0, 1) ** 2
        up = sk.smin(leg, h - 0.006 - toe * np.clip((-p[..., 1] - 0.12) / 0.08, 0, 1), 0.028)
        up = sk.smax(up, p[..., 2] - top_at(p), 0.003)
        up = np.maximum(up, 0.012 - p[..., 2])
        o = sk.polygon2d(p[..., 0], p[..., 1], o2) - width
        z0 = -sole + heel * np.clip((-p[..., 1]) / 0.05, 0, 1) * 0.55
        sl = sk.smax(o, np.maximum(p[..., 2] - sole_h, z0 - p[..., 2]), 0.004)
        d = np.minimum(up, sl)
        return shape(p, d) if shape else d

    rg = []
    if trim is not None:
        rg.append((lambda v: top_at(v) - band * 1.6 - v[:, 2], trim))
    rg += list(regs or [])
    rg.append((lambda v: v[:, 2] - sole_h - 0.001, LEATHER(BAR) if sole_ink is None else sole_ink))
    lo, hi = [0.10, -0.26, -sole - 0.012], [0.31, 0.09, top + max(peak, 0) + 0.03]
    return pair(solid(lo, hi, res, fn, tris, LEATHER(INK) if base is None else base, rg)), top_at


# ---------------------------------------------------------------- forearms

def arm_frame(B):
    S, E, W = B.j("upperarm_l"), B.j("lowerarm_l"), B.j("hand_l")
    ax = (W - E) / np.linalg.norm(W - E)
    out = np.array([1.0, 0.0, 0.25]); out -= ax * (out @ ax); out /= np.linalg.norm(out)
    return S, E, W, ax, out, np.cross(ax, out)


def arm_coords(B):
    """(t along the forearm 0-1, angle with 0 on the outer edge), length."""
    _, E, W, ax, o, side = arm_frame(B)
    L = np.linalg.norm(W - E)
    return (lambda p: (((p - E) @ ax) / L, np.arctan2((p - E) @ side, (p - E) @ o))), L


def bracer(B, t0=0.40, t1=0.93, pad=0.0055, spike=0.16, flare=0.006, tris=1300, base=None, regs=None, res=0.0040, shape=None,
           trim=METAL(), band=0.0075):
    F = B.field("arm_l")
    co, L = arm_coords(B)
    _, E, W = arm_frame(B)[:3]
    start = lambda a: t0 - spike * np.maximum(np.cos(a), 0) ** 5
    def fn(p):
        t, a = co(p)
        d = F(p, 0.05) - pad - flare * np.clip((t0 + 0.12 - t) / 0.2, 0, 1.4) ** 2
        d = sk.smax(d, (start(a) - t) * L, 0.002)
        d = sk.smax(d, (t - t1) * L, 0.002)
        return shape(p, d, t, a) if shape else d
    rg = []
    if trim is not None:
        def edge(v):
            t, a = co(v)
            return np.minimum((t - start(a)) * L, (t1 - t) * L) - band
        rg.append((edge, trim))
    rg += list(regs or [])
    lo, hi = np.minimum(E, W) - 0.085, np.maximum(E, W) + 0.085
    return pair(solid(lo, hi, res, fn, tris, LEATHER(INK) if base is None else base, rg))


def glove(B, t0=0.45, base=None, **k):
    """Forearm gauntlet that runs on over the hand itself; the fingers are coloured skin."""
    return bracer(B, t0=t0, t1=1.0, base=base, **k)


# ---------------------------------------------------------------- waist and chest

def belt(B, z=1.045, drop=0.010, half=0.018, pad=0.0055, thick=0.005, n=64, paint=None, crown=0.0015, z_fn=None, rows=5):
    F = B.field("torso")
    a = np.arange(n) / n * 2 * np.pi
    v = np.linspace(-1, 1, rows)
    c = np.zeros((n, rows, 3)); d = np.zeros((n, rows, 3))
    zc = np.full(n, z) if z_fn is None else z + z_fn(a)
    c[..., 1] = -0.02
    c[..., 2] = (zc - drop * np.cos(a))[:, None] + v * half
    d[..., 0] = np.sin(a)[:, None]; d[..., 1] = -np.cos(a)[:, None]
    G = wrap(F, c, d, pad, 0.04, 0.3)
    r = np.linalg.norm((G - c)[..., :2], axis=-1, keepdims=True).max(1, keepdims=True)   # hang from the widest line
    k = np.linalg.norm((G - c)[..., :2], axis=-1, keepdims=True)
    G = c + (G - c) * (0.35 + 0.65 * r / np.maximum(k, 1e-6))
    G = relax(G, 2)
    if paint is None:
        e = 0.2
        paint = [(e, METAL()), (1 - e, LEATHER(BAR)), (1.0, METAL())]
    return sheet(G, thick, paint, closed=True, crown=crown), G


def plate(B, pts, z_off=0.0, lift=0.0035, thick=0.0045, bevel=0.0018, front=True, tris=900, base=None, regs=(),
          res=0.0018, mirror_x=False, field="torso", hole=None, dome=0.0):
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
        th = thick + dome * np.clip(-d2 / 0.012, 0, 1)
        d = sk.smax(d2, np.abs(h - lift - th * 0.5) - th * 0.5, bevel * 2)
        return np.maximum(d, -(p[..., 1] * s))
    xm = np.abs(P[:, 0]).max() + 0.01
    zz = np.linspace(P[:, 1].min(), P[:, 1].max(), 5)
    probe = np.array([[x, 0.0, z] for z in zz for x in np.linspace(P[:, 0].min(), P[:, 0].max(), 5)])
    y = wrap(F, probe, np.tile([0, s, 0], (len(probe), 1)), 0.0, 0.0, 0.2)[:, 1]
    ylo, yhi = y.min() - 0.03, y.max() + 0.03
    lo = [-xm if mirror_x else P[:, 0].min() - 0.01, ylo, P[:, 1].min() - 0.01]
    hi = [xm if mirror_x else P[:, 0].max() + 0.01, yhi, P[:, 1].max() + 0.01]
    return solid(lo, hi, res, fn, tris, METAL() if base is None else base, regs)


def collar(B, height=None, flare=None, gap=0.5, n=56, rows=6, thick=0.0045, outer=None, inner=None, rim=METAL(), rim_w=0.14, z=1.553,
           slope=0.50, off=0.006, lean_front=0.0, curl=0.0, a_max=np.pi):
    """Standing collar around the back of the neck, open at the throat. height(a), flare(a) in metres with
    a = angle from the throat (0) to the nape (pi)."""
    height = height or (lambda a: 0.075 * pt.smooth(gap - 0.05, gap + 0.8, a) + 0.012)
    flare = flare or (lambda a: 0.022 + 0.0 * a)
    a = np.linspace(gap, 2 * np.pi - gap, n)
    c = np.array([0, -0.025, z])
    d = np.stack([np.sin(a), -np.cos(a), -np.cos(a) * slope], -1)
    base = wrap_out(B.field("torso"), c, d, off)
    base = relax(base, 3, closed=False)
    b = np.minimum(a, 2 * np.pi - a)
    out = np.stack([np.sin(a), -np.cos(a), np.zeros(n)], -1)
    up = np.array([0, -0.20, 0.98])
    h, fl = height(b), flare(b)
    v = np.linspace(0, 1, rows)
    if rim is not None:
        v[-2] = 1 - rim_w
    G = base[:, None] + up * (h[:, None] * v)[..., None] + out[:, None] * (fl[:, None] * (v ** 1.4 + curl * np.maximum(v - 0.6, 0) ** 2 * 4))[..., None]
    G[..., 1] -= (lean_front * pt.smooth(1.4, gap, b))[:, None] * v
    outer = LEATHER(SLATE) if outer is None else outer
    paint = [(1 - rim_w, outer), (1.0, rim if rim is not None else outer)]
    p = sheet(G, thick, paint, closed=False, inside=inner)
    # orientation: outer face must look away from the neck
    return p, G
