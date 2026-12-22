"""Architecture kit. Builds LOD-tagged meshes, collision shapes and prop lists directly in Godot space
(+X east, -Z north, +Y up, metres).

    k = Kit()
    with k.at(10, 0, 5, yaw=0.3):                 # local frame (yaw in radians, counter-clockwise seen from above)
        k.prism(rect(-10, -8, 10, 8), 0, 40, F("deco_limestone"), P("roof_gravel"))
        with k.lod("near"): k.box(...)            # only drawn close up, on top of the mid mesh

LOD sets:  far+mid (default) | "far" | "mid" | "near" (extra detail, additive) | "all" (far+mid, explicit)
Outlines are lists of (x, z); any winding is accepted. Openings and lettering are drawn in a wall frame:
u to the viewer's right when facing the wall, v up."""
import contextlib, functools, json, math, os, sys
import numpy as np
import mapbox_earcut as earcut

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from common import meshio  # noqa: E402

FAR, MID, NEAR = 1, 2, 4
LODS = {"all": FAR | MID, "far": FAR, "mid": MID, "near": NEAR, "mid+": MID}
FACADE, PLAIN, SIGN, LAWN = 0, 1, 2, 3
SURFACE = {FACADE: "facade", PLAIN: "plain", SIGN: "sign", LAWN: "lawn"}

_L = json.load(open(os.path.join(ROOT, "assets/city/textures/layers.json")))


class Mat:
    __slots__ = ("set", "layer", "tw", "th", "bays", "floors", "name", "color")

    def __init__(s, st, d):
        s.set, s.layer, s.name = st, d["index"], d["name"]
        s.tw, s.th = d["tile_m"]
        s.bays, s.floors = d["bays"], d["floors"]
        s.color = np.array(d["mean_albedo_srgb"]) / 255.0

    @property
    def bay(s): return s.tw / s.bays
    @property
    def floor(s): return s.th / s.floors


_F = {d["name"]: Mat(FACADE, d) for d in _L["facade"]["layers"]}
_P = {d["name"]: Mat(PLAIN, d) for d in _L["plain"]["layers"]}
def F(n): return _F[n]
def P(n): return _P[n]


# ---------------------------------------------------------------- outlines (x, z)
def area(o):
    o = np.asarray(o, float); q = np.roll(o, -1, 0)
    return 0.5 * float((o[:, 0] * q[:, 1] - q[:, 0] * o[:, 1]).sum())


def norm_outline(o):
    o = np.asarray(o, float)
    return o[::-1].copy() if area(o) > 0 else o


def rect(x0, z0, x1, z1):
    x0, x1, z0, z1 = min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1)
    return np.array([(x0, z1), (x1, z1), (x1, z0), (x0, z0)], float)


def crect(cx, cz, w, d): return rect(cx - w / 2, cz - d / 2, cx + w / 2, cz + d / 2)


def chamfer(o, c):
    """Cuts every corner by c metres (c may be a list, one per corner; 0 keeps it sharp)."""
    o = norm_outline(o); n = len(o); r = []
    cs = [c] * n if np.isscalar(c) else list(c)
    for i in range(n):
        p, a, b = o[i], o[i - 1], o[(i + 1) % n]
        if cs[i] <= 0: r.append(p); continue
        r.append(p + (a - p) / np.linalg.norm(a - p) * cs[i]); r.append(p + (b - p) / np.linalg.norm(b - p) * cs[i])
    return np.array(r)


def rounded(o, r, n=5):
    o = norm_outline(o); m = len(o); out = []
    for i in range(m):
        p, a, b = o[i], o[i - 1], o[(i + 1) % m]
        a = p + (a - p) / np.linalg.norm(a - p) * r; b = p + (b - p) / np.linalg.norm(b - p) * r
        for t in np.linspace(0, 1, n + 1):
            out.append((1 - t) ** 2 * a + 2 * t * (1 - t) * p + t * t * b)
    return np.array(out)


def ngon(cx, cz, r, n, a0=0.0, rz=None):
    a = a0 + np.arange(n) * 2 * math.pi / n
    return norm_outline(np.c_[cx + r * np.cos(a), cz + (rz or r) * np.sin(a)])


def sector(cx, cz, r0, r1, a0, a1, n=16):
    """Ring sector between two radii."""
    a = np.linspace(a0, a1, n + 1); c, s = np.cos(a), np.sin(a)
    return norm_outline(np.r_[np.c_[cx + r1 * c, cz + r1 * s], np.c_[cx + r0 * c, cz + r0 * s][::-1]])


def offset(o, d):
    """Grow (d>0) or shrink (d<0) a closed outline with mitred corners."""
    o = norm_outline(o); a, b = np.roll(o, 1, 0), np.roll(o, -1, 0)
    e1, e2 = o - a, b - o
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9); e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-9)
    n1, n2 = np.c_[-e1[:, 1], e1[:, 0]], np.c_[-e2[:, 1], e2[:, 0]]
    m = n1 + n2
    k = np.maximum(1.0 + (n1 * n2).sum(1), 0.35)
    return o + m / k[:, None] * d


def triangulate(outer, holes=()):
    pts = np.concatenate([np.asarray(outer, float)] + [np.asarray(h, float) for h in holes]).astype(np.float64)
    ends = np.cumsum([len(outer)] + [len(h) for h in holes]).astype(np.uint32)
    return pts, earcut.triangulate_float64(pts, ends).reshape(-1, 3).astype(int)


def arch_shape(cx, w, y0, spring, rise=None, n=10):
    """Opening outline: straight sides to the spring line, then an arch (rise defaults to a half circle; 0 = flat)."""
    h = w / 2; rise = h if rise is None else rise
    if rise <= 0: return np.array([(cx - h, y0), (cx + h, y0), (cx + h, spring), (cx - h, spring)])
    a = np.linspace(0, math.pi, n + 1)
    return np.r_[[(cx - h, y0), (cx + h, y0)], np.c_[cx + h * np.cos(a), spring + rise * np.sin(a)]]


def pointed_shape(cx, w, y0, spring, top, n=6):
    h = w / 2; t = np.linspace(0, 1, n + 1)
    r = np.c_[cx + h * np.cos(t * math.pi / 2) ** 0.8, spring + (top - spring) * np.sin(t * math.pi / 2)]
    l = np.c_[2 * cx - r[::-1, 0], r[::-1, 1]]
    return np.r_[[(cx - h, y0), (cx + h, y0)], r, l[1:]]


@functools.lru_cache(512)
def _glyphs(text, font, spacing):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(fname=os.path.join(ROOT, "assets/fonts", font))
    x, out = 0.0, []
    for ch in text:
        if ch == " ": x += 0.34; continue
        tp = TextPath((0, 0), ch, size=1.0, prop=fp)
        polys = [np.asarray(p)[:-1] for p in tp.to_polygons(closed_only=True) if len(p) > 3]
        if not polys: continue
        allp = np.concatenate(polys); lo, hi = allp[:, 0].min(), allp[:, 0].max()
        polys = [p + (x - lo, 0) for p in polys]
        big = max(polys, key=lambda p: abs(area(p))); s = np.sign(area(big))
        outer = [p for p in polys if np.sign(area(p)) == s]; holes = [p for p in polys if np.sign(area(p)) != s]
        for o in outer:
            lo2, hi2 = o.min(0), o.max(0)
            out.append((o, [h for h in holes if (h.min(0) >= lo2 - 1e-6).all() and (h.max(0) <= hi2 + 1e-6).all()]))
        x += hi - lo + spacing
    return out, x - spacing


class Kit:
    def __init__(s, seed=1):
        s.parts, s.props, s.boxes, s.hulls, s.meshes, s.lights, s.marks = [], [], [], [], [], [], {}
        s._M = np.eye(4); s._yaw = 0.0
        s.tag, s.tint, s.seed, s.glow, s.flag, s.ao, s.solid = FAR | MID, (1.0, 1.0, 1.0), 0.5, 0.0, 0, 1.0, True
        s.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- state
    @contextlib.contextmanager
    def at(s, x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0, roll=0.0, scale=1.0):
        M, Y = s._M, s._yaw
        c, n = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]])
        if pitch or roll:
            cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
            R = R @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        T = np.eye(4); T[:3, :3] = R * scale; T[:3, 3] = (x, y, z)
        s._M, s._yaw = M @ T, Y + yaw
        try: yield s
        finally: s._M, s._yaw = M, Y

    @contextlib.contextmanager
    def style(s, **kw):
        """tint, seed, glow, flag, ao, solid for everything drawn inside."""
        old = {q: getattr(s, q) for q in kw}
        for q, v in kw.items(): setattr(s, q, v)
        try: yield s
        finally:
            for q, v in old.items(): setattr(s, q, v)

    @contextlib.contextmanager
    def lod(s, which):
        t, so = s.tag, s.solid
        s.tag = LODS[which]
        if which in ("near", "far"): s.solid = False
        try: yield s
        finally: s.tag, s.solid = t, so

    def world(s, p):
        p = np.asarray(p, float)
        return p @ s._M[:3, :3].T + s._M[:3, 3]

    # ---------------------------------------------------------------- raw geometry
    def quads(s, Q, UV, mat, N=None, ao=None):
        """Q (n,4,3): bottom-left, bottom-right, top-right, top-left seen from outside. UV in texture repeats, v down."""
        Q = np.asarray(Q, float).reshape(-1, 4, 3); n = len(Q)
        if n == 0: return
        UV = np.broadcast_to(np.asarray(UV, float), (n, 4, 2))
        if N is None:
            f = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0]) + np.cross(Q[:, 3] - Q[:, 2], Q[:, 1] - Q[:, 2])
            N = np.repeat(f[:, None], 4, 1)
        i = np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])
        s.mesh(Q.reshape(-1, 3), i.reshape(-1, 3), UV.reshape(-1, 2), mat, np.asarray(N, float).reshape(-1, 3), None if ao is None else np.asarray(ao, float).reshape(-1))

    def mesh(s, V, T, UV, mat, N=None, ao=None):
        """Triangles wound counter-clockwise seen from outside. N defaults to flat shading (vertices are split)."""
        V, T, UV = np.asarray(V, float), np.asarray(T, int), np.asarray(UV, float)
        if N is None:
            f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            V, UV = V[T].reshape(-1, 3), UV[T].reshape(-1, 2)
            if ao is not None and not np.isscalar(ao): ao = np.asarray(ao)[T].reshape(-1)
            N = np.repeat(f, 3, 0); T = np.arange(len(V)).reshape(-1, 3)
        N = np.asarray(N, float) @ np.linalg.inv(s._M[:3, :3])   # normals: inverse transpose, row vectors
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        m = len(V)
        C = np.empty((m, 4)); C[:, :3] = s.tint; C[:, 3] = s.ao if ao is None else np.asarray(ao) * s.ao
        X = np.tile(np.array([mat.layer, int(s.seed * 255) & 255, int(min(max(s.glow, 0), 1) * 255), s.flag], np.uint8), (m, 1))
        s.parts.append((s.tag, mat.set, s.world(V), N, UV, C, X, T))

    # ---------------------------------------------------------------- walls and solids
    def wall(s, p, q, y0, y1, mat, u0=None, v0=0.0, bays=None, floors=None, ao=None):
        """Vertical wall, p on the viewer's left. Facade layers get whole bays and floors."""
        p, q = np.asarray(p, float), np.asarray(q, float); w = float(np.linalg.norm(q - p)); h = y1 - y0
        if w < 0.02 or h < 0.01: return
        if mat.set == FACADE:
            b = bays or max(1, round(w / mat.bay)); f = floors or max(1, round(h / mat.floor))
            u, v = b / mat.bays, f / mat.floors; u0 = u0 or 0.0
        else:
            u, v = w / mat.tw, h / mat.th
            u0 = u0 if u0 is not None else 0.0
        s.quads([[(p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])]],
                [[(u0, v0 + v), (u0 + u, v0 + v), (u0 + u, v0), (u0, v0)]], mat, ao=None if ao is None else [ao[0], ao[0], ao[1], ao[1]])

    def walls(s, o, y0, y1, mat, smooth=False, skip=(), floors=None, ao=None, sides=None):
        """Walls round a closed outline. sides: {edge index: material} overrides, None leaves a side open."""
        o = norm_outline(o); n = len(o)
        if smooth:
            a, b = np.roll(o, 1, 0), np.roll(o, -1, 0); t = b - a; t /= np.linalg.norm(t, axis=1, keepdims=True)
            N = np.c_[-t[:, 1], np.zeros(n), t[:, 0]]
            L = np.r_[0, np.cumsum(np.linalg.norm(np.roll(o, -1, 0) - o, axis=1))]
            if mat.set == FACADE: L = L / L[-1] * max(1, round(L[-1] / mat.bay)) / mat.bays
            else: L = L / mat.tw
            vv = (floors or max(1, round((y1 - y0) / mat.floor))) / mat.floors if mat.set == FACADE else (y1 - y0) / mat.th
            i = np.arange(n); j = (i + 1) % n
            Y0, Y1 = np.full(n, float(y0)), np.full(n, float(y1))
            Q = np.stack([np.c_[o[i, 0], Y0, o[i, 1]], np.c_[o[j, 0], Y0, o[j, 1]], np.c_[o[j, 0], Y1, o[j, 1]], np.c_[o[i, 0], Y1, o[i, 1]]], 1)
            UV = np.stack([np.c_[L[:-1], np.full(n, vv)], np.c_[L[1:], np.full(n, vv)], np.c_[L[1:], np.zeros(n)], np.c_[L[:-1], np.zeros(n)]], 1)
            s.quads(Q, UV, mat, N=np.stack([N[i], N[j], N[j], N[i]], 1)); return
        for i in range(n):
            if i in skip: continue
            m = sides.get(i, mat) if sides else mat
            if m is not None: s.wall(o[i], o[(i + 1) % n], y0, y1, m, floors=floors if m is mat else None, ao=ao)

    def cap(s, o, y, mat, down=False, holes=(), scale=1.0, uv=None):
        """Horizontal face. uv: optional function (x, z) -> repeats."""
        pts, tri = triangulate(o, holes)
        a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        flip = cr > 0      # normal +Y needs negative orientation in (x, z)
        tri = np.where(flip[:, None], tri[:, ::-1], tri)
        if down: tri = tri[:, ::-1]
        V = np.c_[pts[:, 0], np.full(len(pts), float(y)), pts[:, 1]]
        UV = pts / (mat.tw, mat.th) * scale if uv is None else uv(pts)
        s.mesh(V, tri, UV, mat, N=np.tile((0.0, -1.0 if down else 1.0, 0.0), (len(V), 1)))

    def prism(s, o, y0, y1, side, top=None, bottom=None, smooth=False, solid=None, skip=(), floors=None, ao=None, sides=None):
        s.walls(o, y0, y1, side, smooth, skip, floors, ao, sides)
        if top is not None: s.cap(o, y1, top)
        if bottom is not None: s.cap(o, y0, bottom, down=True)
        if s.solid if solid is None else solid: s.solid_prism(o, y0, y1)

    def box(s, x0, y0, z0, x1, y1, z1, mat, top=None, bottom=False, solid=None):
        s.prism(rect(x0, z0, x1, z1), min(y0, y1), max(y0, y1), mat, top or mat, mat if bottom else None, solid=solid)

    def band(s, o, prof, mat, closed=True, solid=False):
        """Sweeps a profile [(out, y), ...] round an outline: cornices, ledges, plinths, copings. Listed bottom to top."""
        o = norm_outline(o) if closed else np.asarray(o, float); n = len(o)
        rings = [offset(o, d) if closed else _open_offset(o, d) for d, _ in prof]
        P_ = np.array([np.c_[r[:, 0], np.full(n, y), r[:, 1]] for r, (_, y) in zip(rings, prof)])
        i = np.arange(n if closed else n - 1); j = (i + 1) % n
        v = 0.0
        for k in range(len(prof) - 1):
            d = math.dist(prof[k], prof[k + 1])
            if d < 1e-6: continue
            a, b, c, e = P_[k][i], P_[k][j], P_[k + 1][j], P_[k + 1][i]
            u = np.linalg.norm(b - a, axis=1) / mat.tw; z = np.zeros(len(i)); w = d / mat.th
            s.quads(np.stack([a, b, c, e], 1), np.stack([np.c_[z, z + v + w], np.c_[u, z + v + w], np.c_[u, z + v], np.c_[z, z + v]], 1), mat)
            v += w
        if solid:
            s.solid_prism(offset(o, max(p[0] for p in prof)), prof[0][1], prof[-1][1])

    def cornice(s, o, y, h=0.9, out=0.7, mat=None, steps=2):
        """Projecting stone cornice whose top closes back onto the wall line at y + h."""
        mat = mat or P("limestone_smooth"); pr = [(0.0, y)]
        for i in range(steps):
            f = (i + 1) / steps
            pr += [(out * f, y + h * (i + 0.35) / steps), (out * f, y + h * (i + 1) / steps)]
        pr += [(-0.05, y + h)]
        s.band(o, pr, mat)

    def parapet(s, o, y, h, mat, roof, thick=0.35, coping=None, solid=True):
        """Roof deck at y with a low wall round it."""
        o = norm_outline(o); inner = offset(o, -thick)
        s.walls(o, y, y + h, mat)
        s.band(o, [(0.0, y + h - 0.02), (0.08, y + h - 0.02), (0.08, y + h + 0.12), (-thick - 0.08, y + h + 0.12), (-thick - 0.08, y + h - 0.02), (-thick, y + h - 0.02), (-thick, y)], coping or mat)
        s.cap(inner, y, roof)
        if solid and s.solid:
            n = len(o)
            if n <= 12:
                for i in range(n):
                    j = (i + 1) % n
                    s.solid_hull([(p[0], yy, p[1]) for p in (o[i], o[j], inner[j], inner[i]) for yy in (y, y + h)])

    def lathe(s, prof, mat, cx=0.0, cz=0.0, n=24, a0=0.0, a1=2 * math.pi, smooth=True, solid=False, urep=None):
        """Revolves [(radius, y), ...] listed bottom to top (outside faces out). Sharp profile corners: repeat the point."""
        if s.tag == FAR | MID and n > 8:          # coarser copy for the far mesh
            with s.lod("far"): s.lathe(_simple(prof), mat, cx, cz, max(5, int(n * 0.45 * min(1.0, (a1 - a0) / 3.2) + 0.5)), a0, a1, smooth, False, urep)
            with s.lod("mid"): s.lathe(prof, mat, cx, cz, n, a0, a1, smooth, solid, urep)
            return
        prof = np.asarray(prof, float); a = np.linspace(a0, a1, n + 1); ca, sa = np.cos(a), np.sin(a)
        rm = prof[:, 0].max(); U = np.linspace(0, urep or max(1, round((a1 - a0) * rm / mat.tw)), n + 1)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))] / mat.th
        Q, UV, N = [], [], []
        for k in range(len(prof) - 1):
            (r0, y0), (r1, y1) = prof[k], prof[k + 1]
            if abs(r0 - r1) + abs(y0 - y1) < 1e-6: continue
            t = np.array([r1 - r0, y1 - y0]); t /= np.linalg.norm(t); nn = np.array([t[1], -t[0]])
            def pn(kk, o):
                if not (0 <= o < len(prof) - 1): return nn
                q = prof[o + 1] - prof[o]; l = np.linalg.norm(q)
                if l < 1e-6: return nn
                q /= l; m = np.array([q[1], -q[0]])
                if (m * nn).sum() < 0.55: return nn
                m = m + nn; return m / np.linalg.norm(m)
            n0, n1 = pn(k, k - 1), pn(k, k + 1)
            i, j = np.arange(n), np.arange(n) + 1
            # seen from outside, angle (x=cos, z=sin) decreases to the right
            def pt(r, y, q): return np.c_[cx + r * ca[q], np.full(n, y), cz + r * sa[q]]
            def nr(m, q): return np.c_[m[0] * ca[q], np.full(n, m[1]), m[0] * sa[q]]
            Q.append(np.stack([pt(r0, y0, j), pt(r0, y0, i), pt(r1, y1, i), pt(r1, y1, j)], 1))
            UV.append(np.stack([np.c_[-U[j], np.full(n, -L[k])], np.c_[-U[i], np.full(n, -L[k])], np.c_[-U[i], np.full(n, -L[k + 1])], np.c_[-U[j], np.full(n, -L[k + 1])]], 1))
            if smooth: N.append(np.stack([nr(n0, j), nr(n0, i), nr(n1, i), nr(n1, j)], 1))
        s.quads(np.concatenate(Q), np.concatenate(UV), mat, N=np.concatenate(N) if smooth else None)
        if solid and s.solid:
            m = 12; b = np.linspace(a0, a1, m + 1)
            for k in range(len(prof) - 1):
                (r0, y0), (r1, y1) = prof[k], prof[k + 1]
                if y1 - y0 < 0.05: continue
                s.solid_hull([(cx + r * math.cos(t), y, cz + r * math.sin(t)) for r, y in ((r0, y0), (r1, y1)) for t in b])

    def dome(s, r, y, mat, h=None, cx=0.0, cz=0.0, n=24, rings=7, solid=True):
        h = h or r; t = np.linspace(0, math.pi / 2, rings + 1)
        s.lathe(np.c_[r * np.cos(t), y + h * np.sin(t)], mat, cx, cz, n, solid=False)
        if solid and s.solid:
            s.solid_hull([(cx + r * math.cos(q) * math.cos(a), y + h * math.sin(q), cz + r * math.cos(q) * math.sin(a)) for q in t[::2] for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)])

    def cyl(s, x, z, r, y0, y1, mat, n=12, top=True, r1=None, solid=False):
        r1 = r if r1 is None else r1
        s.lathe([(r, y0), (r1, y1)], mat, x, z, n)
        if top and r1 > 0.01: s.cap(ngon(x, z, r1, n), y1, mat)
        if solid and s.solid: s.solid_hull([(x + q * math.cos(a), y, z + q * math.sin(a)) for q, y in ((r, y0), (r1, y1)) for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)])

    def column(s, x, z, y0, y1, r=0.6, mat=None, n=14, order=True):
        """Classical column with base and capital."""
        mat = mat or P("limestone_smooth"); h = y1 - y0
        if s.tag == FAR | MID:
            with s.lod("far"): s.walls(crect(x, z, r * 1.7, r * 1.7), y0, y1, mat)
            with s.lod("mid"): s.column(x, z, y0, y1, r, mat, n, order)
            return
        if order:
            s.box(x - r * 1.4, y0, z - r * 1.4, x + r * 1.4, y0 + r * 0.5, z + r * 1.4, mat, solid=False)
            s.box(x - r * 1.45, y1 - r * 0.45, z - r * 1.45, x + r * 1.45, y1, z + r * 1.45, mat, bottom=True, solid=False)
            pr = [(r * 1.3, y0 + r * 0.5), (r * 1.3, y0 + r * 0.8), (r, y0 + r * 1.1), (r, y0 + r * 1.1), (r * 1.02, y0 + h * 0.33), (r * 0.84, y1 - r * 1.5), (r * 0.84, y1 - r * 1.5), (r * 0.95, y1 - r * 1.4), (r * 0.84, y1 - r * 1.3), (r * 1.4, y1 - r * 0.45)]
        else: pr = [(r, y0), (r, y1)]
        s.lathe(pr, mat, x, z, n)
        if s.solid: s.solid_box(x - r, y0, z - r, x + r, y1, z + r)

    def beam(s, p, q, w, h, mat, up=(0, 1, 0), solid=False, ends=True):
        """Box between two points; w across, h along 'up'."""
        p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d)
        if L < 1e-6: return
        f = d / L; u = np.asarray(up, float)
        if abs(f @ u) > 0.98: u = np.array([1.0, 0, 0])
        r = np.cross(f, u); r /= np.linalg.norm(r); u = np.cross(r, f)
        c = lambda t, a, b: p + f * t + r * a * w / 2 + u * b * h / 2
        Q, UV = [], []
        for (a0, b0), (a1, b1), wd in (((1, -1), (1, 1), h), ((1, 1), (-1, 1), w), ((-1, 1), (-1, -1), h), ((-1, -1), (1, -1), w)):
            Q.append([c(0, a0, b0), c(L, a0, b0), c(L, a1, b1), c(0, a1, b1)]); UV.append([(0, wd / mat.th), (L / mat.tw, wd / mat.th), (L / mat.tw, 0), (0, 0)])
        Q = np.array(Q); nrm = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0]); mid = Q.mean(1) - (p + q) / 2
        for i in range(4):
            if nrm[i] @ mid[i] < 0: Q[i] = Q[i][[1, 0, 3, 2]]
        s.quads(Q, UV, mat)
        if ends:
            e = []
            for t in (0.0, L):
                qd = np.array([c(t, -1, -1), c(t, 1, -1), c(t, 1, 1), c(t, -1, 1)])
                if np.cross(qd[1] - qd[0], qd[3] - qd[0]) @ (f if t else -f) < 0: qd = qd[[1, 0, 3, 2]]
                e.append(qd)
            s.quads(e, [[(0, h / mat.th), (w / mat.tw, h / mat.th), (w / mat.tw, 0), (0, 0)]] * 2, mat)
        if solid and s.solid: s.solid_hull([c(t, a, b) for t in (0, L) for a in (-1, 1) for b in (-1, 1)])

    def tube(s, path, r, mat, n=6, solid=False, closed=False):
        """Round bar along a 3D polyline. r: scalar or one radius per point."""
        p = np.asarray(path, float); m = len(p); R = np.broadcast_to(r, m)
        t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        a = np.array([0, 1.0, 0]) if abs(t[0][1]) < 0.9 else np.array([1.0, 0, 0])
        A = np.zeros((m, 3))
        for i in range(m):
            a = a - t[i] * (a @ t[i]); a /= np.linalg.norm(a); A[i] = a
        B = np.cross(t, A); g = np.linspace(0, 2 * math.pi, n + 1); c, z = np.cos(g), np.sin(g)
        N = A[:, None] * c[None, :, None] + B[:, None] * z[None, :, None]; V = p[:, None] + N * R[:, None, None]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / mat.tw; U = g / (2 * math.pi) * max(1, round(2 * math.pi * R.max() / mat.th))
        UV = np.stack(np.broadcast_arrays(L[:, None], U[None]), -1)
        i, j = np.meshgrid(np.arange(m if closed else m - 1), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); i2 = (i + 1) % m
        q = lambda X: np.stack([X[i, j], X[i2, j], X[i2, j + 1], X[i, j + 1]], 1)
        Q, NN, UU = q(V), q(N), q(UV)
        f = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0]); bad = (f * NN[:, 0]).sum(1) < 0
        for X in (Q, NN, UU): X[bad] = X[bad][:, [1, 0, 3, 2]]
        s.quads(Q, UU, mat, N=NN)
        if solid and s.solid:
            for k in range(m - 1): s.solid_hull(np.r_[V[k, ::max(1, n // 6)], V[k + 1, ::max(1, n // 6)]])

    # ---------------------------------------------------------------- wall-plane work
    def panel(s, p, q, outer, holes, thick, mat, back=True, reveal=None, solid=True, ao=None):
        """Upright slab in the plane p -> q (viewer's left to right), outline and openings in (u, v): u from p, v up.
        Openings are cut right through, with reveals of the given thickness."""
        p, q = np.asarray(p, float), np.asarray(q, float); d = (q - p) / np.linalg.norm(q - p); nx = np.array([-d[1], d[0]])
        P3 = lambda uv, t: np.c_[p[0] + d[0] * uv[:, 0] + nx[0] * t, uv[:, 1], p[1] + d[1] * uv[:, 0] + nx[1] * t]
        fix = lambda o, sg: np.asarray(o, float)[::-1] if area(o) * sg < 0 else np.asarray(o, float)
        outer = fix(outer, 1); holes = [fix(h, -1) for h in holes]
        pts, tri = triangulate(outer, holes)
        a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        tri = np.where(cr[:, None] < 0, tri[:, ::-1], tri)
        UV = np.c_[pts[:, 0] / mat.tw, -pts[:, 1] / mat.th]
        N = np.array([nx[0], 0, nx[1]])
        s.mesh(P3(pts, 0.0), tri, UV, mat, N=np.tile(N, (len(pts), 1)))
        if back: s.mesh(P3(pts, -thick), tri[:, ::-1], UV * (-1, 1), mat, N=np.tile(-N, (len(pts), 1)))
        rm = reveal or mat
        for r in [outer] + holes:
            j = np.roll(r, -1, 0); L = np.linalg.norm(j - r, axis=1)
            Q = np.stack([P3(r, 0.0), P3(r, -thick), P3(j, -thick), P3(j, 0.0)], 1)
            z = np.zeros(len(r)); w = np.full(len(r), thick / rm.tw)
            s.quads(Q, np.stack([np.c_[z, z], np.c_[w, z], np.c_[w, L / rm.th], np.c_[z, L / rm.th]], 1), rm, ao=None if ao is None else np.tile((1, ao, ao, 1), (len(r), 1)))
        if solid and s.solid:
            T = P3(pts, 0.0), P3(pts, -thick)
            for t in _convex_parts(pts, tri): s.solid_hull(np.r_[T[0][t], T[1][t]])

    def sheet(s, p, q, shapes, mat, out=0.02, both=False):
        """Flat shapes laid on a wall plane, 'out' metres proud of it (glass in an opening, painted panels)."""
        p, q = np.asarray(p, float), np.asarray(q, float); d = (q - p) / np.linalg.norm(q - p); nx = np.array([-d[1], d[0]])
        for o in shapes:
            pts, tri = triangulate(o); a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
            cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            tri = np.where(cr[:, None] < 0, tri[:, ::-1], tri); lo, hi = pts.min(0), pts.max(0)
            if mat.set == FACADE:
                w, h = hi - lo; UV = (pts - lo) / (w, h) * (max(1, round(w / mat.bay)) / mat.bays, -max(1, round(h / mat.floor)) / mat.floors)
            else: UV = np.c_[pts[:, 0] / mat.tw, -pts[:, 1] / mat.th]
            for sg in ((1, -1) if both else (1,)):
                V = np.c_[p[0] + d[0] * pts[:, 0] + nx[0] * out * sg, pts[:, 1], p[1] + d[1] * pts[:, 0] + nx[1] * out * sg]
                s.mesh(V, tri if sg > 0 else tri[:, ::-1], UV, mat, N=np.tile((nx[0] * sg, 0, nx[1] * sg), (len(V), 1)))

    def letters(s, text, p, q, y, size, mat, depth=0.2, out=0.0, font="BigShouldersDisplay-VF.ttf", spacing=0.09, align="center", back=True, solid=False):
        """Solid lettering on the wall line p -> q (viewer's left to right). size = cap height in metres."""
        g, w = _glyphs(text, font, spacing); cap = _cap(font); k = size / cap; w *= k
        p, q = np.asarray(p, float), np.asarray(q, float); W = np.linalg.norm(q - p)
        u0 = {"center": (W - w) / 2, "left": 0.0, "right": W - w}[align]
        d = (q - p) / W; nx = np.array([-d[1], d[0]]); a, b = p + nx * (out + depth), q + nx * (out + depth)
        for o, hs in g:
            f = lambda c: np.c_[c[:, 0] * k + u0, c[:, 1] * k + y]
            s.panel(a, b, f(o), [f(h) for h in hs], depth, mat, back=back, solid=solid)
        return w

    # ---------------------------------------------------------------- frequently used assemblies
    def stairs(s, p, q, y0, y1, run, mat, n=None, cheeks=None):
        """Flight whose top edge is the line p -> q (viewer facing the building, left to right); it descends towards the viewer."""
        p, q = np.asarray(p, float), np.asarray(q, float); W = np.linalg.norm(q - p); d = (q - p) / W; nx = np.array([-d[1], d[0]])
        n = n or max(2, round((y1 - y0) / 0.16)); h, t = (y1 - y0) / n, run / n
        Q, UV = [], []
        for i in range(n):
            y, a, b = y1 - i * h, i * t, (i + 1) * t
            L = lambda e, yy: (p[0] + nx[0] * e, yy, p[1] + nx[1] * e); R = lambda e, yy: (q[0] + nx[0] * e, yy, q[1] + nx[1] * e)
            Q.append([L(b, y), R(b, y), R(a, y), L(a, y)]); UV.append([(0, b / mat.th), (W / mat.tw, b / mat.th), (W / mat.tw, a / mat.th), (0, a / mat.th)])
            Q.append([L(b, y - h), R(b, y - h), R(b, y), L(b, y)]); UV.append([(0, h / mat.th), (W / mat.tw, h / mat.th), (W / mat.tw, 0), (0, 0)])
        with s.lod("mid") if s.tag == FAR | MID else contextlib.nullcontext(): s.quads(Q, UV, mat)
        L = lambda e, yy: (p[0] + nx[0] * e, yy, p[1] + nx[1] * e); R = lambda e, yy: (q[0] + nx[0] * e, yy, q[1] + nx[1] * e)
        if s.tag == FAR | MID:
            with s.lod("far"): s.quads([[L(run, y0), R(run, y0), R(0, y1), L(0, y1)]], [[(0, run / mat.th), (W / mat.tw, run / mat.th), (W / mat.tw, 0), (0, 0)]], mat)
        # sides
        for A, B in ((L(0, y0), L(run, y0)), (R(run, y0), R(0, y0))):
            tp = (A[0], y1, A[2]) if A[:1] + A[2:] in (L(0, 0)[:1] + L(0, 0)[2:], R(0, 0)[:1] + R(0, 0)[2:]) else (B[0], y1, B[2])
            V = [A, B, tp]; s.mesh(V, [[0, 1, 2]], [(0, 0), (run / mat.tw, 0), (0, (y1 - y0) / mat.th)], mat)
        if s.solid: s.solid_hull([L(run, y0), R(run, y0), L(0, y0), R(0, y0), L(0, y1), R(0, y1), L(run, y0 + h), R(run, y0 + h)])
        if cheeks:
            for e, sg in ((p, -1), (q, 1)):
                a = e + d * sg * cheeks / 2
                o = [a + d * cheeks / 2, a - d * cheeks / 2, a - d * cheeks / 2 + nx * run, a + d * cheeks / 2 + nx * run]
                s.prism(o, y0, y1, mat, mat)

    def pediment(s, p, q, y, h, depth, mat, over=0.6):
        """Triangular gable over a colonnade; p -> q is its front edge."""
        p, q = np.asarray(p, float), np.asarray(q, float); W = np.linalg.norm(q - p)
        s.panel(p, q, [(-over, y), (W + over, y), (W / 2, y + h)], [], depth, mat)

    def gable_roof(s, x0, z0, x1, z1, y, h, mat, wall, axis="x", over=0.5, solid=True):
        """Pitched roof over a rectangle, ridge along axis; gable ends in 'wall'."""
        if axis == "z":
            yw = math.pi / 2; cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; w, d = z1 - z0, x1 - x0
            with s.at(cx, 0, cz, yw): s.gable_roof(-w / 2, -d / 2, w / 2, d / 2, y, h, mat, wall, "x", over, solid)
            return
        zm = (z0 + z1) / 2; sl = math.hypot(zm - z0, h); dy = h / (zm - z0) * over; a, b = x0 - over, x1 + over
        u, v = (b - a) / mat.tw, (sl + over) / mat.th
        s.quads([[(a, y - dy, z1 + over), (b, y - dy, z1 + over), (b, y + h, zm), (a, y + h, zm)], [(b, y - dy, z0 - over), (a, y - dy, z0 - over), (a, y + h, zm), (b, y + h, zm)]], [[(0, v), (u, v), (u, 0), (0, 0)]] * 2, mat)
        s.quads([[(b, y - dy, z1 + over), (a, y - dy, z1 + over), (a, y + h - 0.15, zm), (b, y + h - 0.15, zm)], [(a, y - dy, z0 - over), (b, y - dy, z0 - over), (b, y + h - 0.15, zm), (a, y + h - 0.15, zm)]], [[(0, v), (u, v), (u, 0), (0, 0)]] * 2, mat)
        for x, sg in ((x1, 1), (x0, -1)):
            V = [(x, y, z1), (x, y, z0), (x, y + h, zm)] if sg > 0 else [(x, y, z0), (x, y, z1), (x, y + h, zm)]
            s.mesh(V, [[0, 1, 2]], [(0, 0), ((z1 - z0) / wall.tw, 0), ((z1 - z0) / 2 / wall.tw, -h / wall.th)], wall)
        if solid and s.solid: s.solid_hull([(x, y, z) for x in (x0, x1) for z in (z0, z1)] + [(x, y + h, zm) for x in (x0, x1)])

    def hip_roof(s, o, y, h, inset, mat, top=None, solid=True):
        """Sloped roof: outline shrinks by inset over height h (mansards, pyramids, bell-tower caps)."""
        o = norm_outline(o); i = offset(o, -inset)
        s.band(o, [(0.0, y), (-inset, y + h)], mat)
        if top is not None: s.cap(i, y + h, top)
        if solid and s.solid: s.solid_hull([(p[0], y, p[1]) for p in o] + [(p[0], y + h, p[1]) for p in i])

    def vault(s, x0, x1, zc, r, y, mat, n=16, rise=None, ends=None, thick=0.0):
        """Barrel vault along X: outer (and inner when thick > 0) skin, spring line at y."""
        rise = rise or r; a = np.linspace(0, math.pi, n + 1); u = (x1 - x0) / mat.tw; L = math.pi * (r + rise) / 2 / mat.th
        def skin(rr, hh, sg):
            c, z = np.cos(a), np.sin(a); Q, UV, N = [], [], []
            for i in range(n):
                p0, p1 = (y + hh * z[i], zc + rr * c[i]), (y + hh * z[i + 1], zc + rr * c[i + 1])
                n0, n1 = np.array([0, z[i] / hh, c[i] / rr]) * sg, np.array([0, z[i + 1] / hh, c[i + 1] / rr]) * sg
                q = [(x0, *p0), (x1, *p0), (x1, *p1), (x0, *p1)]; uv = [(0, -i / n * L), (u, -i / n * L), (u, -(i + 1) / n * L), (0, -(i + 1) / n * L)]; nn = [n0, n0, n1, n1]
                if sg < 0: q, uv, nn = [q[k] for k in (1, 0, 3, 2)], [uv[k] for k in (1, 0, 3, 2)], [nn[k] for k in (1, 0, 3, 2)]
                Q.append(q); UV.append(uv); N.append(nn)
            s.quads(Q, UV, mat, N=N)
        skin(r, rise, 1)
        if thick: skin(r - thick, rise - thick, -1)
        if ends:
            o = [(zc + r * math.cos(t), y + rise * math.sin(t)) for t in a]
            for x, sg in ((x1, 1), (x0, -1)):
                V = np.array([(x, yy, zz) for zz, yy in o]); T = [[0, i + 1, i] if sg > 0 else [0, i, i + 1] for i in range(1, n)]
                T = [t if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[0] * sg > 0 else t[::-1] for t in T]
                s.mesh(V, T, np.c_[V[:, 2] / ends.tw, -V[:, 1] / ends.th], ends)
        if s.solid:
            for i in range(0, n, 2):
                j = min(i + 2, n); ps = []
                for t in (a[i], a[j]):
                    for rr, hh in ((r, rise), (max(r - max(thick, 0.6), 0.1), max(rise - max(thick, 0.6), 0.1))): ps += [(x, y + hh * math.sin(t), zc + rr * math.cos(t)) for x in (x0, x1)]
                s.solid_hull(ps)

    def railing(s, path, y, h=1.05, mat=None, post=2.0, bars=2, r=0.03):
        """Thin metal railing, close-up only."""
        mat = mat or P("steel_riveted")
        with s.lod("near"):
            p = np.asarray(path, float)
            for i in range(len(p) - 1):
                a, b = p[i], p[i + 1]; L = np.linalg.norm(b - a); n = max(1, round(L / post))
                for t in np.linspace(0, 1, n + 1)[(1 if i else 0):]:
                    c = a + (b - a) * t; s.beam((c[0], y, c[1]), (c[0], y + h, c[1]), r * 1.6, r * 1.6, mat, ends=False)
                for k in range(bars + 1):
                    yy = y + h * (1 - k / (bars + 1)); w = r * (2.2 if k == 0 else 1.0)
                    s.beam((a[0], yy, a[1]), (b[0], yy, b[1]), w, w, mat, ends=False)

    def truss(s, p, q, depth, mat, w=0.3, bays=None, width=0.0, up=(0, 1, 0)):
        """Warren truss from p to q (top chord), 'depth' below; width > 0 makes a box girder of two."""
        p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); n = bays or max(2, round(L / depth)); up = np.asarray(up, float)
        side = np.cross((q - p) / L, up)
        for o in ((-width / 2, width / 2) if width else (0.0,)):
            a, b = p + side * o, q + side * o
            s.beam(a, b, w, w, mat); s.beam(a - up * depth, b - up * depth, w, w, mat)
            for i in range(n):
                t0, t1, tm = i / n, (i + 1) / n, (i + 0.5) / n
                m = a + (b - a) * tm - up * depth
                s.beam(a + (b - a) * t0, m, w * 0.7, w * 0.7, mat, ends=False); s.beam(m, a + (b - a) * t1, w * 0.7, w * 0.7, mat, ends=False)

    def prop(s, kind, x, y, z, yaw=0.0, scale=1.0, variant=0.0):
        """Shared instanced prop (tree, lamp, bench, flag ...); drawn by the props system."""
        p = s.world((x, y, z)); s.props.append((kind, float(p[0]), float(p[1]), float(p[2]), s._yaw + yaw, scale * float(np.linalg.norm(s._M[:3, 0])), variant))

    def mark(s, name, x, y, z, yaw=0.0):
        """Named point for the game (moving parts, sounds, spawn points)."""
        p = s.world((x, y, z)); s.marks[name] = [round(float(v), 3) for v in p] + [round(s._yaw + yaw, 4)]

    # ---------------------------------------------------------------- collision
    def solid_box(s, x0, y0, z0, x1, y1, z1):
        c = s.world(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)); k = float(np.linalg.norm(s._M[:3, 0]))
        if abs(s._M[1, 1] / k - 1.0) > 1e-4:   # tilted frame
            s.solid_hull([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]); return
        s.boxes.append([*map(float, c), abs(x1 - x0) / 2 * k, abs(y1 - y0) / 2 * k, abs(z1 - z0) / 2 * k, s._yaw])

    def solid_prism(s, o, y0, y1):
        o = norm_outline(o)
        if len(o) == 4:
            e = o[1] - o[0]; f = o[2] - o[1]; g = o[3] - o[2]
            if abs(e @ f) < 1e-3 * np.linalg.norm(e) * np.linalg.norm(f) and np.allclose(e, -g, atol=1e-3):
                c = o.mean(0); yaw = math.atan2(-e[1], e[0])
                with s.at(c[0], 0, c[1], yaw): s.solid_box(-np.linalg.norm(e) / 2, y0, -np.linalg.norm(f) / 2, np.linalg.norm(e) / 2, y1, np.linalg.norm(f) / 2)
                return
        if _is_convex(o): s.solid_hull([(p[0], y, p[1]) for p in o for y in (y0, y1)]); return
        pts, tri = triangulate(o)
        for t in _convex_parts(pts, tri): s.solid_hull([(p[0], y, p[1]) for p in pts[t] for y in (y0, y1)])

    def solid_hull(s, pts):
        p = s.world(np.asarray(pts, float))
        if np.ptp(p, axis=0).min() > 1e-3 or len(p) > 7: s.hulls.append(np.round(p, 3))

    # ---------------------------------------------------------------- output
    def surfaces(s, lod, origin=(0, 0, 0), sets=None):
        """Merged arrays per material set for one LOD bit."""
        out = []
        for st in sets or (FACADE, PLAIN, SIGN, LAWN):
            ps = [p for p in s.parts if p[0] & lod and p[1] == st]
            if not ps: continue
            n = np.cumsum([0] + [len(p[2]) for p in ps])
            V = np.concatenate([p[2] for p in ps]) - np.asarray(origin, float); T = np.concatenate([p[7] + o for p, o in zip(ps, n)])
            out.append(dict(name=SURFACE[st], vertex=V, normal=np.concatenate([p[3] for p in ps]), uv=np.concatenate([p[4] for p in ps]),
                            color=np.clip(np.concatenate([p[5] for p in ps]), 0, 1), custom0=np.concatenate([p[6] for p in ps]), index=T[:, [0, 2, 1]]))
        return out

    def tris(s, lod): return sum(len(p[7]) for p in s.parts if p[0] & lod)

    def bounds(s):
        v = np.concatenate([p[2] for p in s.parts]); return v.min(0), v.max(0)


@functools.lru_cache(16)
def _cap(font):
    g, _ = _glyphs("H", font, 0.09); return max(o[:, 1].max() for o, _ in g)


def _simple(prof, tol=0.18):
    """Drops profile points that barely change the outline."""
    p = [tuple(map(float, q)) for q in prof]; out = [p[0]]
    size = max(max(abs(q[0]) for q in p), p[-1][1] - p[0][1], 1e-6)
    for i in range(1, len(p) - 1):
        a, b, c = np.array(out[-1]), np.array(p[i]), np.array(p[i + 1]); d = c - a; L = np.linalg.norm(d)
        off = abs(d[0] * (b - a)[1] - d[1] * (b - a)[0]) / L if L > 1e-9 else 0.0
        if off > tol * 0.12 * size: out.append(p[i])
    return out + [p[-1]]


def _open_offset(o, d):
    t = np.gradient(o, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); return o + np.c_[-t[:, 1], t[:, 0]] * d


def _is_convex(o):
    a = np.roll(o, 1, 0); b = np.roll(o, -1, 0); c = (o[:, 0] - a[:, 0]) * (b[:, 1] - o[:, 1]) - (o[:, 1] - a[:, 1]) * (b[:, 0] - o[:, 0])
    return bool((c <= 1e-6).all() or (c >= -1e-6).all())


def _convex_parts(pts, tri):
    """Greedy merge of triangles into convex pieces, to keep collision light."""
    parts = [list(t) for t in tri]; changed = True
    def cv(ix):
        c = pts[ix].mean(0); ix = sorted(set(ix), key=lambda i: math.atan2(pts[i][1] - c[1], pts[i][0] - c[0])); q = pts[ix]
        return ix if _is_convex(q) else None
    A = lambda ix: abs(area(pts[sorted(set(ix), key=lambda i: math.atan2(pts[i][1] - pts[ix].mean(0)[1], pts[i][0] - pts[ix].mean(0)[0]))]))
    while changed and len(parts) > 1:
        changed = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                if len(set(parts[i]) & set(parts[j])) < 2: continue
                m = cv(parts[i] + parts[j])
                if m and abs(A(m) - A(parts[i]) - A(parts[j])) < 1e-3 * A(m) + 1e-6:
                    parts[i] = m; del parts[j]; changed = True; break
            if changed: break
    return parts
