"""The tight base layer shared by every suit, its paint maps, and body measurements."""
import numpy as np
import hero_data as hd, sdfkit as sk, paint as pt


def tri_faces(faces):
    t = []
    for f in faces:
        t.append((f[0], f[1], f[2]))
        if len(f) == 4:
            t.append((f[0], f[2], f[3]))
    return np.array(t)


def tri_corners(fuv):
    t = []
    for f in fuv:
        t.append((f[0], f[1], f[2]))
        if len(f) == 4:
            t.append((f[0], f[2], f[3]))
    return np.array(t)


def cut(m, g):
    """Split triangles along g = 0. Returns the new mesh and a per-face flag: True where g < 0."""
    f = m["f"]
    g = np.where(np.abs(g) < 1e-7, 1e-7, g)
    s = g[f] < 0
    n = s.sum(1)
    whole = (n == 0) | (n == 3)
    faces, flag = [f[whole]], [n[whole] == 3]
    keys = [k for k in m if k != "f"]
    new = {k: [m[k]] for k in keys}
    base, edge = len(m["v"]), {}
    def mid(a, b):
        nonlocal base
        k = (min(a, b), max(a, b))
        if k not in edge:
            t = g[k[0]] / (g[k[0]] - g[k[1]])
            for q in keys:
                new[q].append((m[q][k[0]] * (1 - t) + m[q][k[1]] * t)[None])
            edge[k] = base
            base += 1
        return edge[k]
    out, fl = [], []
    for t, ss in zip(f[~whole], s[~whole]):
        lone = ss.sum() == 1
        i = int(np.nonzero(ss == lone)[0][0])
        a, b, c = int(t[i]), int(t[(i + 1) % 3]), int(t[(i + 2) % 3])
        ab, ac = mid(a, b), mid(a, c)
        out += [(a, ab, ac), (ab, b, c), (ab, c, ac)]
        fl += [lone, not lone, not lone]
    if out:
        faces.append(np.array(out)); flag.append(np.array(fl))
    r = {k: np.concatenate(new[k]) for k in keys}
    r["f"] = np.concatenate(faces)
    if "n" in r:
        r["n"] = r["n"] / np.maximum(np.linalg.norm(r["n"], axis=1, keepdims=True), 1e-9)
    return r, np.concatenate(flag).astype(bool)


def subset(m, faces):
    f = m["f"][faces]
    u, inv = np.unique(f, return_inverse=True)
    r = {k: x[u] for k, x in m.items() if k != "f"}
    r["f"] = inv.reshape(-1, 3)
    return r


class Body:
    """Everything a suit needs to know about the wearer."""

    def __init__(self, h=None):
        h = h or hd.load()
        self.h = h
        b = h.base
        self.v = h.v
        self.w = h.w
        self.faces = [b.faces[i] for i in h.body_faces]
        self.fuv = [b.fuv[i] for i in h.body_faces]
        self.tris = tri_faces(self.faces)
        self.tuv = b.vt[tri_corners(self.fuv)]
        self.n = sk.normals(self.v, self.tris)
        self.bi = {n: i for i, n in enumerate(h.bones)}
        self.head_w = self.w[:, self.bi["head"]] + self.w[:, self.bi["neck_01"]]
        fingers = [i for n, i in self.bi.items() if n[:5] in ("hand_", "thumb", "index", "middl", "ring_", "pinky")]
        self.hand_w = self.w[:, fingers].sum(1)
        self.foot_w = self.w[:, [self.bi[n] for n in ("foot_l", "foot_r", "ball_l", "ball_r")]].sum(1)
        self.smooth = self._smooth()
        self.skin = sk.Skinner(self.v, self.w, h.body_verts)
        self._f = {}

    def j(self, n):
        return self.h.head[self.bi[n]].copy()

    def _adj(self):
        from scipy.sparse import coo_matrix
        t = self.tris
        i = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
        j = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
        n = len(self.v)
        a = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
        a.data[:] = 1
        return a.multiply(1 / np.maximum(a.sum(1), 1)).tocsr()

    def _smooth(self):
        """Body with skin-level detail removed: what a fabric layer would actually drape over."""
        a = self._adj()
        v = self.v.copy()
        z, x, y = v[:, 2], np.abs(v[:, 0]), v[:, 1]
        k = np.zeros(len(v))
        def blob(c, r):
            d = np.sqrt((x - c[0]) ** 2 + ((y - c[1]) * 0.6) ** 2 + (z - c[2]) ** 2)
            return pt.smooth(r, r * 0.45, d)
        front = pt.smooth(0.02, -0.03, y)
        k = np.maximum(k, blob((0.10, -0.14, 1.355), 0.085) * front)      # chest
        k = np.maximum(k, blob((0.0, -0.12, 1.10), 0.07) * front)         # navel
        k = np.maximum(k, blob((0.0, -0.05, 0.90), 0.16))                 # groin
        for _ in range(70):
            v = v + (k * 0.8)[:, None] * (a @ v - v)
        body = np.clip(1 - self.head_w - self.hand_w, 0, 1)
        for _ in range(3):
            v = v + (0.5 * body)[:, None] * (a @ v - v)
            v = v - (0.52 * body)[:, None] * (a @ v - v)
        return v

    def field(self, which="body"):
        """Signed distance to a region of the smoothed body."""
        if which not in self._f:
            t = self.tris
            if which == "body":
                sel = t
            elif which == "head":
                sel = t[(self.head_w[t] > 0.02).all(1)]
            elif which == "torso":
                arm = self.w[:, [self.bi[n] for n in ("upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r")]].sum(1) + self.hand_w
                sel = t[(arm[t] < 0.6).all(1)]
            elif which in ("arm_l", "arm_r"):
                s = which[-1]
                m = self.w[:, [self.bi["upperarm_" + s], self.bi["lowerarm_" + s]]].sum(1)
                hand = self.hand_w * (np.sign(self.v[:, 0]) == (1 if s == "l" else -1))
                sel = t[((m + hand)[t] > 0.3).all(1)]
            elif which in ("leg_l", "leg_r"):
                s = which[-1]
                m = self.w[:, [self.bi[n + s] for n in ("thigh_", "calf_", "foot_", "ball_")]].sum(1)
                sel = t[(m[t] > 0.5).all(1)]
            self._f[which] = sk.Field(self.smooth, sel, 240000 if which == "body" else 120000)
        return self._f[which]

    def slice(self, z, xmax=0.3):
        """Half-width, front y, back y of the torso/neck at height z."""
        m = np.abs(self.smooth[:, 2] - z) < 0.012
        m &= np.isin(np.arange(len(self.v)), self.h.body_verts) & (np.abs(self.v[:, 0]) < xmax)
        p = self.smooth[m]
        return p[:, 0].max(), p[:, 1].min(), p[:, 1].max()

    def arm_t(self, p, s="l"):
        """0 at the shoulder, 1 at the elbow, 2 at the wrist, plus distance and angle around the arm."""
        sgn = 1.0 if s == "l" else -1.0
        q = p * [sgn, 1, 1]
        S, E, W = self.j("upperarm_l"), self.j("lowerarm_l"), self.j("hand_l")
        out = np.zeros(q.shape[:-1]); best = np.full(q.shape[:-1], 1e9)
        for k, (a, b) in enumerate(((S, E), (E, W))):
            ab = b - a
            t = ((q - a) @ ab) / (ab @ ab)
            tc = np.clip(t, 0 if k else -0.4, 1 if not k else 1.4)
            d = np.linalg.norm(q - (a + tc[..., None] * ab), axis=-1)
            m = d < best
            out = np.where(m, tc + k, out); best = np.minimum(best, d)
        return out, best


class Layer:
    """The skin-tight fabric layer with paint maps at a given texture size."""

    def __init__(self, B, size=2048, offset=0.0045, neck=0.72, drop=None):
        self.B, self.size = B, size
        t = B.tris
        keep = (B.head_w[t] < neck).all(1) & (B.hand_w[t] < 0.86).all(1) & (B.foot_w[t] < 0.9).all(1)
        if drop is not None:
            keep &= ~drop(B.smooth[t].mean(1))
        self.tid = np.nonzero(keep)[0]
        t = t[keep]
        used, inv = np.unique(t, return_inverse=True)
        self.used = used
        self.f = inv.reshape(-1, 3)
        n = sk.normals(B.smooth, B.tris)
        self.v = B.smooth[used] + n[used] * offset
        self.n = sk.normals(self.v, self.f)
        self.w = sk.trim(B.w[used])
        uv = B.tuv[keep]
        lo, hi = uv.reshape(-1, 2).min(0) - 0.004, uv.reshape(-1, 2).max(0) + 0.004
        self.uv_lo, self.uv_sz = lo, hi - lo
        self.uv = (uv - lo) / (hi - lo)
        r = self.r = pt.Raster(self.uv, size)
        V, N = self.v[self.f], self.n[self.f]
        self.P = r.fill(r.attr(V)).astype(np.float32)
        nn = r.fill(r.attr(N))
        self.N = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6)
        tu, tb = pt.tangent_frames(V, N, self.uv)
        mu = np.linalg.norm(tu, axis=1) / size * 1000
        mv = np.linalg.norm(tb, axis=1) / size * 1000
        self.mu = r.fill(np.where(r.mask, mu[r.tri], 0)).astype(np.float32)
        self.mv = r.fill(np.where(r.mask, mv[r.tri], 0)).astype(np.float32)

    def corners(self):
        """One vertex per (position, uv) pair, as a GPU wants them."""
        key = np.c_[self.f.reshape(-1), np.round(self.uv.reshape(-1, 2) * 65536).astype(np.int64)]
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        i = u[:, 0].astype(int)
        return {"v": self.v[i], "n": self.n[i], "w": self.w[i], "uv": self.uv.reshape(-1, 2)[first], "f": inv.reshape(-1, 3)}

    def export(self, *keep):
        """The wearable mesh, trimmed cleanly where any of the keep functions is positive."""
        m = self.corners()
        for g in keep:
            m, inside = cut(m, g(m["v"]))
            m = subset(m, inside)
        return m

    def ao(self, rays=48, reach=0.35, extra=None):
        """Ambient occlusion per vertex, spread over the texture."""
        from mathutils.bvhtree import BVHTree
        from mathutils import Vector
        vs = [self.v]; fs = [self.f]; o = len(self.v)
        b = self.B
        vs.append(b.smooth); fs.append(b.tris + o); o += len(b.smooth)
        for e in extra or []:
            vs.append(e["v"]); fs.append(e["f"] + o); o += len(e["v"])
        bvh = BVHTree.FromPolygons(np.concatenate(vs).tolist(), np.concatenate(fs).tolist())
        rng = np.random.default_rng(1)
        d = rng.standard_normal((rays, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        out = np.zeros(len(self.v))
        for i in range(len(self.v)):
            n = self.n[i]
            p = Vector(self.v[i] + n * 0.004)
            dd = d * np.sign(d @ n)[:, None]
            c = dd @ n
            hit = 0.0
            for k in range(rays):
                r = bvh.ray_cast(p, Vector(dd[k]), reach)
                if r[0] is not None:
                    hit += c[k] * (1 - 0.5 * r[3] / reach)
            out[i] = 1 - hit / c.sum()
        return self.r.fill(self.r.attr(out[self.f][..., None]))[..., 0]


if __name__ == "__main__":
    B = Body()
    for z in (1.72, 1.66, 1.62, 1.58, 1.54, 1.50, 1.45, 1.38, 1.30, 1.22, 1.15, 1.10, 1.04, 0.98, 0.93):
        print(z, [round(float(x), 3) for x in B.slice(z, 0.2 if z > 1.2 else 0.3)])
    f = B.v[(B.foot_w > 0.5) & (B.v[:, 0] > 0) & np.isin(np.arange(len(B.v)), B.h.body_verts)]
    print("foot", f.min(0).round(3), f.max(0).round(3))
    for t in (0.5, 1.3, 1.6, 1.9):
        S, E, W = B.j("upperarm_l"), B.j("lowerarm_l"), B.j("hand_l")
        c = S + (E - S) * t if t < 1 else E + (W - E) * (t - 1)
        p = B.v[np.abs(B.arm_t(B.v)[0] - t) < 0.03]; p = p[p[:, 0] > 0.15]
        print("arm r", t, c.round(3), np.linalg.norm(p - c, axis=1).mean().round(3))
    calf = B.v[(np.abs(B.v[:, 2] - 0.40) < 0.02) & (B.v[:, 0] > 0)]
    print("calf", calf.min(0).round(3), calf.max(0).round(3))
    L = Layer(B, 512)
    print("layer", len(L.v), len(L.f), "coverage", L.r.mask.mean().round(3), "mm/px", np.median(L.mu[L.r.mask]).round(2))
