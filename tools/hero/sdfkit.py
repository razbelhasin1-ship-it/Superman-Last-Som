"""Solid wardrobe pieces as signed-distance fields around the body: evaluate on a local grid, run
marching cubes, simplify, colour by function and inherit skin weights from the body underneath."""
import numpy as np
from scipy.spatial import cKDTree
from skimage import measure


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def capsule(p, a, b, r0, r1=None):
    r1 = r0 if r1 is None else r1
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - (r0 + (r1 - r0) * t)


def ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def box(p, c, half, round_=0.0):
    q = np.abs(p - np.asarray(c)) - np.asarray(half) + round_
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - round_


def cylinder(p, c, axis, r, half):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    d = p - np.asarray(c)
    h = d @ axis
    rad = np.linalg.norm(d - h[..., None] * axis, axis=-1)
    a = np.stack([rad - r, np.abs(h) - half], -1)
    return np.minimum(a.max(-1), 0) + np.linalg.norm(np.maximum(a, 0), axis=-1)


def torus(p, c, axis, R, r):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    d = p - np.asarray(c)
    h = d @ axis
    rad = np.linalg.norm(d - h[..., None] * axis, axis=-1) - R
    return np.sqrt(rad ** 2 + h ** 2) - r


def polygon2d(x, z, pts):
    """Signed distance to a closed 2D polygon (negative inside)."""
    pts = np.asarray(pts, float)
    d = np.full(x.shape, 1e9)
    inside = np.zeros(x.shape, bool)
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        e = b - a
        wx, wz = x - a[0], z - a[1]
        t = np.clip((wx * e[0] + wz * e[1]) / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, (wx - e[0] * t) ** 2 + (wz - e[1] * t) ** 2)
        c = ((a[1] <= z) & (b[1] > z)) | ((b[1] <= z) & (a[1] > z))
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = a[0] + (z - a[1]) / (b[1] - a[1]) * e[0]
        inside ^= c & (x < xi)
    d = np.sqrt(d)
    return np.where(inside, -d, d)


def spline(pts, n=12, closed=False):
    """Catmull-Rom through control points."""
    p = np.asarray(pts, float)
    out = []
    m = len(p)
    for i in range(m if closed else m - 1):
        a = p[(i - 1) % m] if closed or i > 0 else 2 * p[0] - p[1]
        b, c = p[i], p[(i + 1) % m]
        d = p[(i + 2) % m] if closed or i + 2 < m else 2 * p[-1] - p[-2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
    if not closed:
        out.append(p[-1])
    return np.array(out)


class Field:
    """Signed distance to a triangle surface, from dense samples."""

    def __init__(self, v, tris, n=260000, seed=3):
        rng = np.random.default_rng(seed)
        a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        fn = np.cross(b - a, c - a)
        area = np.linalg.norm(fn, axis=1)
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, tris[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        t = rng.choice(len(tris), n, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        self.p = (v[tris[t]] * w[..., None]).sum(1)
        nn = (vn[tris[t]] * w[..., None]).sum(1)
        self.n = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        self.tree = cKDTree(self.p)

    def __call__(self, p, limit=0.09):
        s = p.shape[:-1]
        q = p.reshape(-1, 3)
        d, i = self.tree.query(q, k=6, distance_upper_bound=limit, workers=2)
        ok = np.isfinite(d[:, 0])
        out = np.full(len(q), limit)
        ii = np.minimum(i[ok], len(self.p) - 1)
        w = np.isfinite(d[ok]) / np.maximum(d[ok], 1e-5) ** 2
        w = np.where(np.isfinite(w), w, 0)
        diff = q[ok][:, None, :] - self.p[ii]
        plane = (diff * self.n[ii]).sum(-1)
        s1 = (plane * w).sum(1) / w.sum(1)            # smooth point-to-plane distance
        near = np.abs(s1)
        far = d[ok][:, 0]
        out[ok] = np.where(far < 0.012, s1, np.sign(s1) * np.maximum(near, far * 0.98))
        return out.reshape(s)


def grid(lo, hi, res):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / res).astype(int) + 1
    ax = [lo[k] + np.arange(n[k]) * res for k in range(3)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1), lo


def narrow(p, fn, res, step=4):
    """Evaluate fn exactly only near its surface; a coarse pass decides where that is."""
    from scipy.ndimage import map_coordinates
    n = np.array(p.shape[:3])
    if n.min() < step * 2:
        return fn(p)
    ix = [np.unique(np.r_[np.arange(0, k, step), k - 1]) for k in n]
    dc = fn(p[np.ix_(*ix)])
    co = [np.interp(np.arange(k), i, np.arange(len(i))) for k, i in zip(n, ix)]
    d = map_coordinates(dc, np.meshgrid(*co, indexing="ij"), order=1)
    near = np.abs(d) < step * res * 1.35
    d[near] = fn(p[near])
    return d


def mesh_sdf(lo, hi, res, fn, tris=None, smooth=1):
    """Evaluate fn on a grid and return (verts, faces). tris = simplification target."""
    p, o = grid(lo, hi, res)
    d = narrow(p, fn, res)
    v, f, _, _ = measure.marching_cubes(d, 0.0, gradient_direction="descent")
    v = v * res + o
    if smooth:
        v = taubin(v, f, smooth)
    if tris and len(f) > tris:
        v, f = decimate(v, f, tris)
    return v, f


def taubin(v, f, it):
    from scipy.sparse import coo_matrix
    n = len(v)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    a = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    a.data[:] = 1
    a = a.multiply(1 / np.maximum(a.sum(1), 1)).tocsr()
    for _ in range(it):
        v = v + 0.5 * (a @ v - v)
        v = v - 0.53 * (a @ v - v)
    return v


def decimate(v, f, target):
    import bpy
    me = bpy.data.meshes.new("d")
    me.from_pydata(v.tolist(), [], f.tolist())
    o = bpy.data.objects.new("d", me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new("d", "DECIMATE")
    m.ratio = min(1.0, target / len(f))
    dg = bpy.context.evaluated_depsgraph_get()
    e = o.evaluated_get(dg).to_mesh()
    e.calc_loop_triangles()
    nv = np.empty(len(e.vertices) * 3); e.vertices.foreach_get("co", nv)
    nf = np.empty(len(e.loop_triangles) * 3, np.int32); e.loop_triangles.foreach_get("vertices", nf)
    out = nv.reshape(-1, 3).copy(), nf.reshape(-1, 3).copy()
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    return out


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def project(v, fn, it=2, eps=0.0008):
    """Pull vertices back onto the exact zero surface after simplification; returns exact normals too."""
    def g(q):
        out = np.zeros_like(q)
        for k in range(3):
            e = np.zeros(3); e[k] = eps
            out[:, k] = fn(q + e) - fn(q - e)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    for _ in range(it):
        v = v - g(v) * np.clip(fn(v), -0.004, 0.004)[:, None] * 0.8
    return v, g(v)


class Skinner:
    """Weights for new geometry from the nearest body vertices (inverse-distance over a few)."""

    def __init__(self, v, w, ids):
        self.tree = cKDTree(v[ids]); self.w = w[ids]

    def __call__(self, p, k=6):
        d, i = self.tree.query(p, k=k)
        q = 1 / np.maximum(d, 0.004) ** 2
        w = (self.w[i] * q[..., None]).sum(1) / q.sum(1, keepdims=True)
        return trim(w)


def trim(w, n=4):
    """Keep the n strongest influences, renormalised."""
    idx = np.argsort(-w, 1)[:, :n]
    out = np.zeros_like(w)
    r = np.arange(len(w))[:, None]
    out[r, idx] = w[r, idx]
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)
