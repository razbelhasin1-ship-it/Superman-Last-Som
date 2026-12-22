"""The shared head: skin, brows, beard, curls, eyes, teeth, lashes and every facial shape."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import garment as gm, hero_data as hd, mh, paint as pt, parts as pa, sdfkit as sk

SKIN = pt.srgb("#A06E4C")
HAIR = pt.srgb("#1E1714")
MASKS = mh.MPFB + "/textures/mpfb_%s.jpg"

# Facial shapes the game drives, as mixes of the CC0 expression units.
SHAPES = {
    "blink_l": {"eye-left-closure": 1.0, "eyebrows-left-down": 0.06},
    "blink_r": {"eye-right-closure": 1.0, "eyebrows-right-down": 0.06},
    "squint": {"eye-left-slit": 0.75, "eye-right-slit": 0.75, "eyebrows-left-down": 0.25, "eyebrows-right-down": 0.25},
    "wide": {"eye-left-opened-up": 0.8, "eye-right-opened-up": 0.8, "eyebrows-left-up": 0.3, "eyebrows-right-up": 0.3},
    "brow_up": {"eyebrows-left-up": 0.8, "eyebrows-right-up": 0.8},
    "brow_down": {"eyebrows-left-down": 0.9, "eyebrows-right-down": 0.9},
    "brow_inner": {"eyebrows-left-inner-up": 0.8, "eyebrows-right-inner-up": 0.8},
    "smile": {"mouth-corner-puller": 0.85, "eye-left-slit": 0.16, "eye-right-slit": 0.16, "mouth-retraction": 0.12},
    "jaw_open": {"mouth-open": 1.0},
    "v_aa": {"mouth-open": 0.62, "mouth-part-later": 0.15},
    "v_eh": {"mouth-open": 0.38, "mouth-retraction": 0.28, "mouth-part-later": 0.15},
    "v_ih": {"mouth-open": 0.20, "mouth-retraction": 0.35, "mouth-part-later": 0.25},
    "v_oo": {"mouth-open": 0.16, "mouth-pursing": 0.65, "mouth-protusion": 0.30},
    "v_ow": {"mouth-open": 0.40, "mouth-pursing": 0.42, "mouth-protusion": 0.20},
    "v_mbp": {"mouth-compression": 0.75},
    "v_fv": {"mouth-open": 0.07, "mouth-compression": 0.25, "mouth-upward-retraction": 0.22},
    "v_s": {"mouth-open": 0.07, "mouth-retraction": 0.28, "mouth-part-later": 0.38},
    "blow": {"mouth-open": 0.20, "mouth-pursing": 0.95, "mouth-protusion": 0.45},
}


def beard_field(P):
    """Signed-ish field: positive where the beard grows (metres to its edge, roughly)."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    # cheek line: from the sideburn in front of the ear, curving down to the moustache
    t = np.clip((y + 0.155) / 0.115, 0, 1)                       # 0 at the lips, 1 at the ear
    top = 1.6985 + 0.0005 * 0 + 0.012 * t ** 0.8 + 0.047 * pt.smooth(0.62, 1.0, t) - 0.010 * np.sin(np.pi * np.clip(t, 0, 1)) ** 2
    low = 1.628 - 0.018 * pt.smooth(0.2, 0.9, t)                 # neck line
    back = 0.030 - (y + 0.030)                                   # stop in front of the ear
    f = np.minimum(np.minimum(top - z, z - low), back)
    return f


def lip_mask():
    return np.asarray(Image.open(MASKS % "lips").convert("L"), np.float32) / 255


class Head:
    def __init__(self, B, size=2048):
        self.B, self.h, b = B, B.h, B.h.base
        t = B.tris
        sel = (B.head_w[t] > 0.02).all(1)
        # drop the back of the mouth cavity and the inner lids nobody sees
        self.tid = np.nonzero(sel)[0]
        tri, tuv = t[sel], B.tuv[sel]
        # UV islands -> a head-only layout
        key = np.round(tuv.reshape(-1, 2) * 1e5).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n = inv.max() + 1
        g = coo_matrix((np.ones(len(inv) * 2), (np.r_[inv[:, 0], inv[:, 1]], np.r_[inv[:, 1], inv[:, 2]])), (n, n))
        _, lab = connected_components(g, directed=False)
        fl = lab[inv[:, 0]]
        uv = tuv.copy()
        order = sorted(np.unique(fl), key=lambda l: -(fl == l).sum())
        boxes = {0: (0.004, 0.004, 0.540, 0.996)}
        x, y, rowh = 0.556, 0.010, 0.0
        self.island = np.zeros(len(tri), int)
        s0 = None
        for k, l in enumerate(order):
            m = fl == l
            q = tuv[m].reshape(-1, 2)
            lo, hi = q.min(0), q.max(0)
            self.island[m] = k
            if k == 0:
                s = min(0.536 / (hi[0] - lo[0]), 0.992 / (hi[1] - lo[1])); s0 = s
                uv[m] = (tuv[m] - lo) * s + [0.004, 0.004]
                continue
            s = s0 * (0.62 if k < 3 else 0.5)
            w, hh = (hi - lo) * s
            if x + w > 0.995:
                x, y, rowh = 0.556, y + rowh + 0.012, 0.0
            uv[m] = (tuv[m] - lo) * s + [x, y]
            x += w + 0.012; rowh = max(rowh, hh)
        self.pack_top = y + rowh
        assert self.pack_top < 1.0, self.pack_top
        self.tri, self.uv, self.tuv = tri, uv, tuv
        self.size = size
        r = self.r = pt.Raster(uv, size)
        V, N = B.v[tri], B.n[tri]
        self.P = r.fill(r.attr(V)).astype(np.float32)
        nn = r.fill(r.attr(N)); self.N = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6)
        self.old_uv = r.fill(r.attr(tuv)).astype(np.float32)
        tu, tb = pt.tangent_frames(V, N, uv)
        mu, mv = np.linalg.norm(tu, axis=1) / size * 1000, np.linalg.norm(tb, axis=1) / size * 1000
        self.mu = r.fill(np.where(r.mask, mu[r.tri], 0)).astype(np.float32)
        self.mv = r.fill(np.where(r.mask, mv[r.tri], 0)).astype(np.float32)

    def mask(self, name, blur=1.5):
        im = np.asarray(Image.open(MASKS % name).convert("L"), np.float32) / 255
        H, W = im.shape
        im = ndi.gaussian_filter(im, blur)
        return ndi.map_coordinates(im, [(1 - self.old_uv[..., 1]) * H - 0.5, self.old_uv[..., 0] * W - 0.5], order=1, mode="nearest")

    # ------------------------------------------------------------ skin
    def paint(self):
        P, N, B = self.P, self.N, self.B
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        S = self.size
        col = np.tile(SKIN, (S, S, 1)).astype(np.float32)
        h = np.zeros((S, S), np.float32)
        rough = np.full((S, S), 0.52, np.float32)
        def tint(m, c, k=1.0):
            nonlocal col
            c = pt.srgb(c) if isinstance(c, str) else c
            col = col * (1 - (m * k)[..., None]) + np.asarray(c, np.float32) * (m * k)[..., None]
        def spot(c, r, soft=1.0):
            d = np.sqrt((np.abs(x) - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / r
            return np.exp(-(d * soft) ** 2)
        n1, n2, n3 = pt.noise3(P, 24, 3), pt.noise3(P, 90, 7), pt.noise3(P, 300, 11, 2)
        col *= (1 + 0.035 * n1 + 0.03 * n2 + 0.02 * n3)[..., None]
        # blood close to the surface
        tint(spot((0.042, -0.118, 1.715), 0.026), "#A9603F", 0.55)
        tint(spot((0.0, -0.172, 1.722), 0.015), "#A65C3E", 0.6)
        tint(self.mask("ears"), "#9C5C40", 0.55)
        tint(spot((0.0, -0.135, 1.655), 0.022), "#9A6446", 0.35)
        tint(spot((0.030, -0.146, 1.742), 0.012), "#85563D", 0.55)          # under the eyes
        tint(np.clip(self.mask("eyelids"), 0, 1), "#8A5A41", 0.6)
        tint(spot((0.0, -0.125, 1.815), 0.045), "#AE7B57", 0.45)            # forehead catches the sun
        tint(pt.smooth(1.60, 1.54, z), "#96653F", 0.3)
        lips = self.mask("lips", 2.0)
        tint(lips, "#8E4F42", 0.85)
        h += lips * 0.10 * np.sin(x * 2 * np.pi / 0.0021 + 2.5 * n2)
        rough -= 0.12 * lips
        inner = np.clip(self.mask("inside-mouth", 1.0), 0, 1)
        tint(inner, "#5C2522", 0.95)
        rough -= 0.2 * inner
        # freckles and pores
        rng = np.random.default_rng(5)
        fr = rng.random((S // 6, S // 6)) > 0.988
        fr = ndi.zoom(ndi.gaussian_filter(fr.astype(np.float32), 0.7), S / (S // 6), order=1)[:S, :S]
        fr = np.pad(fr, ((0, S - fr.shape[0]), (0, S - fr.shape[1])))
        tint(np.clip(fr * 2.2, 0, 1) * (spot((0.035, -0.13, 1.722), 0.035) + spot((0, -0.16, 1.73), 0.03)).clip(0, 1), "#6E4730", 0.4)
        pore = ndi.gaussian_filter(rng.standard_normal((S, S)).astype(np.float32), 1.2)
        h += 0.055 * pore / pore.std() * (1 - lips) * pt.smooth(1.60, 1.66, z)
        # faint expression lines
        fy = pt.smooth(-0.07, -0.11, y) * pt.smooth(0.060, 0.045, np.abs(x))
        for zz in (1.798, 1.811, 1.825):
            d = z - zz - 0.0025 * np.cos(x * 60)
            h -= 0.16 * fy * np.exp(-(d / 0.0011) ** 2)
        for a, b in (((0.0225, 1.7205), (0.0345, 1.690)),):                # smile lines
            t = np.clip((1.7205 - z) / 0.0305, 0, 1)
            cx = a[0] + (b[0] - a[0]) * t ** 0.8
            h -= 0.22 * np.exp(-((np.abs(x) - cx) / 0.0016) ** 2) * pt.smooth(-0.09, -0.12, y) * np.clip(np.sin(np.pi * t), 0, 1) ** 0.6

        self.skin_only = col.copy()                       # what other suits' bare arms borrow
        hair = np.zeros((S, S), np.float32)
        # beard shadow under the shells
        bf = beard_field(P)
        front = y < 0.02
        bd = pt.smooth(-0.004, 0.010, bf + 0.004 * n2) * front * (1 - lips) * (1 - inner)
        soul = np.exp(-((np.abs(x) - 0.013) / 0.007) ** 2) * np.exp(-((z - 1.672) / 0.0045) ** 2)   # thin beside the soul patch
        bd *= 1 - 0.45 * soul
        str_ = ndi.gaussian_filter(rng.standard_normal((S, S)).astype(np.float32), (2.4, 0.8)); str_ /= str_.std()
        hair = np.maximum(hair, bd * np.clip(0.80 + 0.14 * str_, 0, 1))
        h += bd * 0.12 * str_
        # scalp under the curls, and the faded sides
        sc = scalp_field(P)
        cap = pt.smooth(-0.002, 0.007, sc + 0.003 * n2 + 0.0015 * n3)
        hair = np.maximum(hair, cap * np.clip(0.86 + 0.12 * str_, 0, 1))
        # brows, hair by hair, with a nick through the left one
        brow = self.brows()
        hair = np.maximum(hair, brow)
        h += brow * 0.18
        col = col * (1 - hair[..., None]) + HAIR.astype(np.float32) * (1 + 0.12 * str_[..., None]) * hair[..., None]
        rough = rough + 0.12 * hair
        # lash line
        self.hair_mask, self.height = hair, h
        return np.clip(col, 0, 1), np.clip(rough, 0.2, 0.9), h

    def brow_line(self, t):
        """Centre line of a brow from the inner (0) to the outer end (1): |x|, z."""
        return 0.0125 + 0.0415 * t, 1.7755 + 0.0075 * np.sin(np.pi * (t * 0.86 + 0.05)) ** 1.0 - 0.0045 * t ** 2.5

    def brows(self):
        S = self.size
        P = self.P
        x, z = P[..., 0], P[..., 2]
        ax = np.abs(x)
        t = (ax - 0.0125) / 0.0415
        lx, lz = self.brow_line(np.clip(t, 0, 1))
        w = 0.0052 * np.clip(np.sin(np.pi * np.clip(t * 0.80 + 0.20, 0, 1)), 0, 1) ** 0.7 + 0.0006
        d = (z - lz) / w
        body = np.clip(1 - np.abs(d) ** 2.2, 0, 1) * pt.smooth(-0.05, 0.06, t) * pt.smooth(1.06, 0.92, t) * (P[..., 1] < -0.06)
        # strands fan upwards near the nose and lie along the brow further out
        ang = 1.15 - 1.05 * np.clip(t * 1.6, 0, 1)
        u = (ax * np.cos(ang) + z * np.sin(ang)); v = (-ax * np.sin(ang) + z * np.cos(ang))
        q = np.stack([u * 0.22, v, np.zeros_like(u)], -1)
        s = pt.noise3(q, 1500, 17, 2)
        m = np.clip(body * 1.25 * (0.72 + 0.75 * s), 0, 1)
        nick = np.exp(-(((x - 0.0405) + (z - 1.782) * 0.45) / 0.0013) ** 2)         # through his left brow
        return m * (1 - 0.95 * nick)


def scalp_field(P):
    """Positive on the hair-bearing scalp; metres to the hairline, roughly."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    front = 1.8335 + 0.35 * x ** 1.6 * 1.2 - 0.02 * np.exp(-(x / 0.012) ** 2)            # forehead line, slight peak
    # temples: the line falls from the forehead corner to the sideburn in front of the ear
    t = np.clip((y + 0.125) / 0.085, 0, 1)
    side = 1.846 - 0.028 * t - 0.050 * pt.smooth(0.25, 0.75, t) - 0.050 * pt.smooth(0.72, 1.0, t)
    low = np.where(y > -0.005, 1.745 - 0.085 * pt.smooth(0.0, 0.055, y), side)          # round behind the ear to the nape
    f1 = z - np.where(y < -0.10, np.maximum(front, side), np.maximum(low, np.where(y < -0.06, side, low)))
    return f1


def curl_shells(B, layers=7, tris=780):
    """Tight curls grown as shells: longer on top, cropped at the sides and nape. UV = place on the scalp,
    UV2 = (height of this shell 0-1, how dense it grows)."""
    F = B.field("head")
    def thick(p):
        z, y = p[..., 2], p[..., 1]
        top = pt.smooth(1.795, 1.852, z + 0.14 * np.clip(y + 0.03, -0.06, 0.03))
        return 0.0048 + 0.0165 * top + 0.0060 * top * pt.smooth(-0.02, -0.085, y)
    def fn(p):
        return np.maximum(F(p, 0.06) - 0.0008, -scalp_field(p) - 0.003)
    v, f = sk.mesh_sdf([-0.105, -0.175, 1.655], [0.105, 0.085, 1.935], 0.0042, fn, tris * 2, 1)
    n = sk.normals(v, f)
    skin = np.abs(F(v, 0.06)) < 0.004                           # keep the outside sheet only
    f = f[skin[f].all(1) & (n[f].sum(1) @ np.array([0, 0.15, 0.3]) > -2.0)]
    u, inv = np.unique(f, return_inverse=True); v, n, f = v[u], n[u], inv.reshape(-1, 3)
    c = np.array([0, -0.030, 1.765])
    # flat map of the scalp seen from the crown
    d = v - c; pole = np.array([0, 0.30, 0.954]); d /= np.linalg.norm(d, axis=1, keepdims=True)
    th = np.arccos(np.clip(d @ pole, -1, 1)); ex = np.array([1.0, 0, 0]); ey = np.cross(pole, ex)
    az = np.arctan2(d @ ey, d @ ex)
    uv = np.stack([np.cos(az), np.sin(az)], 1) * (th * 0.098)[:, None]     # roughly metres
    grow = pt.smooth(-0.001, 0.010, scalp_field(v))
    T = thick(v) * (0.35 + 0.65 * grow)
    out = {k: [] for k in ("v", "n", "uv", "f", "c", "u2")}
    for k in range(layers):
        s = (k + 1) / layers
        out["v"].append(v + n * (T * s)[:, None]); out["n"].append(n); out["uv"].append(uv); out["f"].append(f + k * len(v))
        out["c"].append(np.tile([*HAIR, 1.0], (len(v), 1))); out["u2"].append(np.c_[np.full(len(v), s), grow])
    return {k: np.concatenate(x) for k, x in out.items()}


def curl_texture(size=512, n=13):
    """Tileable coils: RG = slope, B = height. Each strand clump winds in a ring."""
    rng = np.random.default_rng(4)
    y, x = np.mgrid[0:size, 0:size] / size * n
    h = np.zeros((size, size))
    cells = [(i + 0.5 + rng.uniform(-0.32, 0.32), j + 0.5 + rng.uniform(-0.32, 0.32), rng.uniform(0.30, 0.46), rng.uniform(0.6, 1.0), rng.uniform(0, 6.28), rng.choice([-1, 1]))
             for i in range(n) for j in range(n)]
    for cx, cy, r, top, ph, hand in cells:
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                if not (-1 < cx + ox < n + 1 and -1 < cy + oy < n + 1):
                    continue
                dx, dy = x - cx - ox, y - cy - oy
                q = np.hypot(dx, dy)
                a = np.arctan2(dy, dx) * hand + ph
                spiral = r * (0.62 + 0.38 * ((a / (2 * np.pi)) % 1.0))
                coil = np.exp(-((q - spiral) / 0.15) ** 2) + 0.55 * np.exp(-(q / 0.11) ** 2)
                h = np.maximum(h, np.clip(coil, 0, 1) * top)
    h = ndi.gaussian_filter(h, 1.2, mode="wrap")
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 5; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 5
    return np.stack([np.clip(0.5 - gx * 0.5, 0, 1), np.clip(0.5 + gy * 0.5, 0, 1), h], -1)


def shapes(B, ids):
    """Delta positions per shape for the given base vertex ids."""
    out = {}
    for name, mix in SHAPES.items():
        d = np.zeros((len(ids), 3))
        for u, k in mix.items():
            d += B.h.unit[u][ids] * k
        out[name] = d
    return out
