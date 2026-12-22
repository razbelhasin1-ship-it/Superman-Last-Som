"""Texture painting in texel space. A garment's UVs are rasterised once to position, normal and
tangent maps; designs are drawn on front/back canvases in metres and projected onto the body."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def srgb(hexs):
    c = np.array([int(hexs[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return c


def lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Raster:
    """UV rasteriser. tris index `v`; uv is per corner (n,3,2) with v up."""

    def __init__(self, uv, size):
        self.size = size
        tri = np.full((size, size), -1, np.int32)
        bary = np.zeros((size, size, 3), np.float32)
        P = uv * [1, -1] + [0, 1]
        P = P * size - 0.5
        for k in range(len(P)):
            a, b, c = P[k]
            x0, y0 = np.floor(P[k].min(0) - 0.6).astype(int)
            x1, y1 = np.ceil(P[k].max(0) + 0.6).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, size - 1), min(y1, size - 1)
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(det) < 1e-12:
                continue
            w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / det
            w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / det
            w2 = 1 - w0 - w1
            m = (w0 > -0.02) & (w1 > -0.02) & (w2 > -0.02)
            if m.any():
                tri[ys[m], xs[m]] = k
                bary[ys[m], xs[m]] = np.stack([w0[m], w1[m], w2[m]], -1)
        self.mask = tri >= 0
        # grow islands outwards so filtering never samples the void
        self.src = ndi.distance_transform_edt(~self.mask, return_distances=False, return_indices=True)
        bary = np.clip(bary, 0, 1)
        self.tri, self.bary = tri, bary / np.maximum(bary.sum(-1, keepdims=True), 1e-6)

    def attr(self, corner):
        """Interpolate a per-corner attribute (n,3,...) over the texture."""
        out = np.zeros((self.size, self.size) + corner.shape[2:], np.float32)
        m = self.mask
        out[m] = np.einsum("ij,ij...->i...", self.bary[m], corner[self.tri[m]])
        return out

    def fill(self, img):
        return img[self.src[0], self.src[1]]


def tangent_frames(V, N, uv):
    """Per-corner tangent (+u) and bitangent (+v up) for normal-map construction."""
    e1, e2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    return t, b                      # metres per unit u, v (not normalised)


def normal_from_height(h, mm_per_px_u, mm_per_px_v, strength=1.0):
    """Tangent-space normal map from a height map in millimetres."""
    dx = ndi.sobel(h, 1, mode="nearest") / 8.0 / np.maximum(mm_per_px_u, 1e-3)
    dy = ndi.sobel(h, 0, mode="nearest") / 8.0 / np.maximum(mm_per_px_v, 1e-3)
    n = np.stack([-dx * strength, dy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


class Canvas:
    """A drawing board in body metres: x across (his left positive), z up."""

    def __init__(self, ppm=1400, x=(-0.75, 0.75), z=(-0.03, 1.95), ss=2):
        self.ppm, self.x, self.z, self.ss = ppm, x, z, ss
        self.w = int((x[1] - x[0]) * ppm)
        self.h = int((z[1] - z[0]) * ppm)

    def _px(self, pts):
        p = np.asarray(pts, float)
        return [((a - self.x[0]) * self.ppm * self.ss, (self.z[1] - b) * self.ppm * self.ss) for a, b in p]

    def poly(self, *polys, mirror=True):
        im = Image.new("L", (self.w * self.ss, self.h * self.ss), 0)
        d = ImageDraw.Draw(im)
        for p in polys:
            d.polygon(self._px(p), fill=255)
            if mirror:
                d.polygon(self._px([(-a, b) for a, b in p]), fill=255)
        return self._down(im)

    def stroke(self, width, *lines, mirror=True):
        im = Image.new("L", (self.w * self.ss, self.h * self.ss), 0)
        d = ImageDraw.Draw(im)
        w = max(1, int(round(width * self.ppm * self.ss)))
        for l in lines:
            for q in ([l, [(-a, b) for a, b in l]] if mirror else [l]):
                px = self._px(q)
                d.line(px, fill=255, width=w, joint="curve")
                for e in (px[0], px[-1]):
                    d.ellipse([e[0] - w / 2, e[1] - w / 2, e[0] + w / 2, e[1] + w / 2], fill=255)
        return self._down(im)

    def _down(self, im):
        return np.asarray(im.resize((self.w, self.h), Image.BOX), np.float32) / 255.0

    def sdf(self, mask):
        """Signed distance in metres, negative inside."""
        i = ndi.distance_transform_edt(mask > 0.5)
        o = ndi.distance_transform_edt(mask <= 0.5)
        return ((o - i) / self.ppm).astype(np.float32)

    def sample(self, img, X, Z):
        px = (X - self.x[0]) * self.ppm - 0.5
        py = (self.z[1] - Z) * self.ppm - 0.5
        return ndi.map_coordinates(img, [py, px], order=1, mode="nearest").astype(np.float32)


def noise3(p, scale, seed=0, octaves=4):
    """Cheap band-limited value noise on 3D points, roughly -1..1."""
    rng = np.random.default_rng(seed)
    out = np.zeros(p.shape[:-1], np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = rng.standard_normal((34, 34, 34)).astype(np.float32)
        q = (p * scale * 2 ** o + 100.5) % 32
        out += amp * ndi.map_coordinates(g, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="grid-wrap")
        tot += amp
        amp *= 0.5
    return out / tot


def save_rgb(path, rgb, a=None):
    x = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    if a is not None:
        x = np.concatenate([x, np.clip(a[..., None] * 255 + 0.5, 0, 255).astype(np.uint8)], -1)
    Image.fromarray(x).save(path, optimize=True)
