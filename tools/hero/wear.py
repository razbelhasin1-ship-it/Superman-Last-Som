"""Paint: the texel-space state of a fabric layer plus the drawing verbs suits are written in.
All designs are drawn on front and back canvases in body metres (x = his left, z up; mirrored by default)."""
import numpy as np
import paint as pt, sdfkit as sk


class Paint:
    def __init__(self, L, base, rough=0.62, metal=0.0):
        self.L, self.B, self.P, self.N, self.size = L, L.B, L.P, L.N, L.size
        self.X, self.Y, self.Z = self.P[..., 0], self.P[..., 1], self.P[..., 2]
        s = (self.size, self.size)
        self.front = pt.smooth(0.10, -0.10, self.N[..., 1])
        self.C = pt.Canvas()
        self.col = np.tile(pt.srgb(base), (*s, 1)).astype(np.float32)
        self.rough = np.full(s, rough, np.float32)
        self.metal = np.full(s, metal, np.float32)
        self.height = np.zeros(s, np.float32)                 # millimetres
        self.glow = np.zeros(s, np.float32)
        tl, dl = self.B.arm_t(self.P, "l"); tr, dr = self.B.arm_t(self.P, "r")
        self.armt = np.where(self.X > 0, tl, tr)              # 0 shoulder, 1 elbow, 2 wrist
        self.arm = pt.smooth(0.17, 0.215, np.abs(self.X)) * pt.smooth(1.16, 1.22, self.Z + np.abs(self.X) * 0.12)
        self.leg = pt.smooth(0.97, 0.93, self.Z) * (1 - self.arm)
        self._none = np.zeros((self.C.h, self.C.w), np.float32)

    # ---- masks
    def both(self, front, back=None):
        """Project a front canvas and a back canvas onto the body."""
        f = self.C.sample(front, self.X, self.Z) if front is not None else 0.0
        b = self.C.sample(back, self.X, self.Z) if back is not None else 0.0
        return f * self.front + b * (1 - self.front)

    def shape(self, front=None, back=None, mirror=True):
        """Polygons (lists of points, or lists of lists) to (mask, signed distance)."""
        def m(p):
            if p is None:
                return self._none
            if np.ndim(p[0]) == 1:
                p = [p]
            return self.C.poly(*p, mirror=mirror)
        f, b = m(front), m(back)
        far = lambda q, x: self.C.sdf(x) if q is not None else np.full_like(x, 9.0)
        return self.both(f, b), self.both(np.minimum(far(front, f), 0.05), np.minimum(far(back, b), 0.05))

    def lines(self, width, front=(), back=(), mirror=True):
        f = self.C.stroke(width, *front, mirror=mirror) if len(front) else self._none
        b = self.C.stroke(width, *back, mirror=mirror) if len(back) else self._none
        return self.both(f, b)

    def noise(self, scale, seed=0, stretch=(1, 1, 1), octaves=4):
        return pt.noise3(self.P * np.array(stretch, np.float32), scale, seed, octaves)

    # ---- colour
    def put(self, mask, c=None, rough=None, metal=None, glow=None):
        k = np.clip(mask, 0, 1)
        if c is not None:
            c = pt.srgb(c) if isinstance(c, str) else np.asarray(c)
            self.col = self.col * (1 - k[..., None]) + c.astype(np.float32) * k[..., None]
        if rough is not None: self.rough = self.rough * (1 - k) + rough * k
        if metal is not None: self.metal = self.metal * (1 - k) + metal * k
        if glow is not None: self.glow = self.glow * (1 - k) + glow * k

    def raise_(self, mask, mm):
        self.height = self.height + np.clip(mask, 0, 1) * mm

    # ---- tailoring
    def pipe(self, sdf, c=None, width=0.0018, mm=1.0, rough=0.4, metal=0.0, glow=None):
        """A raised cord along the edge of a shape (its signed distance)."""
        s = np.abs(sdf)
        self.height = self.height + mm * np.sqrt(np.clip(1 - (s / width) ** 2, 0, 1))
        if c is not None or glow is not None:
            self.put(pt.smooth(width * 1.15, width * 0.8, s), c, rough, metal, glow)

    def seam(self, front=(), back=(), mm=0.75, mirror=True, stitch=True):
        """Pressed seams with a stitched groove beside them."""
        f = self.C.sdf(self.C.stroke(0.0012, *front, mirror=mirror)) if len(front) else np.full_like(self._none, 0.05)
        b = self.C.sdf(self.C.stroke(0.0012, *back, mirror=mirror)) if len(back) else np.full_like(self._none, 0.05)
        d = self.both(np.clip(f, -0.01, 0.03), np.clip(b, -0.01, 0.03))
        self.height += mm * np.exp(-(d / 0.0013) ** 2)
        if stitch:
            self.height -= mm * 0.5 * np.exp(-((d - 0.0034) / 0.0012) ** 2)

    def ribs(self, mask, pitch=0.0105, mm=0.55, across=0.35, axis="z"):
        t = self.Z + across * np.abs(self.Y) if axis == "z" else np.abs(self.X)
        self.height += mask * mm * np.clip(np.sin(t * 2 * np.pi / pitch), -0.6, 1)

    def arm_band(self, t0, t1, c, rough=0.6, metal=0.0, mm=0.35):
        k = self.arm * pt.smooth(t0 - 0.012, t0 + 0.004, self.armt) * pt.smooth(t1 + 0.012, t1 - 0.004, self.armt)
        self.put(k, c, rough, metal); self.height += k * mm
        return k

    def folds(self, amount=1.0, arms=1.0, knees=1.0, waist=0.35, groin=0.9, seed=5):
        """Cloth gathering where the body bends."""
        kz = self.B.j("calf_l")[2]
        g = np.exp(-((self.Z - kz) / 0.075) ** 2) * 0.8 * knees * (1 - self.arm) + np.exp(-((self.Z - 0.95) / 0.06) ** 2) * groin * (1 - self.arm)
        g += np.exp(-((self.armt - 1.0) / 0.16) ** 2) * self.arm * arms
        g += np.exp(-((self.Z - 1.13) / 0.06) ** 2) * waist * (1 - self.arm)
        g += np.exp(-((np.abs(self.X) - 0.19) / 0.035) ** 2) * np.exp(-((self.Z - 1.42) / 0.05) ** 2) * 0.9
        n1 = self.noise(21, seed, (1, 1, 2.6)); n2 = self.noise(26, seed + 4, (2.2, 1, 1))
        self.height += amount * g * (1.7 * np.abs(n1) + 1.0 * n2)

    def baggy(self, mask, mm=3.0, seed=8):
        """Loose cloth: long soft creases."""
        n1 = self.noise(9, seed, (1.4, 1.4, 0.55), 3); n2 = self.noise(20, seed + 1, (1.3, 1.3, 0.7), 3)
        self.height += mask * mm * (1.4 * np.abs(n1) + 0.5 * np.abs(n2))

    def skin(self, mask):
        """Bare arms, in the same tone as the face."""
        import head
        n = 1 + 0.05 * self.noise(40, 31) + 0.04 * self.noise(160, 33)
        k = np.clip(mask, 0, 1)
        self.col = self.col * (1 - k[..., None]) + (head.SKIN.astype(np.float32) * n[..., None]) * k[..., None]
        self.rough = self.rough * (1 - k) + 0.5 * k
        self.metal *= 1 - k
        self.height = self.height * (1 - k) + 0.05 * self.noise(900, 35, octaves=2) * k

    def tone(self, k=0.05, scale=9, seed=2):
        self.col *= 1 + k * self.noise(scale, seed)[..., None]


spline = sk.spline
