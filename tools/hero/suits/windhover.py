"""01 Windhover. Slate suit, cream wing yoke across the collarbones, saffron metalwork, hawk collar."""
import numpy as np
import paint as pt, parts as pa, sdfkit as sk
from wear import Paint, spline

SLATE, DEEP, CREAM, RUSSET, SAFF, BAR = "#2B3642", "#1D2630", "#E8DCC3", "#B8481C", "#F0A32A", "#33201A"

# The hanging bird: long stepped wings, a small diamond head, a fanned tail. Open at the centre.
WING = [(0.0125, 1.4150), (0.034, 1.4330), (0.066, 1.4465), (0.104, 1.4610), (0.152, 1.4880), (0.133, 1.4610), (0.1135, 1.4475),
        (0.1270, 1.4460), (0.108, 1.4300), (0.0860, 1.4255), (0.0985, 1.4205), (0.079, 1.4085), (0.0570, 1.4080), (0.0675, 1.3995),
        (0.046, 1.3935), (0.0165, 1.3985)]
HEAD = [(0.0, 1.4400), (0.0085, 1.4245), (0.0, 1.4060), (-0.0085, 1.4245)]


def tail_blade(deg, length, w=0.0082):
    a = np.radians(deg)
    d, n = np.array([np.sin(a), -np.cos(a)]), np.array([np.cos(a), np.sin(a)])
    o = np.array([0.0, 1.3985])
    return [o + d * 0.004, o + d * length * 0.42 + n * w, o + d * length, o + d * length * 0.42 - n * w]


def feathers():
    """Four primaries a side, sweeping out from the sternum, longest at the shoulder."""
    out = []
    tips = [(0.060, 1.312, 0.030), (0.118, 1.330, 0.032), (0.176, 1.362, 0.034), (0.245, 1.398, 0.038)]
    roots = [(0.0, 1.392), (0.020, 1.408), (0.050, 1.425), (0.095, 1.445)]
    for (tx, tz, w), (rx, rz) in zip(tips, roots):
        d = np.array([tx - rx, tz - rz]); L = np.hypot(*d); d /= L
        n = np.array([-d[1], d[0]])
        c = lambda t, s: np.array([rx, rz]) + d * L * t + n * (s * w + 0.030 * np.sin(np.pi * t) * 0.6)
        up = [c(t, 1.15 * (1 - t ** 3) + 0.05) for t in np.linspace(0, 1, 14)]
        dn = [c(t, -0.75 * (1 - t ** 4)) for t in np.linspace(1, 0, 14)]
        out.append(np.array(up + dn))
    return out


def yoke_front():
    return np.array([(0, 1.385), (0.05, 1.40), (0.12, 1.425), (0.19, 1.445), (0.27, 1.452), (0.315, 1.435), (0.352, 1.418),
                     (0.44, 1.50), (0.44, 1.70), (0, 1.70)])


def yoke_back():
    return np.array([(0, 1.30), (0.03, 1.335), (0.085, 1.375), (0.15, 1.405), (0.22, 1.43), (0.29, 1.440), (0.352, 1.418),
                     (0.44, 1.50), (0.44, 1.70), (0, 1.70)])


def paint(L):
    p = Paint(L, SLATE)
    C, X, Y, Z = p.C, p.X, p.Y, p.Z

    # Side panels: deeper cloth with ribbing that lets the torso bend.
    side, sd = p.shape([(0.118, 1.36), (0.30, 1.41), (0.30, 1.00), (0.128, 1.012), (0.100, 1.12), (0.098, 1.22)],
                       [(0.126, 1.36), (0.30, 1.41), (0.30, 1.00), (0.140, 1.012), (0.104, 1.12), (0.106, 1.22)])
    side = side * (1 - p.arm)
    p.put(side, DEEP, 0.7); p.ribs(side); p.pipe(np.where(p.arm < 0.5, sd, 1), width=0.0016, mm=0.7)
    thigh, td = p.shape([(0.0, 0.985), (0.055, 0.96), (0.098, 0.84), (0.112, 0.66), (0.118, 0.52), (0.09, 0.50), (0.02, 0.80), (0, 0.86)],
                        [(0.0, 0.985), (0.045, 0.94), (0.085, 0.84), (0.108, 0.66), (0.118, 0.52), (0.09, 0.50), (0.02, 0.80), (0, 0.86)])
    p.put(thigh, DEEP, 0.7); p.pipe(td, width=0.0014, mm=0.6)
    kz = p.B.j("calf_l")[2]
    kn = pt.smooth(0.075, 0.062, np.abs(Z - kz - 0.008)) * pt.smooth(0.35, 0.75, -p.N[..., 1])
    p.put(kn * 0.9, DEEP, 0.7); p.height += kn * 0.8 * np.sin((Z - kz) * 2 * np.pi / 0.013)

    # Wing yoke and primaries
    fe = feathers()
    yoke, yd = p.shape([yoke_front()] + fe, yoke_back())
    p.put(yoke, CREAM, 0.55)
    ln = p.lines(0.0020, [q[:15] for q in fe]) * (yd < -0.004)
    p.put(ln * 0.85, "#C9B894", 0.6); p.raise_(ln, 0.55)
    p.height += pt.smooth(-0.001, -0.004, yd) * 0.10 * np.sin((np.abs(X) * 0.86 + Z * 0.5) * 2 * np.pi / 0.0042)
    p.pipe(yd, SAFF, 0.0021, 1.1, 0.35, 0.7)

    # Front seams run from under the chest and meet behind the buckle
    s1 = [(0.052, 1.300), (0.060, 1.22), (0.056, 1.14), (0.040, 1.07), (0.012, 1.01)]
    s3 = [(0.150, 0.99), (0.158, 0.86), (0.170, 0.72), (0.176, 0.60)]
    s4 = [(0.02, 0.955), (0.070, 0.99), (0.135, 1.005)]
    p.seam([spline(s, 10) for s in (s1, s3, s4)] + [[(0.0, 1.31), (0.0, 1.03)]],
           [spline(s, 10) for s in ([(0.10, 1.36), (0.085, 1.22), (0.075, 1.12), (0.05, 1.05)], [(0.02, 0.96), (0.08, 0.905), (0.15, 0.91)], s3)])

    # Spine: overlapping chevrons like the vane of a feather
    sp = (1 - p.front) * pt.smooth(0.030, 0.026, np.abs(X)) * pt.smooth(1.02, 1.05, Z) * pt.smooth(1.315, 1.285, Z)
    p.put(sp, DEEP, 0.55)
    ch = (Z + np.abs(X) * 0.9) / 0.019; ch = ch - np.floor(ch)
    p.raise_(sp, 1.1 * ch ** 2); p.put(sp * pt.smooth(0.88, 0.95, ch) * 0.8, SAFF, 0.35, 0.7)

    # Barred forearms, like the bird's tail
    p.arm_band(1.04, 1.12, RUSSET); p.arm_band(1.15, 1.185, BAR)
    p.height += p.arm * 0.6 * np.exp(-((p.armt - 0.52) / 0.012) ** 2)
    p.folds(); p.tone()
    return p


def cape(size=1024):
    """Russet, dark bars gathering towards the hem, a saffron thread at each. v runs from collar to hem."""
    v, u = np.mgrid[0:size, 0:size] / size
    x = np.abs(u - 0.5) * 2
    c = np.tile(pt.srgb(RUSSET), (size, size, 1))
    rng = np.random.default_rng(3)
    from scipy import ndimage as ndi
    grain = ndi.gaussian_filter(rng.standard_normal((size, size)), (9, 0.8)); grain /= grain.std()
    c *= (1 + 0.035 * grain - 0.10 * (1 - v))[..., None]
    def bar(v0, w, col, k=1.0):
        nonlocal c
        wave = 0.010 * np.cos(u * np.pi * 14)
        m = pt.smooth(w, w - 0.004, np.abs(v - v0 - wave - 0.02 * x)) * k
        c = c * (1 - m[..., None]) + pt.srgb(col) * m[..., None]
    for k, (v0, w) in enumerate(((0.60, 0.007), (0.70, 0.011), (0.795, 0.017))):
        bar(v0, w, BAR)
    bar(0.93, 0.045, BAR); bar(0.876, 0.0045, SAFF); bar(0.985, 0.012, CREAM)
    edge = pt.smooth(0.030, 0.026, 1 - x) * (v < 0.88)
    c = c * (1 - edge[..., None]) + pt.srgb(BAR) * edge[..., None]
    lining = np.tile(pt.srgb("#7E3216"), (size, size, 1)) * (1 + 0.03 * grain)[..., None]
    return c, lining


def neck():
    return pa.neckline(z=1.560, slope=0.52)


def mesh(B, L):
    return L.export(neck(), pa.wrist_cut(B, 0.90))


CLOTH = [{"kind": "cape", "attach": [(-0.158, 0.004, 1.566), (-0.128, 0.040, 1.574), (-0.070, 0.066, 1.574), (0.0, 0.074, 1.568), (0.070, 0.066, 1.574), (0.128, 0.040, 1.574), (0.158, 0.004, 1.566)],
          "width": 1.42, "length": 1.24, "notch": 0.24, "notch_pow": 1.5, "weight": 1.0}]
HAIR = "curls"


def build(B, L):
    s = []
    boots, _ = pa.boot(B, top=0.405, peak=0.075, tris=1900)
    s.append(boots)
    # Shin blade: one saffron feather down the front of each boot
    F, a, k = B.field("leg_l"), B.j("foot_l"), B.j("calf_l")
    def blade(p):
        t = (p[..., 2] - 0.13) / (0.430 - 0.13)
        cx = a[0] + (k[0] - a[0]) * (p[..., 2] - a[2]) / (k[2] - a[2]) - 0.004
        w = 0.0150 * np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.65), 0, 1) ** 0.8
        x = np.abs(p[..., 0] - cx)
        d = np.maximum(x - w, np.abs(F(p, 0.05) - 0.0108) - 0.0034 + 0.12 * x)
        return np.maximum(np.maximum(d, p[..., 1]), np.maximum(-t, t - 1) * 0.3)
    s.append(pa.pair(pa.solid([a[0] - 0.09, -0.17, 0.12], [a[0] + 0.05, 0.02, 0.44], 0.0028, blade, 360, pa.METAL())))

    # Bracers with three cut feathers standing off the outer edge
    Fa = B.field("arm_l")
    co, _ = pa.arm_coords(B)
    def fins(p, d, t, ang):
        for q in range(3):
            u = (0.80 - 0.13 * q - t) / 0.30
            lift = 0.0065 + 0.030 * np.clip(u, 0, 1) ** 1.6 * np.exp(-(ang / 0.42) ** 2)
            f = sk.smax(Fa(p, 0.06) - lift, np.maximum(u - 1 + 0.9 * np.abs(ang) ** 1.4, -u) * 0.075, 0.0015)
            d = np.minimum(d, f)
        return d
    def tips(v):
        t, ang = co(v)
        g = np.full(len(v), 1.0)
        for q in range(3):
            u = (0.80 - 0.13 * q - t) / 0.30
            g = np.minimum(g, np.maximum(np.abs(u - 0.90 + 0.9 * np.abs(ang) ** 1.4) - 0.11, np.abs(ang) - 0.62))
        return np.maximum(g, 0.0082 - Fa(v, 0.06))
    s.append(pa.bracer(B, t0=0.44, t1=0.93, spike=0.10, tris=1300, shape=fins, regs=[(tips, pa.METAL())]))

    s.append(pa.belt(B, z=1.043, half=0.0165)[0])
    s.append(pa.plate(B, [(0, 1.082), (0.030, 1.038), (0, 0.980), (-0.030, 1.038)], lift=0.0095, thick=0.006, tris=380,
                      hole=[(0, 1.060), (0.0155, 1.038), (0, 1.007), (-0.0155, 1.038)]))
    c, _ = pa.collar(B, height=lambda a: 0.018 + 0.056 * pt.smooth(0.40, 1.15, a) + 0.012 * np.exp(-((a - 0.95) / 0.22) ** 2) - 0.014 * pt.smooth(1.9, 3.1, a),
                     flare=lambda a: 0.010 + 0.018 * pt.smooth(0.4, 1.2, a), gap=0.46, inner=pa.ink(CREAM, 0, 0.7), curl=0.5)
    s.append(c)
    s.append(pa.plate(B, WING, mirror_x=True, lift=0.0032, thick=0.0062, bevel=0.0020, tris=1100, res=0.0016, dome=0.002))
    for q in ([HEAD] + [tail_blade(d, l) for d, l in ((0, 0.092), (-17, 0.074), (17, 0.074))]):
        s.append(pa.plate(B, q, lift=0.0032, thick=0.0062, bevel=0.0020, tris=170, res=0.0015, dome=0.0015))
    # The cape gathers into a soft roll under the collar, held by two studs
    ring, an = pa.neck_ring(B, 40, off=0.016, z=1.548, slope=0.60, y0=-0.02)
    keep = (an > 0.95) & (an < 2 * np.pi - 0.95)
    path = pa.relax(ring[keep] + [0, 0, 0.004], 3, closed=False)
    t = np.linspace(0, 1, len(path))
    s.append(pa.sweep(path, 0.0125 + 0.005 * np.sin(np.pi * t), pa.ink(RUSSET, 0, 0.8), sides=9,
                      r_fn=lambda t, a: 1 + 0.09 * np.sin(a * 3 + t * 34) + 0.05 * np.sin(a * 2 - t * 57)))
    for e in (path[0], path[-1]):
        nrm = np.array([np.sign(e[0]) * 0.42, -0.80, 0.42])
        s.append(pa.disc(e + nrm * 0.006, nrm, 0.0205, 0.0075))
    return s
