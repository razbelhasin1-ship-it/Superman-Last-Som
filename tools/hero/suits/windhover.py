"""01 Windhover. Slate suit, cream wing yoke across the collarbones, saffron metalwork, hawk collar."""
import numpy as np
import paint as pt, parts as pa, sdfkit as sk

SLATE, DEEP, CREAM, RUSSET, SAFF, BAR = "#2B3642", "#1D2630", "#E8DCC3", "#B8481C", "#F0A32A", "#33201A"

# The hanging bird: two swept strokes and a tail diamond, open at the centre.
WING = sk.spline([(0.013, 1.408), (0.040, 1.424), (0.072, 1.438), (0.118, 1.470), (0.098, 1.440), (0.074, 1.418),
                  (0.045, 1.399), (0.018, 1.386)], 8, closed=True)
TAIL = [(0.0, 1.394), (0.0115, 1.366), (0.0, 1.318), (-0.0115, 1.366)]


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
    return np.array([(0, 1.385), (0.05, 1.40), (0.12, 1.425), (0.19, 1.445), (0.27, 1.452), (0.315, 1.445), (0.345, 1.42),
                     (0.36, 1.45), (0.33, 1.50), (0.28, 1.55), (0.20, 1.60), (0.10, 1.66), (0, 1.66)])


def yoke_back():
    return np.array([(0, 1.30), (0.03, 1.335), (0.085, 1.375), (0.15, 1.405), (0.22, 1.43), (0.29, 1.445), (0.345, 1.42),
                     (0.36, 1.45), (0.33, 1.50), (0.28, 1.55), (0.20, 1.60), (0.10, 1.66), (0, 1.66)])


def paint(L):
    P, N = L.P, L.N
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    B = L.B
    size = L.size
    fw = pt.smooth(0.10, -0.10, N[..., 1])                       # 1 on the front
    C = pt.Canvas()
    base = pt.srgb(SLATE)
    col = np.tile(base, (size, size, 1)).astype(np.float32)
    rough = np.full((size, size), 0.62, np.float32)
    metal = np.zeros((size, size), np.float32)
    height = np.zeros((size, size), np.float32)                  # millimetres

    def both(front, back):
        return C.sample(front, X, Z) * fw + C.sample(back, X, Z) * (1 - fw)

    def put(mask, c, r=None, m=None):
        nonlocal col, rough, metal
        k = mask[..., None]
        col = col * (1 - k) + pt.srgb(c).astype(np.float32) * k
        if r is not None: rough = rough * (1 - mask) + r * mask
        if m is not None: metal = metal * (1 - mask) + m * mask

    def pipe(front, back, c=None, w=0.0016, h=0.9, m=0.0, r=0.5):
        """A raised cord along the edge of a shape."""
        nonlocal height
        s = both(np.abs(front), np.abs(back))
        height = height + h * np.sqrt(np.clip(1 - (s / w) ** 2, 0, 1))
        if c: put(pt.smooth(w * 1.15, w * 0.8, s), c, r, m)

    t_l, _ = B.arm_t(P, "l"); t_r, _ = B.arm_t(P, "r")
    armt = np.where(X > 0, t_l, t_r)
    arm = pt.smooth(0.17, 0.215, np.abs(X)) * pt.smooth(1.16, 1.22, Z + np.abs(X) * 0.12)

    # Side panels: deeper cloth with ribbing that lets the torso bend.
    sf = C.poly([(0.118, 1.36), (0.30, 1.41), (0.30, 1.00), (0.128, 1.012), (0.100, 1.12), (0.098, 1.22)])
    sb = C.poly([(0.126, 1.36), (0.30, 1.41), (0.30, 1.00), (0.140, 1.012), (0.104, 1.12), (0.106, 1.22)])
    side = both(sf, sb) * (1 - arm)
    put(side, DEEP, 0.7)
    rib = np.sin((Z + 0.35 * np.abs(Y)) * 2 * np.pi / 0.0105)
    height += side * 0.55 * np.clip(rib, -0.6, 1)
    pipe(C.sdf(sf), C.sdf(sb), None, 0.0016, 0.7 * 1)

    # Inner thigh and seat
    tf = C.poly([(0.0, 0.985), (0.055, 0.96), (0.098, 0.84), (0.112, 0.66), (0.118, 0.52), (0.09, 0.50), (0.02, 0.80), (0, 0.86)])
    tb = C.poly([(0.0, 0.985), (0.045, 0.94), (0.085, 0.84), (0.108, 0.66), (0.118, 0.52), (0.09, 0.50), (0.02, 0.80), (0, 0.86)])
    put(both(tf, tb), DEEP, 0.7)
    pipe(C.sdf(tf), C.sdf(tb), None, 0.0014, 0.6)

    # Knee: quilted ribs between two seams
    kl = B.j("calf_l")
    kn = pt.smooth(0.075, 0.062, np.abs(Z - kl[2] - 0.008)) * pt.smooth(0.35, 0.75, -N[..., 1])
    put(kn * 0.9, DEEP, 0.7)
    height += kn * 0.8 * np.sin((Z - kl[2]) * 2 * np.pi / 0.013)

    # Wing yoke and primaries
    yf, yb = C.poly(yoke_front()), C.poly(yoke_back())
    fe = feathers()
    ff = np.maximum.reduce([yf] + [C.poly(q) for q in fe])
    put(both(ff, yb), CREAM, 0.55)
    ds, dsb = C.sdf(ff), C.sdf(yb)
    pipe(ds, dsb, SAFF, 0.0021, 1.1, 0.7, 0.35)
    ln = np.zeros_like(ff)
    for q in fe:                                                 # the overlap line of each feather
        ln = np.maximum(ln, C.stroke(0.0020, q[:15]))
    ln *= (ds < -0.004)
    lt = both(ln, np.zeros_like(ln))
    put(lt * 0.85, "#C9B894", 0.6); height += lt * 0.55
    # barbs: a fine diagonal grain on the cream
    cream = both((ds < -0.002).astype(np.float32), (dsb < -0.002).astype(np.float32))
    ang = np.abs(X) * 0.86 + Z * 0.5
    height += cream * 0.10 * np.sin(ang * 2 * np.pi / 0.0042)

    # Front seams: from under the chest down to the hips, meeting behind the buckle
    s1 = [(0.052, 1.300), (0.060, 1.22), (0.056, 1.14), (0.040, 1.07), (0.012, 1.01)]
    s2 = [(0.0, 1.31), (0.0, 1.03)]
    s3 = [(0.150, 0.99), (0.158, 0.86), (0.170, 0.72), (0.176, 0.60)]
    s4 = [(0.02, 0.955), (0.070, 0.99), (0.135, 1.005)]
    seams = [sk.spline(s, 10) for s in (s1, s3, s4)]
    fs = C.stroke(0.0012, *seams); fs = np.maximum(fs, C.stroke(0.0010, s2, mirror=False))
    b1 = [(0.0, 1.30), (0.0, 1.02)]
    bs = C.stroke(0.0012, sk.spline([(0.10, 1.36), (0.085, 1.22), (0.075, 1.12), (0.05, 1.05)], 10),
                  sk.spline([(0.02, 0.96), (0.08, 0.905), (0.15, 0.91)], 10), sk.spline(s3, 10))
    sd = both(np.clip(C.sdf(fs), -0.01, 0.02), np.clip(C.sdf(bs), -0.01, 0.02))
    height += 0.75 * np.exp(-(sd / 0.0013) ** 2) - 0.35 * np.exp(-((sd - 0.0034) / 0.0012) ** 2)

    # Spine: overlapping chevrons like the vane of a feather
    sp = (1 - fw) * pt.smooth(0.030, 0.026, np.abs(X)) * pt.smooth(1.02, 1.05, Z) * pt.smooth(1.315, 1.285, Z)
    put(sp, DEEP, 0.55)
    chev = (Z + np.abs(X) * 0.9) / 0.019
    height += sp * 1.1 * (chev - np.floor(chev)) ** 2
    put(sp * pt.smooth(0.90, 0.96, chev - np.floor(chev)) * 0.8, SAFF, 0.35, 0.7)

    # Barred sleeves above the bracers, like the bird's tail
    for k, t0 in enumerate((1.03, 1.12, 1.21)):
        b = arm * pt.smooth(0.030, 0.024, np.abs(armt - t0 - 0.02 * np.sin(3 * np.arctan2(N[..., 1], N[..., 0]))))
        put(b, BAR if k % 2 else RUSSET, 0.6)
        height += b * 0.35
    e = arm * np.exp(-((armt - 0.52) / 0.012) ** 2)              # bicep seam
    height += e * 0.6

    # Drape: broken folds where cloth gathers at joints
    n1 = pt.noise3(P * [1.0, 1.0, 2.6], 21, 5)
    n2 = pt.noise3(P * [2.2, 1.0, 1.0], 26, 9)
    gather = np.zeros_like(Z)
    gather += np.exp(-((Z - kl[2]) / 0.075) ** 2) * 0.8 * (1 - kn) + np.exp(-((Z - 0.95) / 0.06) ** 2) * 0.9
    gather += np.exp(-((armt - 1.0) / 0.16) ** 2) * arm + np.exp(-((Z - 1.13) / 0.06) ** 2) * 0.35 * (1 - arm)
    gather += np.exp(-((np.abs(X) - 0.19) / 0.035) ** 2) * np.exp(-((Z - 1.42) / 0.05) ** 2) * 0.9
    height += gather * (1.7 * np.abs(n1) + 1.0 * n2)

    # Wear and depth
    tone = 1 + 0.05 * pt.noise3(P, 9, 2)[..., None]
    col = col * tone
    return col, rough, metal, height


def build(B, L):
    solids = []
    boots, top_at = pa.boot(B, top=0.405, peak=0.075, paint=None)
    def shin(v, n):
        pass
    solids.append(boots)
    # Shin blade: one saffron feather down the front of each boot
    F = B.field("leg_l"); a, k = B.j("foot_l"), B.j("calf_l")
    def blade(p):
        t = (p[..., 2] - 0.13) / (0.425 - 0.13)
        cx = a[0] + (k[0] - a[0]) * (p[..., 2] - a[2]) / (k[2] - a[2]) - 0.004
        w = 0.0155 * np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.65), 0, 1) ** 0.8
        d = np.maximum(np.abs(p[..., 0] - cx) - w, np.abs(F(p, 0.05) - 0.0105) - 0.0032 + 0.10 * np.abs(p[..., 0] - cx))
        return np.maximum(np.maximum(d, p[..., 1] - 0.0), np.maximum(-t, t - 1) * 0.3)
    solids.append(pa.pair(pa.part([a[0] - 0.09, -0.17, 0.12], [a[0] + 0.05, 0.02, 0.44], 0.0026, blade, 420, pa.flat(SAFF, 0.8, 0.3))))

    # Bracers with three cut feathers along the outer edge
    def fins(p, d, t, ang):
        for q in range(3):
            t0 = 0.60 - 0.13 * q
            u = (t0 + 0.20 - t) / 0.30
            lift = 0.0065 + 0.030 * np.clip(u, 0, 1) ** 1.6 * np.exp(-(ang / 0.42) ** 2)
            f = Farm(p, 0.06) - lift
            f = sk.smax(f, np.maximum(u - 1 + 0.9 * np.abs(ang) ** 1.4, -u) * 0.075, 0.0015)
            d = np.minimum(d, f)
        return d
    Farm = B.field("arm_l")
    def bp(v, n):
        t, ang = co(v)
        c, m = pa.flat("#222B35", 0.0, 0.45)(v, n)
        L_ = np.linalg.norm(B.j("hand_l") - B.j("lowerarm_l"))
        for q in range(3):
            t0 = 0.60 - 0.13 * q
            u = (t0 + 0.20 - t) / 0.30
            e = np.abs(u - 1 + 0.9 * np.abs(ang) ** 1.4)
            on = (Farm(v, 0.06) > 0.0085) & (np.abs(ang) < 0.75)
            c, m = pa.mix(c, m, on * pt.smooth(0.11, 0.06, e), SAFF, 0.75, 0.34)
        c, m = pa.mix(c, m, pt.smooth(0.0085, 0.006, np.abs(t - 0.93) * L_), SAFF, 0.75, 0.34)
        return c, m
    _, _, _, ax, o, side = pa.arm_frame(B)
    Le = np.linalg.norm(B.j("hand_l") - B.j("lowerarm_l"))
    def co(p):
        d = p - B.j("lowerarm_l")
        return (d @ ax) / Le, np.arctan2(d @ side, d @ o)
    br, _, _ = pa.bracer(B, t0=0.44, t1=0.93, spike=0.10, tris=2100, paint=bp, shape=fins)
    solids.append(br)

    solids.append(pa.belt(B, z=1.040, half=0.0165))
    solids.append(pa.plate(B, [(0, 1.078), (0.030, 1.036), (0, 0.978), (-0.030, 1.036)], lift=0.007, thick=0.007, tris=420,
                           hole=[(0, 1.058), (0.016, 1.036), (0, 1.004), (-0.016, 1.036)]))
    solids.append(pa.collar(B, top=1.662, front_drop=0.125, gap=0.50, gap_top=1.05, lean=0.30, point=0.018))
    solids.append(pa.plate(B, WING, mirror_x=True, lift=0.0035, thick=0.0060, bevel=0.0022, tris=900, res=0.0015))
    solids.append(pa.plate(B, TAIL, lift=0.0035, thick=0.0060, bevel=0.0022, tris=260, res=0.0014))
    # The cape gathers into a soft roll under the collar, held by two studs
    roll = sk.spline([(0.128, -0.092, 1.532), (0.150, -0.045, 1.566), (0.142, 0.010, 1.580), (0.090, 0.052, 1.577), (0.0, 0.066, 1.572),
                      (-0.090, 0.052, 1.577), (-0.142, 0.010, 1.580), (-0.150, -0.045, 1.566), (-0.128, -0.092, 1.532)], 5)
    solids.append(pa.tube(roll, 0.0155, RUSSET, 0.0, 0.75, tris=1100, ripple=0.0016, waves=260))
    solids.append(pa.pair(pa.stud((0.126, -0.106, 1.523), (0.25, -0.86, 0.42), 0.0205, 0.0075)))
    return solids
