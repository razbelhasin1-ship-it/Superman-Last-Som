"""Streets, pavements, kerbs, medians, quays and squares."""
import math
import numpy as np
from shapely.geometry import Polygon, Point, box, LineString
from shapely.ops import unary_union
from . import plan as PL
from .kit import P, triangulate, rect, crect, ngon, offset, area

ROAD = 9      # surface key for carriageways


class Tile:
    """Collects one ground tile: carriageway arrays plus a kit for everything else."""
    def __init__(s): s.rv, s.ruv, s.ruv2, s.rk, s.rt, s.n = [], [], [], [], [], 0

    def road(s, poly, kind, uvf, uv2, y=0.0):
        for g in getattr(poly, "geoms", [poly]):
            if g.is_empty or g.area < 0.05: continue
            ext = np.array(g.exterior.coords)[:-1]; holes = [np.array(h.coords)[:-1] for h in g.interiors]
            pts, tri = triangulate(ext, holes); a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
            cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            tri = np.where(cr[:, None] > 0, tri[:, ::-1], tri)
            s.rv.append(np.c_[pts[:, 0], np.full(len(pts), y), pts[:, 1]]); s.ruv.append(uvf(pts)); s.ruv2.append(np.tile(uv2, (len(pts), 1)))
            s.rk.append(np.full(len(pts), kind)); s.rt.append(tri + s.n); s.n += len(pts)

    def surface(s, origin):
        if not s.rv: return None
        v = np.concatenate(s.rv) - origin; k = np.concatenate(s.rk) / 16.0
        return dict(name="road", vertex=v, normal=np.tile((0.0, 1.0, 0.0), (len(v), 1)), uv=np.concatenate(s.ruv), uv2=np.concatenate(s.ruv2), color=np.c_[k, k * 0, k * 0, k * 0 + 1], index=np.concatenate(s.rt)[:, [0, 2, 1]])


def rings(p): return np.array(p.exterior.coords)[:-1], [np.array(h.coords)[:-1] for h in p.interiors]


def carriageways(tile, roads, nodes):
    for r in roads:
        if r.poly is None: continue
        d = r.b - r.a; L = np.linalg.norm(d); d /= L; nx = np.array([-d[1], d[0]]); a = r.a + d * r.cut[0]; ln = L - sum(r.cut); t = PL.ROADS[r.type]
        g = r.poly if r.median is None else r.poly.difference(r.median)
        tile.road(g, t["kind"], lambda p: np.c_[(p - a) @ nx, (p - a) @ d], (PL._half(r), ln))
    for n in nodes:
        if "poly" in n and not n["poly"].is_empty: tile.road(n["poly"], 0, lambda p: p - np.array(n["p"]), (0.0, 0.0))


def slab(k, poly, mat, y=PL.CURB, holes_mat=None, curb=True, stone="concrete"):
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty or g.area < 0.1: continue
        e, h = rings(g); k.cap(e, y, P(mat), holes=h)
        if curb:
            for o in [e] + h: k.walls(o if o is e else o[::-1], 0.0, y, P(stone))


def block_ground(k, plan, b, kind, r):
    """Pavement ring and yard of one block (world space)."""
    yard = {1: "cobble", 2: "plaza_stone", 3: "grass", 4: "grass", 5: "grass", 6: "sidewalk", 7: "grass", 8: "cobble", 9: "sidewalk", 10: "asphalt"}[b.district]
    if kind == "square": yard = "grass"
    if kind == "towers": yard = "plaza_stone"
    lot = b.lot.buffer(-0.02); ring = b.poly.difference(lot); tn = r.uniform(0.92, 1.04)
    with k.style(tint=(tn, tn, tn)): slab(k, ring, "sidewalk"); 
    slab(k, lot, yard, curb=False)


def square(k, b, r):
    """Pocket park: diagonal paths, a ring of trees, a fountain or bandstand."""
    (cx, cz, a), (w, d) = b.frame, b.size; y = PL.CURB
    with k.at(cx, y, cz, a):
        st = P("limestone_smooth"); c = int(r.integers(3))
        for q in ([(-w / 2, -d / 2 + 4), (-w / 2 + 4, -d / 2), (w / 2, d / 2 - 4), (w / 2 - 4, d / 2)], [(w / 2 - 4, -d / 2), (w / 2, -d / 2 + 4), (-w / 2 + 4, d / 2), (-w / 2, d / 2 - 4)]): k.cap(q, 0.02, P("gravel_path"))
        k.cap(ngon(0, 0, 13, 20), 0.035, P("plaza_stone"))
        if c == 0:
            k.lathe([(5.2, 0), (5.2, 0.6), (5.5, 0.7), (4.9, 0.75), (4.9, 0.25)], st, 0, 0, 20); k.cap(ngon(0, 0, 4.9, 20), 0.45, P("glass_plain")); k.lathe([(0.8, 0), (0.5, 1.6), (2.0, 2.2), (2.1, 2.4), (0.3, 2.4), (0.35, 3.4)], st, 0, 0, 12); k.solid_hull([(5.3 * math.cos(t), yy, 5.3 * math.sin(t)) for t in np.linspace(0, 6.28, 10) for yy in (0, 0.6)]); k.mark("fountain", 0, 0.5, 0)
        elif c == 1:
            k.prism(ngon(0, 0, 4.6, 8), 0, 0.8, st, st)
            for t in np.arange(8) * math.pi / 4: k.column(4.1 * math.cos(t), 4.1 * math.sin(t), 0.8, 4.2, 0.16, P("white_plaster"))
            k.hip_roof(ngon(0, 0, 5.2, 8), 4.2, 2.6, 4.9, P("verdigris_seam"), P("verdigris_seam"))
        else:
            k.box(-1.6, 0, -1.6, 1.6, 2.4, 1.6, P("granite_dark")); k.lathe([(0.9, 2.4), (0.7, 6.0), (1.3, 6.6), (1.3, 7.2), (0.2, 8.6)], P("brass_brushed"), 0, 0, 10)
        for i in range(26):
            t = i / 26 * 2 * math.pi; q = 0.5 * (0.72 + 0.2 * (i % 2)); px, pz = w * q * math.cos(t), d * q * math.sin(t)
            if abs(abs(px / w) - abs(pz / d)) * min(w, d) < 5: continue
            k.prop("tree", px, 0, pz, r.uniform(0, 6.28), r.uniform(0.8, 1.25), float(r.random()))
        for i in range(8):
            t = i * math.pi / 4 + 0.39; k.prop("bench", 11 * math.cos(t), 0.03, 11 * math.sin(t), -t - math.pi / 2)
        for sx in (-1, 1):
            for sz in (-1, 1): k.prop("lamp", sx * w * 0.3, 0, sz * d * 0.3, 0)


def street_props(k, b, r):
    """Lamps, trees and furniture along the kerbs of a block."""
    (cx, cz, a), (w, d) = b.frame, b.size; wk = b.walks; leafy = {1: .35, 2: .8, 3: 1.0, 4: .9, 5: 1.0, 6: .75, 7: 1.0, 8: .6, 9: .5, 10: .12}[b.district]
    with k.at(cx, PL.CURB, cz, a):
        for sd, L, off, wd, yaw in (("W", d, w / 2, wk[0], -math.pi / 2), ("E", d, w / 2, wk[1], math.pi / 2), ("N", w, d / 2, wk[2], math.pi), ("S", w, d / 2, wk[3], 0.0)):
            if wd < 1: continue
            e = off + wd - 0.9; P2 = lambda t, q: {"W": (-q, t), "E": (q, t), "N": (t, -q), "S": (t, q)}[sd]
            n = max(2, round(L / 30.0))
            for i in range(n):
                x, z = P2(-L / 2 + L * (i + 0.5) / n, e); k.prop("lamp", x, 0, z, yaw, 1.0)
            m = max(2, round(L / 11.0)); tw = wd >= 4.0
            for i in range(m):
                t = -L / 2 + L * (i + 0.5) / m
                if min(abs(t - (-L / 2 + L * (j + 0.5) / n)) for j in range(n)) < 3.2: continue
                x, z = P2(t, e - 0.2); u = r.random()
                if u < leafy * (0.95 if tw else 0.7): k.prop("tree", x, 0, z, r.uniform(0, 6.28), r.uniform(0.62, 0.95) * (1.1 if tw else 0.85), float(r.random()))
                elif u < 0.86: pass
                elif u < 0.90: k.prop("bench", x, 0, z, yaw)
                elif u < 0.94: k.prop("bin", x, 0, z, yaw)
                elif u < 0.97: k.prop("hydrant", x, 0, z, yaw)
                else: k.prop("newsbox", x, 0, z, yaw, 1.0, float(r.random()))


def quays(k, plan, piece, shore, r, props=True):
    """Promenades, odd corners and quay walls."""
    inner = plan.carriage; e, hs = rings(piece); c = piece.representative_point(); wide = piece.buffer(-9.0).area > 60; down = PL.DOWN.buffer(5).contains(c)
    mat = "plaza_stone" if not down else ("quay_stone" if c.x < -400 else "cobble")
    k.cap(e, PL.CURB, P(mat), holes=hs)
    for o, rev in [(e, False)] + [(h, True) for h in hs]:
        o = np.asarray(o); o = o if (area(o) < 0) != rev else o[::-1]
        for i in range(len(o)):
            p, q = o[i], o[(i + 1) % len(o)]; L = np.linalg.norm(q - p)
            if L < 0.05: continue
            m = Point((p + q) / 2)
            if shore.distance(m) < 0.4:
                k.wall(p, q, -9.0, PL.CURB - 0.5, P("quay_stone")); d = (q - p) / L; nx = np.array([-d[1], d[0]]) * 0.25
                k.quads([[(p[0], PL.CURB - 0.5, p[1]), (q[0], PL.CURB - 0.5, q[1]), (q[0] + nx[0], PL.CURB - 0.4, q[1] + nx[1]), (p[0] + nx[0], PL.CURB - 0.4, p[1] + nx[1])],
                         [(p[0] + nx[0], PL.CURB - 0.4, p[1] + nx[1]), (q[0] + nx[0], PL.CURB - 0.4, q[1] + nx[1]), (q[0] + nx[0], PL.CURB + 0.02, q[1] + nx[1]), (p[0] + nx[0], PL.CURB + 0.02, p[1] + nx[1])],
                         [(p[0] + nx[0], PL.CURB + 0.02, p[1] + nx[1]), (q[0] + nx[0], PL.CURB + 0.02, q[1] + nx[1]), (q[0] - nx[0] * 3, PL.CURB + 0.02, q[1] - nx[1] * 3), (p[0] - nx[0] * 3, PL.CURB + 0.02, p[1] - nx[1] * 3)]],
                        [[(0, .1), (L / 4, .1), (L / 4, 0), (0, 0)]] * 3, P("limestone_smooth"))
                if props:
                    for j in range(int(L // 14)):
                        t = (j + 0.5) / max(1, int(L // 14)); x, z = p + (q - p) * t - nx / 0.25 * 1.2; k.prop("bollard", x, PL.CURB, z, 0)
                        if j % 2 == 0: x, z = p + (q - p) * t - nx / 0.25 * 3.4; k.prop("lamp", x, PL.CURB, z, math.atan2(-d[1], d[0]))
                        elif not down and r.random() < 0.8: x, z = p + (q - p) * t - nx / 0.25 * 6.5; k.prop("tree", x, PL.CURB, z, r.uniform(0, 6), r.uniform(0.7, 1.0), float(r.random()))
                        if j % 3 == 1: x, z = p + (q - p) * t - nx / 0.25 * 2.6; k.prop("bench", x, PL.CURB, z, math.atan2(-d[1], d[0]) + math.pi)
            elif inner.distance(m) < 0.3: k.wall(p, q, 0.0, PL.CURB, P("concrete"))
    if wide and props:       # odd corners: lawns with trees uptown, stacked freight on the docks
        x0, z0, x1, z1 = piece.bounds; core = piece.buffer(-7.0)
        for _ in range(int(min(piece.area / 260, 60))):
            x, z = r.uniform(x0, x1), r.uniform(z0, z1)
            if not core.contains(Point(x, z)): continue
            if not down or c.x > 600: k.prop("tree", x, PL.CURB, z, r.uniform(0, 6), r.uniform(0.7, 1.15), float(r.random()))
            elif r.random() < 0.35: k.prop("tree", x, PL.CURB, z, r.uniform(0, 6), r.uniform(0.6, 0.9), float(r.random()))


def medians(k, plan, roads, r):
    for q in roads:
        if q.median is None or q.median.is_empty: continue
        g = q.median; slab(k, g, "grass" if q.type != "elevated" else "sidewalk", stone="limestone_smooth")
        d = q.b - q.a; L = np.linalg.norm(d); d /= L; ya = math.atan2(-d[1], d[0])
        if q.type == "elevated": continue
        n = int((L - 60) // 12)
        for i in range(n):
            p = q.a + d * (30 + 12 * (i + 0.5))
            if g.contains(Point(p)):
                if i % 4 == 2: k.prop("lamp_twin", p[0], PL.CURB, p[1], ya)
                else: k.prop("tree", p[0], PL.CURB, p[1], r.uniform(0, 6.28), r.uniform(0.8, 1.05), float(r.random()))


def signals(k, nodes):
    """Traffic lights where a wide road crosses another."""
    out = []
    for key, n in nodes:
        rs = n["roads"]
        if len(rs) < 3 or not any(PL.ROADS[q.type]["total"] >= 27 for q in rs): continue
        c = np.array(n["p"]); out.append(key)
        for q in rs:
            d = (q.b - q.a) if q.na == key else (q.a - q.b); d = d / np.linalg.norm(d); nx = np.array([-d[1], d[0]]); e = q.cut[0] if q.na == key else q.cut[1]
            # near right-hand corner of the arm, facing traffic that comes towards the junction
            p = c + d * (e + 1.2) - nx * (PL._half(q) + 0.8); k.prop("signal", p[0], PL.CURB, p[1], math.atan2(-d[0], -d[1]), 1.0, 0.0 if abs(d[0]) > abs(d[1]) else 1.0)
    return out
