"""Ordinary buildings: massing, crowns and roofs per district style. Works in a block frame
(+X along the block, -Z its north side, ground at y = 0) on a Kit."""
import math
import numpy as np
from .kit import F, P, rect, crect, chamfer, ngon, offset, FAR, MID

ROOFS = ["roof_gravel", "roof_gravel", "roof_membrane", "roof_membrane", "concrete"]
STONE = ["deco_limestone", "deco_fluted", "deco_limestone", "civic_rusticated"]


def span(r, a, b):
    """Uniform draw that settles for the middle when there is no room."""
    return float(r.uniform(a, b)) if b > a else (a + b) / 2


def pick(r, xs, p=None):
    if p is not None: p = np.array(p, float); p /= p.sum()
    return xs[int(r.choice(len(xs), p=p))]


def tint(r, warm=0.05, lo=0.86, hi=1.04):
    v = r.uniform(lo, hi); w = r.uniform(-warm, warm); return (v * (1 + w), v, v * (1 - w * 1.3))


class Lot:
    """Rectangle in the block frame. fronts: which sides face a street (N S E W); the others touch a neighbour or a yard."""
    def __init__(s, x0, z0, x1, z1, fronts, yard=""):
        s.x0, s.z0, s.x1, s.z1, s.fronts, s.yard = x0, z0, x1, z1, fronts, yard
    @property
    def w(s): return s.x1 - s.x0
    @property
    def d(s): return s.z1 - s.z0
    def o(s, i=0.0): return rect(s.x0 + i, s.z0 + i, s.x1 - i, s.z1 - i)


EDGE = "SENW"      # edges of rect(): 0 south, 1 east, 2 north, 3 west


def tier(k, o, y0, y1, mat, roof=None, ground=None, gh=0.0, blind=None, cornice=0.0, parapet=1.0, stone=None, belt=False, solid=True):
    """One storey-stack. blind: {edge: material} for party walls. ground: street-level material of height gh."""
    stone = stone or P("limestone_smooth"); roof = roof or P("roof_gravel"); blind = blind or {}
    with k.lod("far"):
        k.prism(o, y0, y1, mat, roof, sides=blind, solid=False)
    with k.lod("mid"):
        yb = y0
        if ground is not None:
            yb = y0 + gh; k.walls(o, y0, yb, ground, floors=1, sides=blind)
            k.band(o, [(0.0, yb - 0.25), (0.28, yb - 0.15), (0.28, yb + 0.12), (0.0, yb + 0.2)], stone)
        k.walls(o, yb, y1, mat, sides=blind)
        if belt and y1 - yb > 14: k.band(o, [(0.0, yb + (y1 - yb) * 0.5), (0.2, yb + (y1 - yb) * 0.5), (0.2, yb + (y1 - yb) * 0.5 + 0.4), (0.0, yb + (y1 - yb) * 0.5 + 0.4)], stone)
        yt = y1
        if cornice > 0: k.cornice(o, y1 - cornice * 0.9, cornice, cornice * 0.75, stone); 
        if parapet > 0: k.parapet(o, y1, parapet, stone if cornice > 0 else (P("limestone_ashlar") if mat.name.startswith(("deco", "civic")) else P("concrete")), roof, solid=False)
        else: k.cap(o, y1, roof)
    if solid: k.solid_prism(o, y0, y1)


def plant(k, r, o, y, big=False, tank=False):
    """Roof furniture: bulkheads, air handlers, water tanks, vents."""
    x0, z0 = o.min(0); x1, z1 = o.max(0); w, d = x1 - x0, z1 - z0
    if min(w, d) < 7: return
    with k.lod("all"), k.style(tint=(0.85, 0.85, 0.85)):
        bw, bd, bh = min(w * 0.4, r.uniform(5, 11)), min(d * 0.4, r.uniform(4, 8)), r.uniform(2.8, 4.2) * (1.5 if big else 1)
        bx, bz = span(r, x0 + 1.5, x1 - 1.5 - bw), span(r, z0 + 1.5, z1 - 1.5 - bd)
        k.prism(rect(bx, bz, bx + bw, bz + bd), y, y + bh, P(pick(r, ["metal_panel", "concrete", "corrugated"])), P("roof_membrane"))
    for _ in range(int(r.integers(1, 5))):
        px, pz = span(r, x0 + 2, x1 - 2), span(r, z0 + 2, z1 - 2)
        if bx - 2 < px < bx + bw + 2 and bz - 2 < pz < bz + bd + 2: continue
        k.prop(pick(r, ["roof_ac", "roof_fan", "roof_fan", "roof_vent"]), px, y, pz, r.integers(4) * math.pi / 2, r.uniform(0.9, 1.3))
    if tank:
        px, pz = (x0 + 4.5 if bx > (x0 + x1) / 2 - bw / 2 else x1 - 4.5), span(r, z0 + 4.5, z1 - 4.5)
        k.prop("water_tank", px, y, pz, r.uniform(0, 6.28), r.uniform(0.9, 1.25)); k.solid_box(px - 2, y, pz - 2, px + 2, y + 8, pz + 2)
        with k.lod("far"), k.style(tint=(0.42, 0.33, 0.26)): k.prism(ngon(px, pz, 2.1, 6), y + 3, y + 8, P("wood_planks"), P("wood_planks"), solid=False)


def crown(k, r, o, y, mat, kind, scale=1.0):
    """Top of a deco tower."""
    x0, z0 = o.min(0); x1, z1 = o.max(0); cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; m = min(x1 - x0, z1 - z0); ls = P("limestone_smooth")
    if kind == "ziggurat":
        s, h = m, 0.0
        for i in range(3):
            q = crect(cx, cz, (x1 - x0) * (0.72 - i * 0.2), (z1 - z0) * (0.72 - i * 0.2)); hh = m * (0.26 - i * 0.03) * scale
            tier(k, q, y + h, y + h + hh, mat, P("verdigris_seam"), parapet=0.0, cornice=0.7); h += hh
        with k.style(tint=(1, 0.95, 0.85)): k.lathe([(0.55, y + h), (0.38, y + h + 5), (0.12, y + h + m * 0.55 * scale + 6)], P("brass_brushed"), cx, cz, 6)
        return y + h + m * 0.55 * scale + 6
    if kind == "pyramid":
        q = crect(cx, cz, (x1 - x0) * 0.74, (z1 - z0) * 0.74); h = m * 0.32
        tier(k, q, y, y + h, mat, P("verdigris_seam"), parapet=0.0, cornice=1.0)
        g = m * r.uniform(0.55, 0.95) * scale; k.hip_roof(q, y + h, g, m * 0.31, P("verdigris_seam"), P("verdigris_seam"))
        with k.style(tint=(1, 0.95, 0.85)): k.lathe([(0.9, y + h + g), (0.9, y + h + g + 2.2), (0.15, y + h + g + 9)], P("brass_brushed"), cx, cz, 8)
        return y + h + g + 9
    if kind == "lantern":
        ra = m * 0.34; h = m * 0.42 * scale
        k.prism(ngon(cx, cz, ra, 8, math.pi / 8), y, y + h, mat, ls); 
        with k.lod("mid"): k.cornice(ngon(cx, cz, ra, 8, math.pi / 8), y + h - 0.7, 0.9, 0.7, ls)
        k.dome(ra * 0.92, y + h, P(pick(r, ["verdigris_seam", "brass_brushed", "verdigris_seam"])), ra * 1.05, cx, cz, 16, 5)
        k.lathe([(0.5, y + h + ra), (0.12, y + h + ra + 8)], P("brass_brushed"), cx, cz, 6)
        return y + h + ra + 8
    if kind == "fins":
        h = m * 0.3 * scale; n = 5
        for a, b, ln in (((x0, z1), (x1, z1), x1 - x0), ((x1, z1), (x1, z0), z1 - z0), ((x1, z0), (x0, z0), x1 - x0), ((x0, z0), (x0, z1), z1 - z0)):
            a, b = np.array(a), np.array(b)
            for i in range(n):
                p = a + (b - a) * (i + 0.5) / n; hh = h * (1.0 - 0.5 * abs(i - 2) / 2)
                k.prism(crect(p[0], p[1], 1.5, 1.5), y - 6, y + hh, ls, ls, solid=False)
        q = crect(cx, cz, (x1 - x0) * 0.6, (z1 - z0) * 0.6); tier(k, q, y, y + h * 0.7, mat, parapet=0.6); return y + h
    if kind == "turrets":
        for sx in (0.2, 0.8):
            q = crect(x0 + (x1 - x0) * sx, cz, m * 0.32, m * 0.32); h = m * 0.5 * scale; tier(k, q, y, y + h, mat, parapet=0.0, cornice=0.7); k.hip_roof(q, y + h, m * 0.45, m * 0.155, P("slate_shingle"))
        return y + m * 0.95
    return y


def deco(k, r, lot, H, stone=None):
    """Setback limestone tower on a full-lot podium."""
    mat = F(stone or pick(r, STONE, [4, 4, 2, 1])); gm = F(pick(r, ["lobby_deco", "shop_classic", "shop_cafe"], [3, 2, 1])); gh = gm.floor
    blind = {EDGE.index(e): P("brick_buff") for e in "NESW" if e not in lot.fronts and e not in lot.yard}
    fl = mat.floor; hp = max(3, round(min(H * 0.3, r.uniform(16, 30)) / fl)) * fl + gh; o = lot.o(0.0)
    if r.random() < 0.4 and not blind: o = chamfer(o, r.uniform(2.5, 4.5))
    tier(k, o, 0, hp, mat, ground=gm, gh=gh, blind=blind if len(o) == 4 else None, cornice=1.1); shopfront(k, r, lot, gm)
    x0, z0, x1, z1 = lot.x0, lot.z0, lot.x1, lot.z1; y = hp; n = 1 if H < 70 else (2 if H < 120 else 3); w, d = x1 - x0, z1 - z0; tw, td = w, d
    lim = 24.0 if H < 100 else 30.0
    for i in range(n):
        ins = r.uniform(2.6, 4.6) if i else max(3.0, (min(w, d) - 38) / 2 if min(w, d) > 46 else 3.0)
        tw, td = max(tw - 2 * ins, 13), max(td - 2 * ins, 13)
        if i == 0 and tw > td * 1.7 and H > 60: tw = td * r.uniform(1.0, 1.5)
        q = crect((x0 + x1) / 2, (z0 + z1) / 2, tw, td); top = hp + (H - hp) * ([1.0], [0.68, 1.0], [0.5, 0.8, 1.0])[n - 1][i]; top = y + max(1, round((top - y) / fl)) * fl
        tier(k, q, y, top, mat, cornice=0.8, belt=i == 0)
        if H > 60 and min(tw, td) > 16:      # corner piers give the shaft its vertical line
            with k.lod("mid"):
                for sx in (-1, 1):
                    for sz in (-1, 1): k.prism(crect((x0 + x1) / 2 + sx * (tw / 2 - 0.7), (z0 + z1) / 2 + sz * (td / 2 - 0.7), 2.4, 2.4), y, top + 2.2, P("limestone_smooth"), P("limestone_smooth"), solid=False)
        y = top
    q = crect((x0 + x1) / 2, (z0 + z1) / 2, tw, td)
    if H > 58: crown(k, r, q, y, mat, pick(r, ["ziggurat", "pyramid", "lantern", "fins", "turrets"], [4, 4, 3, 2, 1]))
    else: plant(k, r, offset(q, -1.5), y, tank=r.random() < 0.6)


def glass(k, r, lot, H):
    """Modern tower: glazed lobby, clean shaft, shaped top."""
    mat = F(pick(r, ["glass_blue", "glass_bronze", "metal_fins", "ribbon_white", "concrete_grid"], [5, 2, 3, 2, 1])); gm = F("lobby_glass"); gh = gm.floor
    x0, z0, x1, z1 = lot.x0, lot.z0, lot.x1, lot.z1; w, d = lot.w, lot.d; fl = mat.floor; cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    hp = gh + fl * int(r.integers(1, 4))
    pod = lot.o(0.0); tier(k, pod, 0, hp, mat, P(pick(r, ["roof_membrane", "grass", "roof_gravel"])), ground=gm, gh=gh, parapet=0.8)
    tw, td = min(w - 8, r.uniform(30, 48)), min(d - 8, r.uniform(26, 40)); top = hp + max(4, round((H - hp) / fl)) * fl; kind = r.integers(5); o = crect(cx + r.uniform(-0.3, 0.3) * (w - tw - 6), cz + r.uniform(-0.3, 0.3) * (d - td - 6), tw, td)
    if kind == 0:        # chamfered shaft with a set-back glazed top
        tier(k, chamfer(o, r.uniform(4, 8)), hp, top, mat, parapet=1.4); q = offset(o, -5); tier(k, q, top, top + fl * 3, F("metal_fins"), parapet=0.5); top += fl * 3
    elif kind == 1:      # wedge
        a, b = o.min(0), o.max(0); hi = top + min(tw, td) * 0.7; wedge(k, a[0], a[1], b[0], b[1], hp, top, hi, mat); top = hi
    elif kind == 2:      # two interlocked slabs
        a, b = o.min(0), o.max(0); m = (a[0] + b[0]) / 2
        tier(k, rect(a[0], a[1], m, b[1] - 5), hp, top, mat, parapet=1.2); mt = hp + round((top - hp) * r.uniform(0.72, 0.88) / fl) * fl; tier(k, rect(m, a[1] + 5, b[0], b[1]), hp, mt, mat, parapet=1.2)
    elif kind == 3:      # rounded ends
        from .kit import rounded
        q = rounded(o, min(tw, td) * 0.35, 4); k.prism(q, hp, top, mat, P("roof_membrane"), smooth=False); 
        with k.lod("mid"): k.band(q, [(0, top - 0.1), (0.25, top - 0.1), (0.25, top + 1.3), (-0.3, top + 1.3), (-0.3, top)], P("metal_panel"))
    else:
        tier(k, o, hp, top, mat, parapet=1.6)
    c = o.mean(0)
    if kind != 1: plant(k, r, crect(c[0], c[1], tw * 0.6, td * 0.6), top, big=True)
    if H > 130 and r.random() < 0.5:
        with k.style(tint=(0.9, 0.9, 0.92)): k.lathe([(0.8, top), (0.45, top + 14), (0.1, top + r.uniform(28, 44))], P("metal_panel"), c[0], c[1], 6)


def wedge(k, x0, z0, x1, z1, y0, ya, yb, mat, roof=None):
    """Shaft whose roof slopes up from north to south."""
    roof = roof or P("glass_plain"); b = lambda w: max(1, round(w / mat.bay)) / mat.bays; v = lambda h: h / mat.th; w, d = x1 - x0, z1 - z0
    Q = [[(x0, y0, z1), (x1, y0, z1), (x1, yb, z1), (x0, yb, z1)], [(x1, y0, z0), (x0, y0, z0), (x0, ya, z0), (x1, ya, z0)], [(x1, y0, z1), (x1, y0, z0), (x1, ya, z0), (x1, yb, z1)], [(x0, y0, z0), (x0, y0, z1), (x0, yb, z1), (x0, ya, z0)]]
    U = [[(0, 0), (b(w), 0), (b(w), v(y0 - yb)), (0, v(y0 - yb))], [(0, 0), (b(w), 0), (b(w), v(y0 - ya)), (0, v(y0 - ya))], [(0, 0), (b(d), 0), (b(d), v(y0 - ya)), (0, v(y0 - yb))], [(0, 0), (b(d), 0), (b(d), v(y0 - yb)), (0, v(y0 - ya))]]
    k.quads(Q, U, mat); L = math.hypot(d, yb - ya)
    k.quads([[(x0, yb, z1), (x1, yb, z1), (x1, ya, z0), (x0, ya, z0)]], [[(0, L / 4), (w / 4, L / 4), (w / 4, 0), (0, 0)]], roof)
    k.solid_hull([(x, y, z) for x in (x0, x1) for y, z in ((y0, z0), (y0, z1), (ya, z0), (yb, z1))])


def midrise(k, r, lot, H, mats=None):
    """Brick or stone street building with shops, strong cornice, water tank."""
    mat = F(pick(r, mats or ["brick_red_sash", "brick_buff_sash", "deco_limestone", "white_tile", "brick_loft"], None)); gm = F(pick(r, ["shop_classic", "shop_cafe", "lobby_deco"], [4, 3, 1])); gh = gm.floor; fl = mat.floor
    party = P({"brick_red_sash": "brick_red", "brick_loft": "brick_brown", "brownstone": "brick_brown"}.get(mat.name, "brick_buff"))
    blind = {EDGE.index(e): party for e in "NESW" if e not in lot.fronts and e not in lot.yard}
    top = gh + max(2, round((H - gh) / fl)) * fl; tier(k, lot.o(), 0, top, mat, P(pick(r, ROOFS)), ground=gm, gh=gh, blind=blind, cornice=r.uniform(0.8, 1.3)); shopfront(k, r, lot, gm)
    if r.random() < 0.3 and min(lot.w, lot.d) > 17:
        q = lot.o(3.5); t2 = top + fl * int(r.integers(1, 4)); tier(k, q, top, t2, mat, P(pick(r, ROOFS)), cornice=0.6); plant(k, r, offset(q, -1), t2, tank=r.random() < 0.4)
    else: plant(k, r, lot.o(1.2), top, tank=r.random() < 0.5)


def terrace(k, r, lot, H, mats=None):
    """Row of town houses sharing one roof line: stoops, chimneys, small dormers."""
    mat = F(pick(r, mats or ["brownstone", "brick_red_sash", "stucco_terrace"])); gm = F("stoop"); gh = gm.floor; fl = mat.floor; ax = "x" if lot.w >= lot.d else "z"
    top = gh + max(2, round((H - gh) / fl)) * fl; party = P("brick_brown"); blind = {EDGE.index(e): party for e in "NESW" if e not in lot.fronts and e not in lot.yard}
    pitched = r.random() < 0.55
    tier(k, lot.o(), 0, top, mat, ground=gm, gh=gh, blind=blind, cornice=0.7, parapet=0.0 if pitched else 0.7)
    L = lot.w if ax == "x" else lot.d; n = max(1, round(L / 7.2))
    if pitched: k.gable_roof(lot.x0, lot.z0, lot.x1, lot.z1, top, min(lot.w, lot.d) * 0.3, P(pick(r, ["slate_shingle", "clay_tile", "slate_shingle"])), P("brick_brown"), ax, 0.4)
    cz, cx = (lot.z0 + lot.z1) / 2, (lot.x0 + lot.x1) / 2; ht = top + (min(lot.w, lot.d) * 0.3 if pitched else 0.0)
    with k.lod("mid"):
        for i in range(0, n + 1, 1 if n < 5 else 2):
            t = min(max(i / n, 0.02), 0.98) * L; x, z = (lot.x0 + t, cz + 1.8) if ax == "x" else (cx + 1.8, lot.z0 + t)
            k.prism(crect(x, z, 0.9, 1.7), top - 1, ht + 1.5, P("brick_red"), P("brick_brown"), solid=False)


def warehouse(k, r, lot, H, mats=None):
    mat = F(pick(r, mats or ["warehouse_brick", "brick_loft", "warehouse_brick"])); gm = F("loading_dock"); gh = gm.floor; fl = mat.floor
    top = gh + max(1, round((H - gh) / fl)) * fl; blind = {EDGE.index(e): P("brick_brown") for e in "NESW" if e not in lot.fronts and e not in lot.yard}; kind = pick(r, ["gable", "saw", "flat"], [4, 2, 3])
    tier(k, lot.o(), 0, top, mat, ground=gm, gh=gh, blind=blind, cornice=0.5, parapet=0.9 if kind == "flat" else 0.0)
    if kind == "gable":
        ax = "x" if lot.w >= lot.d else "z"; span = lot.d if ax == "x" else lot.w; n = max(1, round(span / 18))
        for i in range(n):
            a, b = i / n * span, (i + 1) / n * span
            args = (lot.x0, lot.z0 + a, lot.x1, lot.z0 + b) if ax == "x" else (lot.x0 + a, lot.z0, lot.x0 + b, lot.z1)
            k.gable_roof(*args, top, span / n * 0.32, P(pick(r, ["slate_shingle", "corrugated", "clay_tile"])), P("brick_brown"), ax, 0.35)
    elif kind == "saw": sawtooth(k, lot.x0, lot.z0, lot.x1, lot.z1, top, 3.4)
    else: plant(k, r, lot.o(1), top, tank=r.random() < 0.6)


def sawtooth(k, x0, z0, x1, z1, y, h, pitch=8.0, wall="brick_brown", roof="corrugated"):
    n = max(1, round((z1 - z0) / pitch)); p = (z1 - z0) / n; g, rf, w = P("glass_plain"), P(roof), P(wall); u = (x1 - x0) / 4; Q, U = [], []
    for i in range(n):
        a, b = z0 + i * p, z0 + (i + 1) * p
        k.quads([[(x1, y, a), (x0, y, a), (x0, y + h, a), (x1, y + h, a)]], [[(0, h / 4), (u, h / 4), (u, 0), (0, 0)]], g)
        k.quads([[(x0, y, b), (x1, y, b), (x1, y + h, a), (x0, y + h, a)]], [[(0, p / 4), (u, p / 4), (u, 0), (0, 0)]], rf)
        k.mesh([(x1, y, b), (x1, y, a), (x1, y + h, a), (x0, y, a), (x0, y, b), (x0, y + h, a)], [[0, 1, 2], [3, 4, 5]], [(0, 0), (p / 4, 0), (p / 4, -h / 4), (0, 0), (p / 4, 0), (0, -h / 4)], w)
        k.solid_hull([(x, yy, z) for x in (x0, x1) for yy, z in ((y, a), (y, b), (y + h, a))])


def shed(k, r, lot, H):
    """Works building: tall corrugated hall."""
    mat = F("corrugated_shed"); h = max(9.0, min(H, 22.0))
    with k.style(tint=pick(r, [(0.92, 0.95, 1.0), (0.80, 0.90, 0.82), (1.0, 0.86, 0.74), (0.75, 0.82, 0.92)])):
        k.prism(lot.o(), 0, h, mat, P("corrugated"))
        if r.random() < 0.5: sawtooth(k, lot.x0, lot.z0, lot.x1, lot.z1, h, 4.0, 10.0, "corrugated")
        else: k.gable_roof(lot.x0, lot.z0, lot.x1, lot.z1, h, min(lot.w, lot.d) * 0.16, P("corrugated"), P("corrugated"), "x" if lot.w > lot.d else "z", 0.4)
    if r.random() < 0.55:
        x, z = span(r, lot.x0 + 4, lot.x1 - 4), span(r, lot.z0 + 4, lot.z1 - 4); chimney(k, x, z, h, h + r.uniform(18, 42), 1.6)


def chimney(k, x, z, y0, y1, ra, mat="brick_red"):
    k.lathe([(ra * 1.25, y0), (ra * 0.8, y1 - 1.6), (ra * 1.02, y1 - 1.4), (ra * 1.02, y1)], P(mat), x, z, 12, smooth=True, solid=False); k.cap(ngon(x, z, ra * 1.02, 12), y1, P("roof_membrane"))
    k.solid_box(x - ra, y0, z - ra, x + ra, y1, z + ra)
    with k.lod("mid"): k.mark(f"smoke{len(k.marks)}", x, y1, z)


def civic(k, r, lot, H):
    """Public building: arcaded base, tall arched floor, portico and low dome or mansard."""
    mat = F(pick(r, ["civic_arched", "civic_rusticated", "civic_arched"])); gm = F("arcade_stone"); gh = gm.floor; fl = mat.floor; ls = P("limestone_smooth")
    o = lot.o(3.0); top = gh + max(1, round((H - gh) / fl)) * fl; tier(k, o, 0.9, top, mat, ground=gm, gh=gh - 0.9, cornice=1.5, parapet=1.2)
    with k.lod("mid"): k.band(offset(o, 0.0), [(1.4, 0.0), (1.4, 0.45), (0.7, 0.45), (0.7, 0.9), (0.0, 0.9)], P("granite_dark"))
    k.solid_prism(offset(o, 0.9), 0, 0.9); x0, z0 = o.min(0); x1, z1 = o.max(0); cx = (x0 + x1) / 2; f = "S" if "S" in lot.fronts else "N"; w = min(26.0, (x1 - x0) * 0.42)
    with k.at(cx, 0, z1 if f == "S" else z0, 0.0 if f == "S" else math.pi):       # portico, facing +Z here
        n = 6; hc = min(top - 1.5, gh + fl)
        for i in range(n): k.column(-w / 2 + 1 + (w - 2) * i / (n - 1), 3.6, 0.9, hc, 0.62)
        k.box(-w / 2 - 0.3, hc, -0.2, w / 2 + 0.3, hc + 1.5, 4.7, ls, bottom=True); k.pediment((-w / 2 - 0.3, 4.7), (w / 2 + 0.3, 4.7), hc + 1.5, w * 0.14, 4.9, ls); k.box(-w / 2 - 0.6, 0, 0, w / 2 + 0.6, 0.9, 4.8, P("granite_dark")); k.stairs((-w / 2, 4.8), (w / 2, 4.8), 0, 0.9, 1.9, ls)
    q = crect(cx, (z0 + z1) / 2, 15, 15)
    if r.random() < 0.6: k.prism(ngon(cx, (z0 + z1) / 2, 8.4, 12), top, top + 5, mat, ls); k.dome(8.0, top + 5, P(pick(r, ["verdigris_seam", "slate_shingle"])), 8.0, cx, (z0 + z1) / 2, 18, 6); k.lathe([(1.2, top + 13), (1.2, top + 15.5), (0.1, top + 20)], ls, cx, (z0 + z1) / 2, 8)
    else: k.hip_roof(offset(o, -2), top, 4.5, 4.0, P("slate_shingle"), P("roof_membrane"))


def villa(k, r, lot, H):
    """Garden apartments with terraces."""
    mat = F(pick(r, ["stucco_terrace", "white_tile", "stucco_terrace", "brick_buff_sash"])); gm = F("stoop"); fl = mat.floor; o = lot.o(1.0); gh = gm.floor
    top = gh + max(1, round((H - gh) / fl)) * fl; tier(k, o, 0, top, mat, P(pick(r, ["roof_gravel", "grass", "clay_tile"])), ground=gm, gh=gh, cornice=0.7, parapet=0.9)
    if min(lot.w, lot.d) > 15:
        q = offset(o, -3.2); t2 = top + fl * int(r.integers(1, 3)); tier(k, q, top, t2, mat, parapet=0.0, cornice=0.5); k.hip_roof(offset(q, 0.4), t2, 3.0, 3.6, P(pick(r, ["clay_tile", "slate_shingle", "verdigris_seam"])), P("roof_membrane"))
        for _ in range(4): k.prop("planter", span(r, lot.x0 + 2, lot.x1 - 2), top, r.choice([lot.z0 + 2.4, lot.z1 - 2.4]), 0, 1.0)


def hall(k, r, lot, H):
    """College range: long brick or stone wing with a slate roof and gables."""
    mat = F(pick(r, ["brick_buff_sash", "brownstone", "brick_red_sash", "civic_rusticated"])); fl = mat.floor; o = lot.o(0.0); top = max(2, round(H / fl)) * fl; ax = "x" if lot.w > lot.d else "z"
    tier(k, o, 0, top, mat, cornice=0.6, parapet=0.0); k.gable_roof(lot.x0, lot.z0, lot.x1, lot.z1, top, min(lot.w, lot.d) * 0.42, P(pick(r, ["slate_shingle", "slate_shingle", "clay_tile"])), P("brick_buff"), ax, 0.5)
    if r.random() < 0.45:
        cx, cz = (lot.x0 + lot.x1) / 2, (lot.z0 + lot.z1) / 2; s = min(lot.w, lot.d) * 0.5; h = top + min(lot.w, lot.d) * 0.9; q = crect(cx, cz, s, s); tier(k, q, top, h, mat, parapet=0.0, cornice=0.6, solid=True); k.hip_roof(q, h, s * 0.9, s * 0.48, P("verdigris_seam"))


def house(k, r, lot, H):
    """Small detached house with a garden."""
    w, d = min(lot.w - 3, span(r, 8, 12)), min(lot.d - 4, span(r, 8, 11)); cx, cz = (lot.x0 + lot.x1) / 2, (lot.z0 + lot.z1) / 2; o = crect(cx, cz, w, d); mat = F(pick(r, ["stoop", "stoop", "stucco_terrace"])); h = mat.floor * int(r.integers(1, 3)) + (0 if mat.name == "stoop" else 0.0); up = F(pick(r, ["stucco_terrace", "brick_red_sash", "brick_buff_sash"]))
    x0, z0, x1, z1 = cx - w / 2, cz - d / 2, cx + w / 2, cz + d / 2; k.walls(o, 0, 3.8, F("stoop"), floors=1); k.walls(o, 3.8, 3.8 + up.floor, up); t = 3.8 + up.floor; k.solid_prism(o, 0, t)
    k.gable_roof(x0, z0, x1, z1, t, d * 0.42, P(pick(r, ["clay_tile", "slate_shingle", "clay_tile"])), P("white_plaster"), "x" if w > d else "z", 0.5)
    with k.lod("mid"): k.prism(crect(cx + w * 0.3, cz + 0.8, 0.9, 0.9), t, t + d * 0.42 + 1.2, P("brick_red"), P("brick_brown"), solid=False)


def shopfront(k, r, lot, gm):
    """Awnings and signs on street sides."""
    if gm.name not in ("shop_classic", "shop_cafe"): return
    for e, (a, b, yaw) in dict(S=((lot.x0, lot.z1), (lot.x1, lot.z1), 0.0), N=((lot.x1, lot.z0), (lot.x0, lot.z0), math.pi), E=((lot.x1, lot.z1), (lot.x1, lot.z0), math.pi / 2), W=((lot.x0, lot.z0), (lot.x0, lot.z1), -math.pi / 2)).items():
        if e not in lot.fronts: continue
        a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); n = max(1, round(L / gm.bay)); d = (b - a) / L; nx = np.array([-d[1], d[0]])
        for i in range(n):
            c = a + d * L * (i + 0.5) / n
            if r.random() < 0.55: k.prop("awning", c[0] + nx[0] * 0.05, 3.25, c[1] + nx[1] * 0.05, yaw, L / n / 4.5, float(r.random()))
            if r.random() < 0.6: k.prop("sign", c[0] + nx[0] * 0.12, 4.05, c[1] + nx[1] * 0.12, yaw, L / n / 4.5, float(r.random()))


# ---------------------------------------------------------------- heights and block layouts
def height(d, x, z, r):
    """Typical roof height here: the skyline rises in clusters."""
    g = lambda cx, cz, s: math.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (2 * s * s))
    if d == 6:
        near = math.hypot(x, z); h = 26 + 105 * g(720, -170, 330) + 90 * g(780, 280, 260) + 46 * g(-620, -1000, 260) + 40 * g(200, -1050, 300) + 34 * g(1300, 0, 260)
        h *= min(1.0, 0.45 + max(near - 150, 0) / 650)
        return h * r.uniform(0.62, 1.3)
    if d == 9: return (24 + 128 * g(420, 2330, 420) + 70 * g(1200, 2150, 300) + 44 * g(100, 3000, 330)) * r.uniform(0.55, 1.32)
    if d == 8: return (20 + 44 * g(560, 640, 260) + 16 * g(1500, 900, 400)) * r.uniform(0.7, 1.35)
    if d == 1: return (19 + 26 * g(900, -900, 330)) * r.uniform(0.7, 1.3)
    if d == 2: return (22 + 20 * g(-450, -1900, 420)) * r.uniform(0.8, 1.25)
    if d == 3: return (22 + 38 * g(700, -2850, 330) + 16 * g(1500, -3000, 400)) * r.uniform(0.7, 1.3)
    if d == 4: return 11 * r.uniform(0.8, 1.3)
    if d == 5: return (16 + 12 * g(-300, 500, 300)) * r.uniform(0.8, 1.25)
    if d == 7: return 15 * r.uniform(0.8, 1.35)
    if d == 10: return 15 * r.uniform(0.7, 1.4)
    return 12.0


BRICK = ["brick_red_sash", "brick_buff_sash", "brick_loft", "brownstone"]
STYLE = {   # district: [(layout, weight)], street building maker, garden share
    1: dict(layouts=[("rows", 3), ("deep", 5), ("square", 0.3)], fn=[(warehouse, 6), (midrise, 3)], mats=["brick_loft", "brick_red_sash", "warehouse_brick"], widths=(22, 46)),
    2: dict(layouts=[("civic", 4), ("rows", 4), ("square", 0.9)], fn=[(midrise, 5), (civic, 2)], mats=["civic_rusticated", "civic_arched", "deco_limestone", "brick_buff_sash"], widths=(22, 44)),
    3: dict(layouts=[("garden", 6), ("rows", 2), ("square", 0.8)], fn=[(villa, 5), (terrace, 2), (midrise, 1)], mats=["stucco_terrace", "white_tile"], widths=(20, 34)),
    4: dict(layouts=[("houses", 5), ("rows", 2), ("square", 0.8)], fn=[(terrace, 5), (midrise, 1)], mats=["brick_red_sash", "brownstone", "stucco_terrace"], widths=(21, 43)),
    5: dict(layouts=[("rows", 8), ("square", 0.7)], fn=[(terrace, 8), (midrise, 2)], mats=["brownstone", "brick_red_sash", "stucco_terrace", "brick_buff_sash"], widths=(21, 50)),
    6: dict(layouts=[("rows", 4), ("towers", 5), ("square", 0.35)], fn=[(midrise, 5), (deco, 5), (glass, 1)], mats=["brick_buff_sash", "deco_limestone", "white_tile", "brick_red_sash"], widths=(20, 40)),
    7: dict(layouts=[("campus", 4), ("rows", 4), ("square", 0.5)], fn=[(terrace, 3), (midrise, 3)], mats=["brick_buff_sash", "brownstone", "brick_red_sash"], widths=(20, 40)),
    8: dict(layouts=[("rows", 7), ("deep", 2), ("square", 0.5)], fn=[(midrise, 5), (terrace, 4), (warehouse, 1)], mats=["white_tile", "brick_red_sash", "stucco_terrace", "brick_loft"], widths=(18, 38)),
    9: dict(layouts=[("rows", 5), ("towers", 6), ("square", 0.35)], fn=[(midrise, 5), (glass, 4), (deco, 2)], mats=["brick_loft", "brick_red_sash", "warehouse_brick", "brownstone"], widths=(20, 40)),
    10: dict(layouts=[("works", 6), ("deep", 3), ("rows", 1)], fn=[(shed, 5), (warehouse, 5)], mats=["warehouse_brick", "corrugated_shed", "brick_loft"], widths=(26, 52)),
}


def split(r, L, lo, hi):
    n = max(1, round(L / r.uniform(lo, hi))); c = np.cumsum(np.r_[0, r.uniform(0.75, 1.25, n)]); return c / c[-1] * L


def layout(r, d, w, h, x, z, free=None):
    """Lots for a block of w x h metres. free(x0, z0, x1, z1) -> bool vetoes lots (sites sharing the block)."""
    st = STYLE[d]; kind = pick(r, [a for a, _ in st["layouts"]], [b for _, b in st["layouts"]])
    if free is not None: kind = "rows"
    if d in (6, 9) and kind == "rows" and height(d, x, z, np.random.default_rng(0)) > 75: kind = "towers"
    lots, W, D = [], w / 2, h / 2; lo, hi = st["widths"]
    if kind in ("rows", "campus") :
        dp = min(D * 0.8, r.uniform(26, 34)) if d not in (4, 5, 7) else min(D * 0.62, r.uniform(13.5, 18)); a, b = -W, W
        if r.random() < 0.55 and free is None:       # cross-end buildings facing the avenue
            e = r.uniform(20, 30) if d not in (4, 5) else r.uniform(14, 17); g = 0.0 if d not in (4, 5) else 3.0
            for sg in (-1, 1): lots.append(Lot(*(sorted((sg * W, sg * (W - e)))[0], -D, sorted((sg * W, sg * (W - e)))[1], D), "NS" + ("E" if sg > 0 else "W"), "WE"[(sg < 0)]))
            a, b = -W + e + g, W - e - g
        for sd in (-1, 1):
            c = split(r, b - a, lo, hi)
            for i in range(len(c) - 1):
                x0, x1 = a + c[i], a + c[i + 1]; f = "N" if sd < 0 else "S"; yard = "S" if sd < 0 else "N"
                if a == -W and i == 0: f += "W"
                if b == W and i == len(c) - 2: f += "E"
                dd = dp * r.uniform(0.86, 1.0); lots.append(Lot(x0, -D if sd < 0 else D - dd, x1, -D + dd if sd < 0 else D, f, yard))
    elif kind == "deep":
        c = split(r, w, lo * 1.2, hi * 1.3)
        for i in range(len(c) - 1): lots.append(Lot(-W + c[i], -D, -W + c[i + 1], D, "NS" + ("W" if i == 0 else "") + ("E" if i == len(c) - 2 else "")))
    elif kind == "towers":
        n = int(r.integers(2, 4)) if w > 120 else 2; c = split(r, w - 9 * (n - 1), w / n, w / n)
        for i in range(n): lots.append(Lot(-W + c[i] + 9 * i, -D, -W + c[i + 1] + 9 * i, D, "NSEW"))
    elif kind == "civic":
        n = int(r.integers(1, 3)); c = split(r, w - 16 * (n - 1), w / n, w / n)
        for i in range(n): lots.append(Lot(-W + 5 + c[i] + 16 * i, -D + 6, -W - 5 + c[i + 1] + 16 * i, D - 6, "S" if r.random() < 0.5 else "N"))
    elif kind == "garden":
        n = int(r.integers(3, 6)); c = split(r, w, w / n, w / n)
        for i in range(n):
            for sd in (-1, 1):
                if r.random() < 0.1: continue
                x0, x1 = -W + c[i] + 3.5, -W + c[i + 1] - 3.5; dd = r.uniform(17, 24); g = r.uniform(3, 7); lots.append(Lot(x0, -D + g if sd < 0 else D - g - dd, x1, -D + g + dd if sd < 0 else D - g, "NSEW"))
    elif kind == "houses":
        n = int(w // 15)
        for i in range(n):
            for sd in (-1, 1): lots.append(Lot(-W + w * i / n, -D + 3 if sd < 0 else D - 21, -W + w * (i + 1) / n, -D + 21 if sd < 0 else D - 3, "NSEW"))
    elif kind == "works":
        n = int(r.integers(1, 3)); c = split(r, w, w / n, w / n)
        for i in range(n):
            q = r.uniform(0.55, 0.85) * h; sd = r.random() < 0.5; lots.append(Lot(-W + c[i] + 4, -D + 3 if sd else D - 3 - q, -W + c[i + 1] - 4, -D + 3 + q if sd else D - 3, "NSEW"))
    if free is not None: lots = [l for l in lots if free(l.x0, l.z0, l.x1, l.z1)]
    return kind, lots


def fill_block(k, r, d, w, h, x, z, free=None):
    """Builds one ordinary block on the kit (block frame already set). Returns its layout kind and lots."""
    kind, lots = layout(r, d, w, h, x, z, free); st = STYLE[d]; fns = [f for f, _ in st["fn"]]; ps = [p for _, p in st["fn"]]; theme = pick(r, fns, ps)
    for l in lots:
        H = height(d, x + (l.x0 + l.x1) / 2, z + (l.z0 + l.z1) / 2, r)
        fn = theme if r.random() < 0.62 else pick(r, fns, ps)
        if kind == "towers": fn = pick(r, [deco, glass], [3, 2] if d == 6 else [2, 5]); H = max(H, 34)
        elif kind == "civic": fn = civic
        elif kind == "garden": fn = villa
        elif kind == "houses": fn = house
        elif kind == "campus": fn = hall
        elif kind == "works": fn = shed if r.random() < 0.7 else warehouse
        elif fn is glass and (min(l.w, l.d) < 24 or H < 45): fn = midrise
        elif fn is deco and H < 40: fn = midrise
        elif fn is civic and l.w < 34: fn = midrise
        elif fn is villa and kind == "rows": fn = terrace
        elif fn is shed and kind == "deep" and r.random() < 0.5: fn = warehouse
        with k.style(tint=tint(r), seed=float(r.random())):
            if fn in (midrise, terrace, warehouse): fn(k, r, l, H, st["mats"] if fn is not warehouse else None)
            else: fn(k, r, l, H)
    return kind, lots
