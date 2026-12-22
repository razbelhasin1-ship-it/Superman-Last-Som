"""The plan of Carillon: coastline, street grids, districts, the 47 sites, bridges and railway.
Everything else (meshes, collision, traffic, map) is derived from this module.  `python plan.py` writes data/city.json."""
import json, math, os, sys
import numpy as np
from shapely.geometry import Polygon, box, LineString, Point, MultiPolygon
from shapely.ops import unary_union
from shapely import affinity
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

CURB = 0.15
SEA = -5.0
AV = lambda k: -90.0 + 180.0 * k       # avenues, k = -11 .. 14
ST = lambda k: 110.0 * k               # streets,  k = -38 .. 12
C0, C1, R0, R1 = -11, 13, -38, 11      # block columns (c: AV(c)..AV(c+1)) and rows (r: ST(r)..ST(r+1))

# ---------------------------------------------------------------- land
MAIN = Polygon([(-2110, -4230), (1930, -4230), (1930, -1896), (2470, -1896), (2470, -414), (1570, -414), (1570, 414), (2470, 414), (2470, 1410), (-2110, 1410)])
BASIN = box(1926, -1396, 2520, -1024)                      # Saltmarket Basin, open to the Sound
DOWN = Polygon([(-2050, 1630), (1650, 1630), (1850, 1900), (1700, 2600), (1000, 3400), (-300, 3900), (-1500, 3900), (-2050, 3400)]).buffer(-60).buffer(60, quad_segs=5)
A_LAND = MAIN.difference(BASIN)
ISLE_C = (4150.0, 1700.0)
DECK_W = {"lantern": 34.0, "quarry": 20.0, "ferrygate": 24.0, "narrows": 26.0, "stone": 24.0}

# ---------------------------------------------------------------- road types: total width, sidewalk, median
ROADS = {
    "street":    dict(total=20.0, walk=3.5, median=0.0, kind=1, lanes=[1.75], park=True, speed=9.0),
    "avenue":    dict(total=29.0, walk=4.5, median=0.0, kind=2, lanes=[1.7, 5.0], park=True, speed=13.0),
    "boulevard": dict(total=46.0, walk=6.0, median=8.0, kind=3, lanes=[5.9, 9.2, 12.5], park=True, speed=15.0),
    "bell":      dict(total=52.0, walk=8.0, median=9.0, kind=3, lanes=[6.4, 9.7, 13.0], park=True, speed=15.0),
    "elevated":  dict(total=34.0, walk=4.5, median=4.0, kind=3, lanes=[3.9, 7.2], park=True, speed=13.0),
    "dstreet":   dict(total=20.0, walk=3.5, median=0.0, kind=1, lanes=[1.75], park=True, speed=9.0),
    "davenue":   dict(total=27.0, walk=4.0, median=0.0, kind=2, lanes=[1.7, 5.0], park=True, speed=13.0),
    "quay":      dict(total=18.0, walk=3.0, median=0.0, kind=4, lanes=[1.75], park=False, speed=11.0),
}


def avenue_type(k): return {-2: "boulevard", 5: "elevated"}.get(k, "avenue")
def street_type(k, c):
    if k == 0: return "bell" if c >= 1 else "avenue"
    return "avenue" if k in (-24, -12, 4, 12, -4) else "street"


AV_NAMES = {-11: "Rowan Quay", -10: "Pelham Avenue", -9: "Tolliver Avenue", -8: "Finch Avenue", -7: "Aldous Avenue", -6: "Marlow Avenue", -5: "Juniper Avenue", -4: "Halden Avenue", -3: "Larkin Avenue",
            -2: "Meridian Boulevard", -1: "Vesper Avenue", 0: "Belfry West", 1: "Belfry East", 2: "Averline Avenue", 3: "Sexton Avenue", 4: "Coppergate", 5: "Harbour Line Avenue", 6: "Lamplighter Avenue", 7: "Ropewalk",
            8: "Tidewater Avenue", 9: "Inlet Quay", 10: "Cooperage Lane", 11: "Sailmaker Avenue", 12: "Chandler Avenue", 13: "Netloft Avenue", 14: "Sound Quay"}
_words = "Thimble Pemberton Finch Alder Bellows Candle Drover Ember Fennel Gannet Heron Ivory Jasper Kestrel Lintel Mallow Needle Osier Pewter Quarrel Rushlight Saffron Tansy Umber Violet Wicker Yarrow Zephyr Anvil Bramble Clover Damson Elder Flint Grindstone Hazel Inkwell Joiner Kettle Larch Mortar".split()
def street_name(k):
    fixed = {0: "Bell Avenue", -12: "Mortarboard Road", -24: "Assembly Road", -38: "Ridge Road", 4: "Ferry Road", 12: "Cutside North", -4: "Saltmarket Road", 3: "Thimble Street", 6: "Pemberton Row", -3: "Finch Street"}
    return fixed.get(k, _words[(k * 7 + 280) % len(_words)] + " Street")


# ---------------------------------------------------------------- districts
DISTRICTS = [
    dict(id=1, key="saltmarket", name="Saltmarket", borough="Uptown"), dict(id=2, key="assembly_hill", name="Assembly Hill", borough="Uptown"),
    dict(id=3, key="lindenway", name="Lindenway", borough="Uptown"), dict(id=4, key="racewell", name="Racewell", borough="Uptown"),
    dict(id=5, key="orchard_row", name="Orchard Row", borough="Midtown"), dict(id=6, key="bellmead", name="Bellmead", borough="Midtown"),
    dict(id=7, key="quadrangle", name="Quadrangle", borough="Midtown"), dict(id=8, key="gull_harbor", name="Gull Harbor", borough="Midtown"),
    dict(id=9, key="tannery_side", name="Tannery Side", borough="Downtown"), dict(id=10, key="furnace_point", name="Furnace Point", borough="Downtown"),
    dict(id=11, key="sorrel_island", name="Sorrel Island", borough="Island")]


def district_a(c, r):
    if r <= -25: return 4 if c <= -5 else 3
    if r <= -13: return 2 if c <= 2 else 1
    if r <= -5 and c >= 6: return 1
    if r <= -3: return 7 if c <= -5 else 6
    if r <= 3: return 5 if c <= -3 else 6
    return 5 if c <= -1 else 8


def district_d(x, z): return 10 if x < -420 + (z - 2600) * 0.12 else 9


# ---------------------------------------------------------------- the 47 sites
# cells: (c0, c1, r0, r1) on the main grid;  near: (x, z, cells wide, cells deep) on the downtown grid;  part: leaves the rest of the block to ordinary buildings
SITES = [
    dict(id="lantern_bridge", name="Lantern Bridge", d=1, at=(2430, 0), special=True, front=90),
    dict(id="plumb_line", name="The Plumb Line", d=1, cells=(9, 9, -8, -8), part=(0.0, 0.62, 0.22, 1.0), front="S"),
    dict(id="saltmarket_basin", name="Saltmarket Basin", d=1, cells=(11, 13, -13, -10), front="W"),
    dict(id="assembly_house", name="Assembly House", d=2, cells=(-2, -1, -19, -17), front="W"),
    dict(id="constabulary_hall", name="Constabulary Hall", d=2, cells=(-3, -3, -16, -16), front="E"),
    dict(id="high_court", name="High Court of Carillon", d=2, cells=(-3, -3, -19, -18), front="E"),
    dict(id="engine_house", name="Engine House No. 1", d=2, cells=(-2, -2, -15, -15), part=(0.0, 0.0, 0.55, 1.0), front="W"),
    dict(id="signal_office", name="The Signal Office", d=2, cells=(-7, -6, -21, -20), front="S"),
    dict(id="palm_house", name="The Palm House", d=3, cells=(1, 3, -33, -30), front="S"),
    dict(id="overlook_green", name="Overlook Green", d=3, cells=(8, 10, -37, -33), front="E"),
    dict(id="mint_merchant", name="Mint & Merchant Bank", d=3, cells=(-2, -2, -27, -27), part=(0.0, 0.0, 0.5, 1.0), front="W"),
    dict(id="hall_of_treaties", name="Hall of Treaties", d=3, cells=(-3, -2, -37, -33), front="S"),
    dict(id="quarry_bridge", name="Quarry Bridge", d=4, at=(-2430, -2970), special=True, front=0),
    dict(id="racewell_oval", name="Racewell Oval", d=4, cells=(-9, -7, -34, -31), front="S"),
    dict(id="thimble_street", name="17 Thimble Street", d=5, cells=(-6, -6, 3, 3), part=(0.38, 0.0, 0.48, 0.34), front="N"),
    dict(id="st_brannock", name="St. Brannock Hospital", d=5, cells=(-4, -3, 6, 7), front="N"),
    dict(id="heliostat", name="The Heliostat", d=5, cells=(-9, -8, 7, 9), front="N"),
    dict(id="bellmead_park", name="Bellmead Park", d=6, cells=(-2, -1, -8, -3), front="S"),
    dict(id="the_lanes", name="The Lanes", d=6, cells=(3, 4, -4, -3), front="S"),
    dict(id="marquee_theatre", name="Marquee Theatre", d=6, cells=(2, 2, 0, 0), part=(0.0, 0.0, 0.46, 1.0), front="N"),
    dict(id="larkin_labs", name="Larkin Laboratories", d=6, cells=(-4, -3, -6, -4), front="E"),
    dict(id="made_things", name="Museum of Made Things", d=6, cells=(0, 0, -6, -5), front="W"),
    dict(id="carillon", name="The Carillon", d=6, cells=(0, 0, -1, 0), front="E"),
    dict(id="hotel_averline", name="Hotel Averline", d=6, cells=(1, 1, -1, -1), front="S"),
    dict(id="the_stacks", name="The Stacks", d=6, cells=(-1, -1, -1, -1), front="E"),
    dict(id="university", name="University of Carillon", d=7, cells=(-9, -7, -9, -6), front="S"),
    dict(id="school_of_movement", name="School of Movement", d=7, cells=(-6, -6, -5, -5), front="S"),
    dict(id="unlikely_machines", name="Museum of Unlikely Machines", d=7, cells=(-10, -10, -5, -5), front="S"),
    dict(id="finch_street_school", name="Finch Street School", d=7, cells=(-8, -8, -4, -4), front="S"),
    dict(id="ferrygate_bridge", name="Ferrygate Bridge", d=8, at=(1350, 1520), special=True, front=90),
    dict(id="pemberton_row", name="402 Pemberton Row", d=8, cells=(7, 7, 6, 6), part=(0.52, 0.0, 0.62, 0.36), front="N"),
    dict(id="wavelength_house", name="Wavelength House", d=8, cells=(3, 3, 5, 5), front="N"),
    dict(id="halloran_spire", name="Halloran Spire", d=9, near=(330, 2230, 2, 1), front="S"),
    dict(id="halloran_plaza", name="Halloran Plaza", d=9, near=(330, 2230, 2, 1), below="halloran_spire", front="N"),
    dict(id="quill_crane", name="Quill & Crane", d=9, near=(-180, 2050, 1, 1), front="S"),
    dict(id="penhallow_shipping", name="Penhallow Shipping", d=9, near=(1420, 2330, 1, 1), front="E"),
    dict(id="brightwork", name="Brightwork", d=9, near=(760, 2760, 1, 1), front="N"),
    dict(id="tessellate", name="Tessellate", d=9, near=(-120, 2560, 1, 1), front="E"),
    dict(id="goodspeed_elevator", name="Goodspeed Elevator Co.", d=9, near=(900, 2330, 1, 1), front="W"),
    dict(id="marchetti_motors", name="Marchetti Motors", d=9, near=(260, 3130, 2, 2), front="N"),
    dict(id="narrows_bridge", name="Narrows Bridge", d=10, at=(-2400, 3060), special=True, front=0),
    dict(id="halloran_proving", name="Halloran Proving Ground", d=10, near=(-1560, 2830, 2, 2), front="E"),
    dict(id="calloway_dyeworks", name="Calloway Dyeworks", d=10, near=(-760, 2000, 2, 1), front="N"),
    dict(id="albatross_aerospace", name="Albatross Aerospace", d=10, near=(-960, 3390, 3, 2), front="N"),
    dict(id="automata_works", name="The Automata Works", d=10, near=(-820, 2560, 1, 1), front="E"),
    dict(id="steelworks", name="Number Nine Steelworks", d=10, near=(-1500, 2130, 3, 2), front="E"),
    dict(id="sorrel_fort", name="Sorrel Light & Fort", d=11, at=ISLE_C, special=True, front=180),
]
HEAD = {"N": 0.0, "W": math.pi / 2, "S": math.pi, "E": -math.pi / 2}   # yaw that turns local -Z towards that side


class Road:
    """Straight run between two junctions. a, b: centreline ends at the junction centres; t0, t1: metres cut off for the junctions."""
    __slots__ = ("a", "b", "type", "name", "cut", "na", "nb", "y", "frame", "poly", "median")
    def __init__(s, a, b, typ, name, na, nb):
        s.a, s.b, s.type, s.name, s.na, s.nb = np.array(a, float), np.array(b, float), typ, name, na, nb
        s.cut = [0.0, 0.0]; s.poly = s.median = None


class Block:
    __slots__ = ("poly", "lot", "frame", "size", "district", "site", "key", "corners", "walks")


class Plan:
    def __init__(s):
        s.blocks, s.roads, s.nodes, s.sites = [], [], {}, []
        s.site_cells = {}
        for q in SITES:
            if "cells" in q:
                c0, c1, r0, r1 = q["cells"]
                for c in range(c0, c1 + 1):
                    for r in range(r0, r1 + 1): s.site_cells[c, r] = q
        s._grid_a(); s._grid_d(); s._bridges(); s._finish()

    # ------------------------------------------------ main grid
    def _land_a(s, c, r):
        x, z = AV(c) + 90, ST(r) + 55
        return A_LAND.contains(Point(x, z)) and not BASIN.contains(Point(x, z))

    def _grid_a(s):
        land = lambda c, r: s._land_a(c, r) or s.site_cells.get((c, r), {}).get("id") == "saltmarket_basin"
        own = lambda c, r: s.site_cells[c, r]["id"] if (c, r) in s.site_cells and "part" not in s.site_cells[c, r] else None
        same = lambda a, b: own(*a) is not None and own(*a) == own(*b)
        def nid(i, k): return f"a{i}_{k}"
        def quay_ok(p):   # a road may run where its carriageway is on land
            return A_LAND.buffer(0.1).contains(p)
        seg = {}
        for i in range(C0, C1 + 2):              # avenues
            for r in range(R0, R1 + 1):
                l, rt = (i - 1, r), (i, r)
                if same(l, rt): continue
                t = avenue_type(i); w = ROADS[t]["total"] / 2 - 1
                if not quay_ok(box(AV(i) - w, ST(r) + 12, AV(i) + w, ST(r + 1) - 12)): continue
                if i == -2 and -37 <= r <= -33: continue
                if i == 14 and (-9 <= r <= -5 or 4 <= r <= 8): continue        # the Lantern Bridge approaches
                seg["v", i, r] = Road((AV(i), ST(r)), (AV(i), ST(r + 1)), t, AV_NAMES[i], nid(i, r), nid(i, r + 1))
        for k in range(R0, R1 + 2):              # streets
            for c in range(C0, C1 + 1):
                if same((c, k - 1), (c, k)): continue
                t = street_type(k, c); w = ROADS[t]["total"] / 2 - 1
                if not quay_ok(box(AV(c) + 16, ST(k) - w, AV(c + 1) - 16, ST(k) + w)): continue
                seg["h", c, k] = Road((AV(c), ST(k)), (AV(c + 1), ST(k)), t, street_name(k), nid(c, k), nid(c + 1, k))
        s.seg = seg
        for r in seg.values(): s._add(r)
        # blocks, merged over superblocks
        done = set()
        for c in range(C0, C1 + 1):
            for r in range(R0, R1 + 1):
                if (c, r) in done or not land(c, r): continue
                q = s.site_cells.get((c, r)); rng = q["cells"] if q else (c, c, r, r)
                c0, c1, r0, r1 = rng
                for a in range(c0, c1 + 1):
                    for b in range(r0, r1 + 1): done.add((a, b))
                hv = lambda i, rr: ROADS[avenue_type(i)]["total"] / 2
                hh = lambda k, cc: ROADS[street_type(k, cc)]["total"] / 2
                x0, x1, z0, z1 = AV(c0) + hv(c0, r0), AV(c1 + 1) - hv(c1 + 1, r0), ST(r0) + hh(r0, c0), ST(r1 + 1) - hh(r1 + 1, c0)
                wx0, wx1 = ROADS[avenue_type(c0)]["walk"], ROADS[avenue_type(c1 + 1)]["walk"]; wz0, wz1 = ROADS[street_type(r0, c0)]["walk"], ROADS[street_type(r1 + 1, c0)]["walk"]
                if q and q["id"] == "saltmarket_basin": continue
                b = Block(); b.key = f"a{c0}_{r0}"; b.district = q["d"] if q else district_a(c, r); b.site = q["id"] if q else None
                b.frame = ((x0 + x1) / 2, (z0 + z1) / 2, 0.0); b.size = (x1 - x0, z1 - z0); b.walks = (wx0, wx1, wz0, wz1)
                b.lot = box(x0, z0, x1, z1); b.poly = _round(box(x0 - wx0, z0 - wz0, x1 + wx1, z1 + wz1), 5.0)
                s.blocks.append(b)

    def _add(s, r):
        s.roads.append(r)
        for n, p in ((r.na, r.a), (r.nb, r.b)): s.nodes.setdefault(n, dict(p=(float(p[0]), float(p[1])), roads=[]))["roads"].append(r)

    # ------------------------------------------------ downtown grid, turned 16 degrees
    DO, DA, DU, DV = np.array([330.0, 2400.0]), math.radians(16.0), 172.0, 124.0
    def d2w(s, u, v):
        c, n = math.cos(s.DA), math.sin(s.DA); return s.DO + np.array([c * u - n * v, n * u + c * v])
    def w2d(s, x, z):
        c, n = math.cos(s.DA), math.sin(s.DA); d = np.array([x, z]) - s.DO; return np.array([c * d[0] + n * d[1], -n * d[0] + c * d[1]])

    def _grid_d(s):
        ring = DOWN.buffer(-24.0)                       # centreline of the quay road
        ring = ring.simplify(0.5); s.ring = ring
        inner = DOWN.buffer(-24.0 - ROADS["quay"]["total"] / 2)
        cells = {}
        for i in range(-18, 14):
            for j in range(-10, 16):
                q = [s.d2w(i * s.DU + a, j * s.DV + b) for a, b in ((14, 11), (s.DU - 14, 11), (s.DU - 14, s.DV - 11), (14, s.DV - 11))]
                if inner.contains(Polygon(q)): cells[i, j] = None
        # sites take the free cells nearest to their target
        s.site_d = {}
        for q in SITES:
            if "near" not in q: continue
            x, z, w, h = q["near"]; best = None
            if "below" in q:
                i, j = s.site_d[q["below"]][:2]; best = (0, i, j + 1)
            else:
                for (i, j) in cells:
                    if all(cells.get((i + a, j + b), 1) is None for a in range(w) for b in range(h)) and (q["id"] != "halloran_spire" or all(cells.get((i + a, j + 1), 1) is None for a in range(w))):
                        p = s.d2w((i + w / 2) * s.DU, (j + h / 2) * s.DV); d = math.hypot(p[0] - x, p[1] - z)
                        if best is None or d < best[0]: best = (d, i, j)
            _, i, j = best; s.site_d[q["id"]] = (i, j, w, h)
            for a in range(w):
                for b in range(h): cells[i + a, j + b] = q["id"]
        s.cells_d = cells
        own = lambda c: cells.get(c) if c in cells else None
        grp = lambda c: "halloran" if (own(c) or "").startswith("halloran_") and own(c) != "halloran_proving" else own(c)
        same = lambda a, b: grp(a) is not None and grp(a) == grp(b)
        avt = lambda i: "davenue" if i % 2 == 0 else "dstreet"
        stt = lambda j: "davenue" if j % 3 == 0 else "dstreet"
        ringline = LineString(ring.exterior.coords)
        have_v, have_h = {}, {}
        for (i, j) in cells:
            have_v[i, j] = have_v[i + 1, j] = True; have_h[i, j] = have_h[i, j + 1] = True
        nid = lambda i, j: f"d{i}_{j}"
        dn = "Tanner Bark Vat Curry Hide Awl Bridle Buckle Welt Last Clog Saddle Strap Tallow Lime Sumac Oakum Cordwain Glover Harness Pelt Fuller".split()
        ends = {}
        for (i, j) in sorted(have_v):
            if same((i - 1, j), (i, j)): continue
            s._add(Road(s.d2w(i * s.DU, j * s.DV), s.d2w(i * s.DU, (j + 1) * s.DV), avt(i), dn[(i + 18) % len(dn)] + (" Avenue" if avt(i) == "davenue" else " Lane"), nid(i, j), nid(i, j + 1)))
            ends.setdefault(("v", i), []).append(j)
        for (i, j) in sorted(have_h):
            if same((i, j - 1), (i, j)): continue
            s._add(Road(s.d2w(i * s.DU, j * s.DV), s.d2w((i + 1) * s.DU, j * s.DV), stt(j), dn[(j * 5 + 60) % len(dn)] + (" Road" if stt(j) == "davenue" else " Street"), nid(i, j), nid(i + 1, j)))
            ends.setdefault(("h", j), []).append(i)
        # spurs from the grid's edge to the quay road
        junction = []
        for n in list(s.nodes):
            if not n.startswith("d"): continue
            i, j = map(int, n[1:].split("_")); p = np.array(s.nodes[n]["p"])
            for di, dj, t in ((1, 0, stt(j)), (-1, 0, stt(j)), (0, 1, avt(i)), (0, -1, avt(i))):
                q = f"d{i + di}_{j + dj}"
                if any(q in (r.na, r.nb) for r in s.nodes[n]["roads"]): continue
                if di and ((i if di > 0 else i - 1, j) in cells or (i if di > 0 else i - 1, j - 1) in cells): continue
                if dj and ((i, j if dj > 0 else j - 1) in cells or (i - 1, j if dj > 0 else j - 1) in cells): continue
                back = any(((s.nodes[n]["p"][0] - np.array(r.a if r.nb == n else r.b)[0]) * (s.d2w(di, dj) - s.DO)[0] + (s.nodes[n]["p"][1] - np.array(r.a if r.nb == n else r.b)[1]) * (s.d2w(di, dj) - s.DO)[1]) > 60 for r in s.nodes[n]["roads"])
                if not back: continue
                f = s.d2w(di * 1000, dj * 1000) - s.DO
                x = LineString([p, p + f]).intersection(ringline)
                if x.is_empty: continue
                x = min(getattr(x, "geoms", [x]), key=lambda g: Point(p).distance(g)); d = Point(p).distance(x)
                if d < 26 or d > 330: continue
                m = f"q{n[1:]}_{di}_{dj}"; junction.append((ringline.project(x), m, np.array([x.x, x.y])))
                nm = next(r.name for r in s.nodes[n]["roads"] if (abs((r.b - r.a) @ f) > 1))
                s._add(Road(p, (x.x, x.y), t, nm, n, m))
        s.junction = junction; s.ringline = ringline

    # ------------------------------------------------ bridges and their landings
    BRIDGES = [
        dict(id="lantern", site="lantern_bridge", a=(2430, -990), b=(2430, 990), deck=[(0, 0), (0.05, 1.2), (0.27, 41), (0.5, 44.5), (0.73, 41), (0.95, 1.2), (1, 0)], w=34.0, name="Lantern Bridge"),
        dict(id="quarry", site="quarry_bridge", a=(-2070, -2970), b=(-2800, -2970), deck=[(0, 0), (0.12, 6), (0.5, 15), (0.88, 6), (1, 2)], w=20.0, name="Quarry Bridge"),
        dict(id="ferrygate", site="ferrygate_bridge", a=(1350, 1320), b=(1350, 1700), deck=[(0, 0), (0.24, 11), (0.35, 13.5), (0.7, 13.5), (0.8, 11), (1, 0)], w=24.0, name="Ferrygate Bridge"),
        dict(id="narrows", site="narrows_bridge", a=(-1880, 3060), b=(-2900, 3060), deck=[(0, 0), (0.16, 24), (0.5, 33), (0.84, 26), (1, 8)], w=26.0, name="Narrows Bridge"),
        dict(id="cut_meridian", site=None, a=(-450, 1320), b=(-450, 1700), deck=[(0, 0), (0.25, 7.5), (0.5, 9.5), (0.75, 7.5), (1, 0)], w=26.0, name="Meridian Bridge"),
        dict(id="cut_west", site=None, a=(-1350, 1320), b=(-1350, 1700), deck=[(0, 0), (0.25, 7.5), (0.5, 9.5), (0.75, 7.5), (1, 0)], w=20.0, name="Tolliver Bridge"),
        dict(id="cut_east", site=None, a=(450, 1320), b=(450, 1700), deck=[(0, 0), (0.25, 7.5), (0.5, 9.5), (0.75, 7.5), (1, 0)], w=20.0, name="Sexton Bridge"),
    ]
    def _bridges(s):
        s.bridges = [dict(b) for b in s.BRIDGES]
        # land the downtown ends on the quay road, the Narrows approach on Furnace Point's western quay
        for b in s.bridges:
            for e in ("a", "b"):
                p = np.array(b[e], float)
                if DOWN.buffer(60).contains(Point(p)) and not A_LAND.contains(Point(p)):
                    o = np.array(b["b" if e == "a" else "a"], float); d = p - o; d /= np.linalg.norm(d)
                    x = LineString([o, p + d * 400]).intersection(s.ringline); x = min(getattr(x, "geoms", [x]), key=lambda g: Point(o).distance(g))
                    # the deck comes down beyond the quay road: a junction on the ring, reached by a ramp along the approach
                    b[e] = (x.x, x.y); m = f"q_{b['id']}"; s.junction.append((s.ringline.project(x), m, np.array([x.x, x.y]))); b["n" + e] = m
        s.junction.sort(key=lambda j: j[0]); L = s.ringline.length; merged = []
        for d, m, p in s.junction:
            if merged and d - merged[-1][0] < 34:       # too close together: share one junction
                k = merged[-1]
                for r in s.roads:
                    for e in ("na", "nb"):
                        if getattr(r, e) == m:
                            setattr(r, e, k[1]); (r.b if e == "nb" else r.a)[:] = k[2]; s.nodes.setdefault(k[1], dict(p=tuple(k[2]), roads=[]))["roads"].append(r)
                for b in s.bridges:
                    for e in ("a", "b"):
                        if b.get("n" + e) == m: b["n" + e] = k[1]; b[e] = tuple(k[2])
                s.nodes.pop(m, None); continue
            merged.append([d, m, p])
        s.junction = merged
        co = list(s.ringline.coords); cd = [s.ringline.project(Point(c)) for c in co[:-1]]
        pts = sorted([(d, m, tuple(p)) for d, m, p in merged] + [(d, None, c) for d, c in zip(cd, co) if all(abs(d - j[0]) > 12 for j in merged)])
        for i in range(len(pts)):
            d0, m0, p0 = pts[i]; d1, m1, p1 = pts[(i + 1) % len(pts)]
            n0, n1 = m0 or f"r{i}", m1 or f"r{(i + 1) % len(pts)}"
            s._add(Road(p0, p1, "quay", "Tannery Quay", n0, n1))
        for b in s.bridges:
            for e, o in (("a", "b"), ("b", "a")):
                if "n" + e in b: continue
                x, z = b[e]; best = min((n for n in s.nodes if not n.startswith("w")), key=lambda n: math.hypot(s.nodes[n]["p"][0] - x, s.nodes[n]["p"][1] - z))
                if math.hypot(s.nodes[best]["p"][0] - x, s.nodes[best]["p"][1] - z) < 45: b["n" + e] = best
                else: b["n" + e] = f"w_{b['id']}"

    # ------------------------------------------------ polygons
    def _finish(s):
        """Junction cut-backs, carriageway polygons, medians, downtown blocks and the paved remainder."""
        from collections import defaultdict
        dirs = defaultdict(list)
        for r in s.roads:
            d = (r.b - r.a) / np.linalg.norm(r.b - r.a); dirs[r.na].append((d, r, 0)); dirs[r.nb].append((-d, r, 1))
        for n, ls in dirs.items():
            for d, r, e in ls:
                need = 0.0
                for d2, r2, _ in ls:
                    if r2 is r: continue
                    cr = abs(d[0] * d2[1] - d[1] * d2[0]); dt = float(d @ d2)
                    h1, h2 = _half(r), _half(r2)
                    if cr < 0.2: need = max(need, 0.0 if dt < 0 else 20.0); continue
                    need = max(need, (h2 + h1 * max(dt, 0.0)) / cr + (5.0 if r.type != "quay" or r2.type != "quay" else 1.0))
                r.cut[e] = min(need, 30.0)
        polys, s.junctions = [], []
        for r in s.roads:
            d = (r.b - r.a); L = np.linalg.norm(d); d /= L; nx = np.array([-d[1], d[0]]); h = _half(r)
            a, b = r.a + d * r.cut[0], r.b - d * r.cut[1]
            if (b - a) @ d < 4: r.poly = None; continue
            r.poly = Polygon([a + nx * h, b + nx * h, b - nx * h, a - nx * h]); polys.append(r.poly)
            m = ROADS[r.type]["median"]
            if m and L > 60:
                a2, b2 = a + d * 7, b - d * 7; r.median = Polygon([a2 + nx * m / 2, b2 + nx * m / 2, b2 - nx * m / 2, a2 - nx * m / 2]).buffer(-m * 0.45).buffer(m * 0.45, quad_segs=3)
        for n, ls in dirs.items():
            c = np.array(s.nodes[n]["p"]); pts = [c]
            q = []
            for d, r, e in ls:
                nx = np.array([-d[1], d[0]]); h = _half(r); w = r.cut[e] + 0.02
                q.append(Polygon([c + nx * h, c + d * w + nx * h, c + d * w - nx * h, c - nx * h]))
                pts.append(c)
            u = unary_union(q + [Point(c).buffer(min(_half(r) for _, r, _ in ls) * 0.98, quad_segs=2)])
            u = u.buffer(5.0, quad_segs=3, join_style="mitre").buffer(-5.0, quad_segs=3) if len(ls) > 2 else u.buffer(1.5, quad_segs=2).buffer(-1.5, quad_segs=2)
            others = [r.poly for _, r, _ in ls if r.poly is not None]
            u = u.difference(unary_union(others)) if others else u
            u = _big(u)
            s.nodes[n]["poly"] = u; polys.append(u)
        s.carriage = unary_union([p.buffer(0.01) for p in polys])
        # downtown blocks: what the streets leave over inside the quay road
        ringpoly = DOWN.buffer(-24.0 - ROADS["quay"]["total"] / 2 + ROADS["quay"]["walk"])
        done = set()
        for (i, j), q in s.cells_d.items():
            if (i, j) in done: continue
            w = h = 1
            if q: i, j, w, h = s.site_d[q]
            for a in range(w):
                for b in range(h): done.add((i + a, j + b))
            avt = lambda k: ROADS["davenue" if k % 2 == 0 else "dstreet"]; stt = lambda k: ROADS["davenue" if k % 3 == 0 else "dstreet"]
            u0, u1, v0, v1 = i * s.DU + avt(i)["total"] / 2, (i + w) * s.DU - avt(i + w)["total"] / 2, j * s.DV + stt(j)["total"] / 2, (j + h) * s.DV - stt(j + h)["total"] / 2
            if q == "halloran_spire": v1 = (j + h) * s.DV
            if q == "halloran_plaza": v0 = j * s.DV
            wk = (avt(i)["walk"], avt(i + w)["walk"], 0 if q == "halloran_plaza" else stt(j)["walk"], 0 if q == "halloran_spire" else stt(j + h)["walk"])
            b = Block(); b.key = f"d{i}_{j}"; b.site = q; ce = s.d2w((u0 + u1) / 2, (v0 + v1) / 2)
            b.district = next(x["d"] for x in SITES if x["id"] == q) if q else district_d(*ce)
            b.frame = (float(ce[0]), float(ce[1]), -s.DA); b.size = (u1 - u0, v1 - v0); b.walks = wk
            b.lot = Polygon([s.d2w(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])
            pl = Polygon([s.d2w(u, v) for u, v in ((u0 - wk[0], v0 - wk[2]), (u1 + wk[1], v0 - wk[2]), (u1 + wk[1], v1 + wk[3]), (u0 - wk[0], v1 + wk[3]))])
            b.poly = _round(pl, 5.0) if not (q or "").startswith("halloran_sp") and q != "halloran_plaza" else pl
            s.blocks.append(b)
        # everything on land that is neither carriageway nor block: quays, promenades, odd corners
        land = unary_union([A_LAND, DOWN]); medians = unary_union([r.median for r in s.roads if r.median is not None])
        s.medians = medians
        rest = land.difference(s.carriage).difference(unary_union([b.poly.buffer(0.02) for b in s.blocks]))
        s.rest = [p for p in getattr(rest, "geoms", [rest]) if p.area > 6.0]
        s.land = land
        # sites
        for q in SITES:
            e = dict(q); b = next((b for b in s.blocks if b.site == q["id"]), None)
            if b is not None:
                (cx, cz, a), (w, d) = b.frame, b.size
                if "part" in q:
                    u0, v0, u1, v1 = q["part"]; X0, X1, Z0, Z1 = (u0 - .5) * w, (u1 - .5) * w, (v0 - .5) * d, (v1 - .5) * d
                    cx, cz, w, d = cx + (X0 + X1) / 2, cz + (Z0 + Z1) / 2, X1 - X0, Z1 - Z0; e["rest_of_block"] = True
                e.update(x=cx, z=cz, frame=a, w=w, d=d)
            elif q["id"] == "saltmarket_basin": e.update(x=(BASIN.bounds[0] + 2470) / 2, z=(BASIN.bounds[1] + BASIN.bounds[3]) / 2, frame=0.0, w=2470 - 1904.5, d=440 - 24)
            else: e.update(x=q["at"][0], z=q["at"][1], frame=0.0, w=0, d=0)
            hd = HEAD[q["front"]] if isinstance(q["front"], str) else math.radians(q["front"])
            e["yaw"] = e["frame"] + hd
            # footprint seen from the front: width across the facade, depth away from it
            e["fw"], e["fd"] = (e["d"], e["w"]) if q["front"] in ("E", "W") else (e["w"], e["d"])
            s.sites.append(e)

    # ------------------------------------------------ elevated railway: closed loop at deck height
    def rail(s):
        R = 70.0; x0, x1, z0, z1 = 810.0, 2430.0, -1870.0, 1384.0
        pts = []
        def arc(cx, cz, a0, a1):
            for t in np.linspace(a0, a1, 13): pts.append((cx + R * math.cos(t), cz + R * math.sin(t)))
        arc(x1 - R, z0 + R, -math.pi / 2, 0); arc(x1 - R, z1 - R, 0, math.pi / 2); arc(x0 + R, z1 - R, math.pi / 2, math.pi); arc(x0 + R, z0 + R, math.pi, 1.5 * math.pi)
        p = np.array(pts); q = [p[0]]
        for a, b in zip(p, np.roll(p, -1, 0)):
            n = max(1, int(np.linalg.norm(b - a) // 18))
            for t in range(1, n + 1): q.append(a + (b - a) * t / n)
        q = np.array(q[:-1]); y = np.full(len(q), 9.2)
        lb = next(b for b in s.bridges if b["id"] == "lantern")
        for i, (x, z) in enumerate(q):
            if abs(x - 2430) < 1 and -1200 < z < 1200: y[i] = max(9.2, deck_y(lb, (z + 990) / 1980.0))
        k = np.ones(7) / 7; y2 = np.convolve(np.r_[y[-3:], y, y[:3]], k, "valid")
        return np.c_[q[:, 0], y2, q[:, 1]]


def deck_y(b, t):
    """Smooth deck height along a bridge, t = 0..1."""
    ts, ys = zip(*b["deck"]); t = min(max(t, 0.0), 1.0)
    i = min(max(np.searchsorted(ts, t) - 1, 0), len(ts) - 2)
    m = [0.0] * len(ts)
    for k in range(1, len(ts) - 1):
        a, c = (ys[k] - ys[k - 1]) / (ts[k] - ts[k - 1]), (ys[k + 1] - ys[k]) / (ts[k + 1] - ts[k]); m[k] = 0.0 if a * c <= 0 else 2 * a * c / (a + c)
    h = ts[i + 1] - ts[i]; u = (t - ts[i]) / h
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * ys[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i] + (-2 * u ** 3 + 3 * u ** 2) * ys[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1])


def _half(r): t = ROADS[r.type]; return t["total"] / 2 - t["walk"]
def _round(p, r): return p.buffer(-r, join_style="mitre").buffer(r, quad_segs=3)
def _big(g): return max(g.geoms, key=lambda q: q.area) if isinstance(g, MultiPolygon) else g


def heading_name(q): return q["front"]


def export(plan, path):
    L = dict(version=1, units="metres; +X east, -Z north, +Y up", street_y=0, sea_y=SEA, districts=[], sites=[], bridges=[])
    for d in DISTRICTS:
        bs = [b for b in plan.blocks if b.district == d["id"]]
        c = np.mean([b.frame[:2] for b in bs], 0) if bs else ISLE_C
        L["districts"].append(dict(d, x=round(float(c[0]), 1), z=round(float(c[1]), 1)))
    for i, q in enumerate(plan.sites):
        L["sites"].append(dict(n=i + 1, id=q["id"], name=q["name"], district=q["d"], x=round(q["x"], 2), z=round(q["z"], 2), yaw=round(q["yaw"], 4), w=round(q["fw"], 1), d=round(q["fd"], 1),
                               scene=f"res://assets/city/landmarks/{q['id']}.res"))
    for b in plan.bridges:
        L["bridges"].append(dict(id=b["id"], name=b["name"], a=[round(float(v), 2) for v in b["a"]], b=[round(float(v), 2) for v in b["b"]], width=b["w"], deck=[round(deck_y(b, t), 2) for t in np.linspace(0, 1, 41)]))
    json.dump(L, open(path, "w"), indent=1)
    return L


if __name__ == "__main__":
    import time
    t = time.time(); p = Plan(); print("plan", round(time.time() - t, 2), "s;", len(p.blocks), "blocks", len(p.roads), "roads", len(p.nodes), "junctions", len(p.rest), "quay pieces", len(p.sites), "sites")
    print("land %.2f km2, carriageway %.2f, blocks %.2f, rest %.2f" % tuple(x / 1e6 for x in (p.land.area, p.carriage.area, sum(b.poly.area for b in p.blocks), sum(q.area for q in p.rest))))
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    export(p, os.path.join(root, "data/city.json"))
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        f, ax = plt.subplots(figsize=(15, 15)); col = ["", "#c98", "#cc9", "#9c9", "#9bb", "#db8", "#ea7", "#a9c", "#8bd", "#99a", "#a87", "#777"]
        def draw(g, **k):
            for q in getattr(g, "geoms", [g]):
                if q.is_empty: continue
                ax.fill(*q.exterior.xy, **k)
                for h in q.interiors: ax.fill(*h.xy, color="#cfe3ef")
        for q in p.rest: draw(q, color="#eee3c8")
        for b in p.blocks: draw(b.poly, color=col[b.district], ec="k", lw=.15)
        for r in p.roads:
            if r.poly is not None: draw(r.poly, color="#555")
            else: ax.plot(*zip(r.a, r.b), "r-", lw=2)
        for n in p.nodes.values(): draw(n["poly"], color="#777")
        draw(p.medians, color="#4a4")
        for q in p.sites: ax.plot(q["x"], q["z"], "k*", ms=5); ax.annotate(q["name"], (q["x"], q["z"]), fontsize=5.5)
        for b in p.bridges: ax.plot(*zip(b["a"], b["b"]), "b-", lw=3)
        y = p.rail(); ax.plot(y[:, 0], y[:, 2], "m-", lw=1)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_facecolor("#cfe3ef"); f.tight_layout(); f.savefig(sys.argv[1], dpi=110)
