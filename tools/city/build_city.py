"""Builds everything the running city needs from the plan.
    python tools/city/build_city.py [--only blocks,ground,maps,far,net] [--jobs 3]
Raw files go to $CITY_TMP; tools/godot/build_city.gd turns them into resources under assets/city/."""
import argparse, glob, json, math, multiprocessing as mp, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from city import plan as PL, buildings as B, ground as G  # noqa: E402
from city.kit import Kit, FAR, MID, NEAR, FACADE, PLAIN, P, F, ROOT, rect  # noqa: E402
from common import meshio  # noqa: E402
from shapely.geometry import box, Point  # noqa: E402

TMP = os.environ.get("CITY_TMP", "/tmp/carillon"); CW, CD = 360.0, 330.0     # chunk size
SUN = np.array([0.52, 0.66, 0.55]); SUN /= np.linalg.norm(SUN)               # towards the sun: south-east, 41 degrees up
plan = None


def cid(x, z): return (math.floor((x + 90) / CW), math.floor((z + 110) / CD))
def origin(c): return np.array([(c[0] + 0.5) * CW - 90, 0.0, (c[1] + 0.5) * CD - 110])


def pack(k, org):
    """Collision and props of a kit, relative to an origin."""
    bx = [[b[0] - org[0], b[1] - org[1], b[2] - org[2], *b[3:]] for b in k.boxes]
    hl = [(h - org).round(3).tolist() for h in k.hulls]; pr = {}
    for kind, x, y, z, yaw, s, v in k.props: pr.setdefault(kind, []).append([round(x - org[0], 2), round(y - org[1], 2), round(z - org[2], 2), round(yaw, 3), round(s, 3), round(v, 3)])
    return dict(boxes=[[round(v, 3) for v in b] for b in bx], hulls=hl, props=pr, marks={n: [round(m[0] - org[0], 2), round(m[1] - org[1], 2), round(m[2] - org[2], 2), m[3]] for n, m in k.marks.items()})


def site_free(b):
    q = next((q for q in plan.sites if q["id"] == b.site and q.get("rest_of_block")), None)
    if q is None: return None
    u0, v0, u1, v1 = q["part"]; w, d = b.size; X0, X1, Z0, Z1 = (u0 - .5) * w - .1, (u1 - .5) * w + .1, (v0 - .5) * d - .1, (v1 - .5) * d + .1
    return lambda x0, z0, x1, z1: x1 <= X0 + .6 or x0 >= X1 - .6 or z1 <= Z0 + .6 or z0 >= Z1 - .6


def do_chunk(c):
    org = origin(c); k = Kit(); kinds = {}
    for b in plan.blocks:
        if cid(b.frame[0], b.frame[1]) != c: continue
        r = np.random.default_rng(abs(hash(b.key)) % 2 ** 31 if False else sum(ord(q) * 131 ** i for i, q in enumerate(b.key)) % 2 ** 31)
        free = site_free(b)
        if b.site and free is None: kinds[b.key] = "site"
        else:
            if free is not None: kind = _fill_around(k, r, b, free)
            else:
                with k.at(b.frame[0], PL.CURB, b.frame[1], b.frame[2]): kind, _ = B.fill_block(k, r, b.district, *b.size, b.frame[0], b.frame[1])
            kinds[b.key] = kind
            if kind == "square": G.square(k, b, r)
        if not (b.site in ("bellmead_park",)): G.street_props(k, b, r)
    if not k.parts: return c, kinds, None
    surf = k.surfaces(MID, org, (FACADE, PLAIN)); meta = pack(k, org); meta.update(origin=org.tolist(), id=list(c))
    if surf: meshio.write(f"{TMP}/chunk_{c[0]}_{c[1]}.whm", surf, meta=meta)
    far = [q[1:] for q in k.parts if q[0] & FAR]
    pickle.dump(dict(far=far, boxes=k.boxes, hulls=k.hulls), open(f"{TMP}/chunk_{c[0]}_{c[1]}.pkl", "wb"))
    return c, kinds, (k.tris(FAR), k.tris(MID), len(k.boxes), len(k.hulls), len(k.props))


def _fill_around(k, r, b, free):
    """Rows of ordinary lots cut to fit round a site that takes part of the block."""
    q = next(q for q in plan.sites if q["id"] == b.site); u0, v0, u1, v1 = q["part"]; w, d = b.size
    X0, X1, Z0, Z1 = (u0 - .5) * w, (u1 - .5) * w, (v0 - .5) * d, (v1 - .5) * d; st = B.STYLE[b.district]; lo, hi = st["widths"]; dp = 15.0 if b.district in (4, 5) else (17.0 if q["id"] == "pemberton_row" else 30.0)
    lots = []
    for sd in (-1, 1):
        z0, z1 = (-d / 2, -d / 2 + dp) if sd < 0 else (d / 2 - dp, d / 2); f, yd = ("N", "S") if sd < 0 else ("S", "N")
        spans = [(-w / 2, w / 2)]
        if z0 < Z1 and z1 > Z0: spans = [(-w / 2, X0), (X1, w / 2)]
        for a, e in spans:
            if e - a < 7: continue
            c = B.split(r, e - a, lo, hi)
            for i in range(len(c) - 1): lots.append(B.Lot(a + c[i], z0, a + c[i + 1], z1, f + ("W" if a + c[i] < -w / 2 + .1 else "") + ("E" if a + c[i + 1] > w / 2 - .1 else ""), yd))
    with k.at(b.frame[0], PL.CURB, b.frame[1], b.frame[2]):
        for l in lots:
            H = B.height(b.district, *b.frame[:2], r); fn = B.pick(r, [f for f, _ in st["fn"]], [p for _, p in st["fn"]])
            if fn is B.civic: fn = B.midrise
            if b.district in (5,) or q["id"] == "pemberton_row": fn = B.terrace
            if fn in (B.glass, B.deco): fn = B.deco if min(l.w, l.d) >= 24 and H > 40 else B.midrise
            if fn is B.villa: fn = B.terrace
            with k.style(tint=B.tint(r), seed=float(r.random())): fn(k, r, l, H, *([st["mats"]] if fn in (B.midrise, B.terrace) else []))
    return "part"


def do_ground(t):
    """Ground tile of 2 x 2 chunks: resident at all distances."""
    c, kinds = t; org = np.array([(c[0] + 0.5) * CW * 2 - 90, 0.0, (c[1] + 0.5) * CD * 2 - 110]); cell = lambda x, z: (math.floor((x + 90) / (2 * CW)), math.floor((z + 110) / (2 * CD)))
    k, tile = Kit(), G.Tile(); r = np.random.default_rng(c[0] * 911 + c[1] * 37 + 5000); k.tag = MID
    rs = [q for q in plan.roads if cell(*((q.a + q.b) / 2)) == c]; ns = [(n, q) for n, q in plan.nodes.items() if cell(*q["p"]) == c]
    G.carriageways(tile, rs, [q for _, q in ns])
    for b in plan.blocks:
        if cell(b.frame[0], b.frame[1]) == c: G.block_ground(k, plan, b, kinds.get(b.key, ""), r)
    G.medians(k, plan, rs, r); sig = G.signals(k, ns)
    full = box(c[0] * 2 * CW - 90, c[1] * 2 * CD - 110, (c[0] + 1) * 2 * CW - 90, (c[1] + 1) * 2 * CD - 110)
    for p in plan.quay:
        g = p.intersection(full)
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and q.area > 1: G.quays(k, plan, q, plan.shore, r)
    s = k.surfaces(MID, org, (PLAIN,)); rd = tile.surface(org)
    if rd is not None: s.append(rd)
    if not s: return None
    tri = [x["vertex"][x["index"][:, [0, 2, 1]]].reshape(-1, 3) for x in s]
    meta = pack(k, org); meta.update(origin=org.tolist(), id=list(c), signals=sig)
    s2 = s + [dict(name="_collision", vertex=np.concatenate(tri), index=np.arange(sum(map(len, tri))).reshape(-1, 3))]
    meshio.write(f"{TMP}/ground_{c[0]}_{c[1]}.whm", s2, meta=meta); return c, sum(len(x["index"]) for x in s), len(k.props)


# ---------------------------------------------------------------- maps
MX0, MZ0, MX1, MZ1, RES = -3200.0, -4700.0, 5000.0, 4500.0, 2.0


def raster(shapes, res=RES):
    """Highest solid surface on a grid, from collision shapes [(outline, top)]."""
    from PIL import Image, ImageDraw
    w, h = int((MX1 - MX0) / res), int((MZ1 - MZ0) / res); im = Image.new("F", (w, h), 0.0); d = ImageDraw.Draw(im)
    for o, y in sorted(shapes, key=lambda q: q[1]): d.polygon([((p[0] - MX0) / res, (p[1] - MZ0) / res) for p in o], fill=float(y))
    return np.asarray(im)


def shapes_of(boxes, hulls):
    from scipy.spatial import ConvexHull
    out = []
    for x, y, z, hx, hy, hz, yaw in boxes:
        c, s = math.cos(yaw), math.sin(yaw); out.append(([(x + a * hx * c + b * hz * s, z - a * hx * s + b * hz * c) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], y + hy))
    for h in hulls:
        p = h[:, [0, 2]]; top = h[:, 1].max()
        try:
            q = p[ConvexHull(p).vertices]; cen = q.mean(0); lo = h[:, 1].min()
            # sloping solids: step the outline in towards the high points
            for t in (0.25, 0.6, 1.0):
                y = lo + (top - lo) * t; sel = h[h[:, 1] >= y - 1e-3]
                m = p[np.argsort(-h[:, 1])[: max(3, len(sel))]]; hi = m.mean(0) if len(sel) < 3 else sel[:, [0, 2]].mean(0)
                w = 1.0 if t < 0.3 else None
                if len(sel) >= 3 and np.ptp(sel[:, [0, 2]], axis=0).min() > 0.3: out.append((sel[ConvexHull(sel[:, [0, 2]]).vertices][:, [0, 2]], y))
                elif t < 1.0: out.append((hi + (q - hi) * (1 - t * 0.75), y))
        except Exception: pass
    return out


def maps(H):
    """Sun map: height below which a point is in shade. Sky map: how open the sky is at the ground, and how fast that changes with height."""
    from scipy.ndimage import map_coordinates, uniform_filter, gaussian_filter, maximum_filter
    h, w = H.shape; az = math.atan2(SUN[2], SUN[0]); te = SUN[1] / math.hypot(SUN[0], SUN[2]); n = int(math.hypot(h, w)) + 2; c, s = math.cos(az), math.sin(az)
    i, j = np.mgrid[0:n, 0:n].astype(np.float32) - n / 2             # j runs towards the sun
    R = map_coordinates(H, [h / 2 + j * s + i * c, w / 2 + j * c - i * s], order=0, mode="constant", cval=0.0, prefilter=False)
    S = np.full_like(R, -50.0); acc = np.full(n, -50.0, np.float32)
    for q in range(n - 1, -1, -1):
        S[:, q] = acc; acc = np.maximum(acc, R[:, q]) - RES * te
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); dx, dy = x - w / 2, y - h / 2
    Sh = map_coordinates(S, [n / 2 + (dy * c - dx * s), n / 2 + (dx * c + dy * s)], order=1, mode="constant", cval=-50.0, prefilter=False)
    sm = np.maximum(Sh, -20.0)
    # sky openness
    lowres = H[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3)); lh, lw = lowres.shape; yy, xx = np.mgrid[0:lh, 0:lw]
    def openness(y0):
        t = np.zeros((lh, lw), np.float32)
        for a in np.arange(12) * math.pi / 6:
            m = np.zeros((lh, lw), np.float32)
            for dist in (1, 2, 3, 5, 8, 13, 22, 40):
                sx, sy = np.clip(xx + int(round(math.cos(a) * dist)), 0, lw - 1), np.clip(yy + int(round(math.sin(a) * dist)), 0, lh - 1); m = np.maximum(m, (lowres[sy, sx] - y0) / (dist * RES * 4))
            t += 1 / np.sqrt(1 + np.maximum(m, 0) ** 2) ** 2 if False else 1 - np.maximum(m, 0) / np.sqrt(1 + np.maximum(m, 0) ** 2)
        return t / 12
    inside = lowres > 3.0
    o0, o1, o2 = openness(1.5), openness(25.0), openness(70.0)
    # at the foot of a wall the texel is half building: borrow the value of the open ground next to it
    def spread(o, y0):
        ok = (lowres < y0 + 2).astype(np.float32); return np.where(ok > 0, o, uniform_filter(o * ok, 5) / np.maximum(uniform_filter(ok, 5), 1e-3))
    sky = np.stack([gaussian_filter(spread(o, q), 0.8) for o, q in ((o0, 1.5), (o1, 25.0), (o2, 70.0))], -1)
    return sm, np.clip(sky, 0, 1)


def main():
    global plan
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="blocks,ground,maps,far,net"); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--chunks", default=""); a = ap.parse_args(); do = a.only.split(",")
    os.makedirs(TMP, exist_ok=True); t0 = time.time(); plan = PL.Plan(); from shapely.ops import unary_union
    plan.shore = unary_union([PL.A_LAND.boundary, PL.DOWN.boundary])
    ramps = unary_union([ramp_foot(b) for b in plan.bridges]); plan.quay = [g for p in plan.rest for q in [p.difference(ramps)] for g in getattr(q, "geoms", [q]) if g.area > 6]
    PL.export(plan, os.path.join(ROOT, "data/city.json")); print("plan", round(time.time() - t0, 1)); ctx = mp.get_context("fork")
    if "blocks" in do:
        cs = sorted({cid(b.frame[0], b.frame[1]) for b in plan.blocks}); kinds, tot = {}, np.zeros(5)
        if a.chunks: cs = [tuple(map(int, q.split(":"))) for q in a.chunks.split(",")]
        with ctx.Pool(a.jobs) as pool:
            for c, kn, st in pool.imap_unordered(do_chunk, cs, 4): kinds.update(kn); tot += st or 0
        if not a.chunks: json.dump(kinds, open(f"{TMP}/kinds.json", "w"))
        print(f"blocks {time.time() - t0:.1f}s  {len(cs)} chunks  far {tot[0]:.0f} mid {tot[1]:.0f} tris  boxes {tot[2]:.0f} hulls {tot[3]:.0f} props {tot[4]:.0f}")
    if "ground" in do:
        kinds = json.load(open(f"{TMP}/kinds.json")); cell = lambda x, z: (math.floor((x + 90) / (2 * CW)), math.floor((z + 110) / (2 * CD)))
        cs = sorted({cell(b.frame[0], b.frame[1]) for b in plan.blocks} | {cell(*q["p"]) for q in plan.nodes.values()} | {cell(p.x, p.y) for q in plan.quay for p in [q.representative_point()]} | {cell(x, z) for q in plan.quay for x, z in q.exterior.coords})
        with ctx.Pool(a.jobs) as pool: rs = [q for q in pool.imap_unordered(do_ground, [(c, kinds) for c in cs]) if q]
        print(f"ground {time.time() - t0:.1f}s  {len(rs)} tiles  {sum(q[1] for q in rs)} tris  props {sum(q[2] for q in rs)}")
    if "maps" in do or "far" in do:
        shapes, fars = [], []
        for f in sorted(glob.glob(f"{TMP}/chunk_*.pkl")) + sorted(glob.glob(f"{TMP}/site_*.pkl")):
            d = pickle.load(open(f, "rb")); shapes += shapes_of(d["boxes"], d["hulls"]); fars.append((os.path.basename(f)[:-4], d["far"], d.get("shade")))
    if "maps" in do:
        for _, _, sh in fars: shapes += sh or []
        H = raster(shapes); sm, sky = maps(H); np.savez_compressed(f"{TMP}/height.npz", H=H.astype(np.float16))
        from PIL import Image
        half = lambda q: q[: q.shape[0] // 2 * 2, : q.shape[1] // 2 * 2].reshape(q.shape[0] // 2, 2, q.shape[1] // 2, 2)
        s2 = half(sm).min((1, 3)) * 0.35 + half(sm).mean((1, 3)) * 0.65; s2.astype("<f2").tofile(f"{TMP}/sun.raw"); Image.fromarray((sky * 255 + .5).astype(np.uint8)).save(f"{ROOT}/assets/city/maps/sky.png") if os.path.isdir(f"{ROOT}/assets/city/maps") else (os.makedirs(f"{ROOT}/assets/city/maps"), Image.fromarray((sky * 255 + .5).astype(np.uint8)).save(f"{ROOT}/assets/city/maps/sky.png"))
        h8 = half(half(H.astype(np.float32)).max((1, 3))).max((1, 3)); h8.astype("<f2").tofile(f"{TMP}/height8.raw")
        json.dump(dict(x0=MX0, z0=MZ0, x1=MX0 + s2.shape[1] * 4, z1=MZ0 + s2.shape[0] * 4, sun_size=[s2.shape[1], s2.shape[0]], sky_size=[sky.shape[1], sky.shape[0]], height_size=[h8.shape[1], h8.shape[0]], height_cell=8.0, sun_dir=SUN.tolist()), open(f"{TMP}/maps.json", "w"))
        Image.fromarray(np.clip(s2 * 1.2 + 20, 0, 255).astype(np.uint8)).save(f"{TMP}/sun_preview.png"); print(f"maps {time.time() - t0:.1f}s", s2.shape, sky.shape, "tallest", H.max())
    if "far" in do: far_groups(fars); print(f"far {time.time() - t0:.1f}s")
    if "net" in do: network(); print(f"net {time.time() - t0:.1f}s")


def ramp_foot(b):
    """Ground covered by the low ends of a bridge deck."""
    from shapely.geometry import Polygon
    p, q = np.array(b["a"], float), np.array(b["b"], float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([-d[1], d[0]]) * b["w"] / 2; out = []
    for sg in (0, 1):
        t = next(i / 200 for i in range(201) if PL.deck_y(b, i / 200 if sg == 0 else 1 - i / 200) > 3.2); e = (p, p + d * L * t) if sg == 0 else (q - d * L * t, q); out.append(Polygon([e[0] + n, e[1] + n, e[1] - n, e[0] - n]))
    from shapely.ops import unary_union
    return unary_union(out)


def far_groups(fars):
    """One merged far mesh per 4 x 4 chunks. Every chunk or site has an id so the game can hide it when its detailed mesh is showing."""
    ids, groups = {}, {}
    for name, parts, _ in fars:
        if not parts: continue
        i = ids.setdefault(name, len(ids)); v = np.concatenate([p[1] for p in parts]); c = v[:, [0, 2]].mean(0); g = (math.floor((c[0] + 90) / (4 * CW)), math.floor((c[1] + 110) / (4 * CD))); org = np.array([(g[0] + .5) * 4 * CW - 90, 0, (g[1] + .5) * 4 * CD - 110])
        nv = np.cumsum([0] + [len(p[1]) for p in parts]); X = np.concatenate([p[5] for p in parts]).copy(); st = np.concatenate([np.full(len(p[1]), p[0]) for p in parts])
        X[:, 1] = i & 255; X[:, 3] = (i >> 8) | np.where(st == PLAIN, 128, 0)
        groups.setdefault(g, dict(o=org, s=[]))["s"].append(dict(vertex=v - org, normal=np.concatenate([p[2] for p in parts]), uv=np.concatenate([p[3] for p in parts]), color=np.concatenate([p[4] for p in parts]), custom0=X, index=np.concatenate([p[6] + o for p, o in zip(parts, nv)])[:, [0, 2, 1]]))
    for f in glob.glob(f"{TMP}/far_*.whm"): os.remove(f)
    for g, q in groups.items():
        n = np.cumsum([0] + [len(s["vertex"]) for s in q["s"]]); m = {k: np.concatenate([s[k] for s in q["s"]]) for k in ("vertex", "normal", "uv", "color", "custom0")}; m["index"] = np.concatenate([s["index"] + o for s, o in zip(q["s"], n)]); m["name"] = "far"; m["color"] = np.clip(m["color"], 0, 1)
        meshio.write(f"{TMP}/far_{g[0]}_{g[1]}.whm", [m], meta=dict(origin=q["o"].tolist(), id=list(g)))
    json.dump(ids, open(f"{TMP}/far_ids.json", "w")); print("far groups", len(groups), "ids", len(ids), "tris", sum(len(s["index"]) for q in groups.values() for s in q["s"]))


def network():
    """Road graph for traffic and the map."""
    names = sorted({r.name for r in plan.roads}); ni = {n: i for i, n in enumerate(names)}; nodes = list(plan.nodes); idx = {n: i for i, n in enumerate(nodes)}; types = list(PL.ROADS)
    sig = set()
    for n, q in plan.nodes.items():
        if len(q["roads"]) >= 3 and any(PL.ROADS[r.type]["total"] >= 27 for r in q["roads"]): sig.add(n)
    br = []
    for b in plan.bridges:
        for e in ("na", "nb"):
            if b[e] not in idx: idx[b[e]] = len(nodes); nodes.append(b[e]); plan.nodes[b[e]] = dict(p=b["a" if e == "na" else "b"], roads=[])
        br.append(dict(id=b["id"], na=idx[b["na"]], nb=idx[b["nb"]], w=b["w"]))
    out = dict(types=[dict(name=t, **{k: v for k, v in PL.ROADS[t].items()}, half=PL.ROADS[t]["total"] / 2 - PL.ROADS[t]["walk"]) for t in types], names=names,
               nodes=[[round(float(v), 2) for v in plan.nodes[n]["p"]] + [int(n in sig)] for n in nodes],
               roads=[[idx[r.na], idx[r.nb], types.index(r.type), ni[r.name], round(float(r.cut[0]), 2), round(float(r.cut[1]), 2)] for r in plan.roads if r.na != r.nb], bridges=br, rail=[[round(float(v), 2) for v in p] for p in plan.rail()])
    json.dump(out, open(f"{ROOT}/data/network.json", "w"), separators=(",", ":"))


if __name__ == "__main__": main()
