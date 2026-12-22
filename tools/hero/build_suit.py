"""Build one suit: python tools/hero/build_suit.py <id> [--size 2048]. Writes assets/hero/suits/<id>*."""
import argparse, importlib, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from common import meshio as mio
import build_hero as bh, garment as gm, paint as pt, parts as pa, sdfkit as sk
from textures import import_file

OUT = os.path.join(ROOT, "assets/hero/suits")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("id"); ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--no-godot", action="store_true"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(bh.TMP, exist_ok=True)
    t = time.time()
    S = importlib.import_module("suits." + a.id)
    B = gm.Body()
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    L = gm.Layer(B, a.size, **getattr(S, "LAYER", {}))
    solids = S.build(B, L)
    tr = pa.merge(solids)
    t1 = time.time()
    p = S.paint(L)
    ao = np.clip(L.ao(extra=solids), 0, 1) ** 1.2
    nm = pt.normal_from_height(p.height, L.mu, L.mv)
    cav = np.clip(1 + (p.height - __import__("scipy.ndimage").ndimage.gaussian_filter(p.height, a.size / 340)) * 0.22, 0.6, 1.1)
    base = f"{OUT}/{a.id}"
    fill = L.r.fill
    pt.save_rgb(base + "_albedo.png", fill(np.clip(p.col * cav[..., None], 0, 1)), fill(p.glow))
    pt.save_rgb(base + "_normal.png", fill(nm) * 0.5 + 0.5)
    pt.save_rgb(base + "_orm.png", np.stack([fill(ao), fill(np.clip(p.rough, 0.05, 1)), fill(p.metal)], -1))
    import_file(base + "_albedo.png"); import_file(base + "_normal.png", normal=True); import_file(base + "_orm.png", hq=False)
    M = S.mesh(B, L)
    skw = gm_weights(B, tr["v"], getattr(S, "BIND", None))
    surf = [bh.surface("fabric", M, M["w"]), bh.trim_surface("trim", tr, skw, "res://assets/hero/trim.tres")]
    mio.write(f"{bh.TMP}/{a.id}.whm", surf, lods=True)
    meta = {"id": a.id, "hair": getattr(S, "HAIR", "curls"), "cloth": [], "extra": getattr(S, "EXTRA", {})}
    for i, c in enumerate(getattr(S, "CLOTH", [])):
        c = dict(c)
        c["attach"] = mio.to_godot(np.array(c["attach"], float)).round(4).tolist()
        paint = getattr(S, c.pop("paint", "cape"))
        out, lin = paint()
        for img, n in ((out, "cape"), (lin, "lining")):
            f = f"{base}_{n}{i or ''}.png"; pt.save_rgb(f, np.clip(img[..., :3], 0, 1), img[..., 3] if img.shape[-1] == 4 else None); import_file(f, hq=False)
        meta["cloth"].append(c)
    json.dump(meta, open(base + ".json", "w"), indent=1)
    print(f"{a.id}: fabric {len(M['f'])} tris, trim {len(tr['f'])} tris; solids {t1 - t:.0f}s, paint {time.time() - t1:.0f}s")
    if not a.no_godot:
        subprocess.run(["godot", "--headless", "--path", ROOT, "--script", "tools/godot/build_mesh.gd", "--", f"{bh.TMP}/{a.id}.whm",
                        f"res://assets/hero/suits/{a.id}.res"], check=True, stdout=subprocess.DEVNULL)


def gm_weights(B, v, bind):
    """Solids follow the body underneath, without fingers dragging sleeves about."""
    w = B.skin(v)
    for s in "lr":
        hand = B.bi["hand_" + s]
        for i, n in enumerate(B.h.bones):
            if n.endswith("_" + s) and n[:5] in ("thumb", "index", "middl", "ring_", "pinky"):
                w[:, hand] += w[:, i]; w[:, i] = 0
    if bind:
        w = bind(B, v, w)
    return w


if __name__ == "__main__":
    main()
