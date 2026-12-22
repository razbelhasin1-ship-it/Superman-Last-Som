"""Small shared textures: cloth weave tile. Also writes Godot import settings for generated images."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paint as pt
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

HEAD = '[remap]\n\nimporter="%s"\ntype="%s"\n\n[params]\n\n'


def import_file(path, normal=False, hq=True, mip=True, repeat=False, mode=2, limit=0):
    """Pin import settings so headless imports match the editor. Leaves an up-to-date file alone."""
    p = path + ".import"
    want = {"compress/mode": mode, "compress/high_quality": hq, "compress/lossy_quality": 0.8, "compress/normal_map": 1 if normal else 2,
            "mipmaps/generate": mip, "process/size_limit": limit, "detect_3d/compress_to": 0}
    body = "".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}\n" for k, v in want.items())
    if os.path.exists(p):
        s = open(p).read()
        if all(l in s for l in body.strip().split("\n")):
            return
        os.remove(p)
    open(p, "w").write(HEAD % ("texture", "CompressedTexture2D") + body)


def weave(size=256, n=16):
    y, x = np.mgrid[0:size, 0:size] / size * n
    over = (np.floor(x) + np.floor(y)) % 2
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    h = np.where(over > 0, np.cos(fy * np.pi) * (0.75 + 0.25 * np.cos(fx * np.pi * 2)), np.cos(fx * np.pi) * (0.75 + 0.25 * np.cos(fy * np.pi * 2)))
    h = ndi.gaussian_filter(h, 1.0, mode="wrap")
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 2.2; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 2.2
    m = np.stack([-dx, dy, np.ones_like(h)], -1); m /= np.linalg.norm(m, axis=-1, keepdims=True)
    return m * 0.5 + 0.5


if __name__ == "__main__":
    o = ROOT + "/assets/hero/"
    pt.save_rgb(o + "weave_normal.png", weave())
    import_file(o + "weave_normal.png", normal=True)
    for f in ("head_albedo", "hand_albedo"): import_file(o + f + ".png")
    for f in ("head_normal", "hand_normal"): import_file(o + f + ".png", normal=True)
