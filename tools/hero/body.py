"""The hero's original body and face: a fixed recipe of CC0 morph targets plus hand-made shaping."""
import numpy as np
import mh

HEIGHT = 1.88


def both(b, name, w):
    """Apply an l-/r- pair of targets. name like 'cheek/%s-cheek-bones-incr'."""
    b.target(name % "l", w)
    b.target(name % "r", w)


def build():
    b = mh.Base()
    race = {"african": 0.44, "caucasian": 0.36, "asian": 0.20}
    for r, w in race.items():
        b.target(f"macrodetails/{r}-male-young", w * 0.90)
        b.target(f"macrodetails/{r}-male-old", w * 0.10)
    mus = {"maxmuscle-averageweight": 0.62, "averagemuscle-averageweight": 0.26, "maxmuscle-minweight": 0.12}
    for m, w in mus.items():
        b.target(f"macrodetails/universal-male-young-{m}", w)
        b.target(f"macrodetails/proportions/male-young-{m}-idealproportions", w * 0.85)
    # Long-limbed, athletic: V taper without bulk.
    b.target("torso/torso-vshape-incr", 0.55)
    b.target("torso/torso-muscle-pectoral-incr", 0.25)
    b.target("torso/torso-muscle-dorsi-incr", 0.35)
    b.target("neck/neck-scale-horiz-incr", 0.25)
    both(b, "armslegs/%s-upperarm-shoulder-muscle-incr", 0.45)
    both(b, "armslegs/%s-lowerarm-muscle-incr", 0.3)
    b.target("armslegs/lowerlegs-height-incr", 0.35)
    b.target("armslegs/upperlegs-height-incr", 0.2)
    # Face: long oval, strong cheekbones, broad straight nose, full mouth, short chin.
    b.target("head/head-oval", 0.35)
    b.target("head/head-rectangular", 0.22)
    b.target("head/head-scale-horiz-decr", 0.18)
    b.target("head/head-fat-decr", 0.28)
    b.target("forehead/forehead-temple-decr", 0.25)
    b.target("forehead/forehead-scale-vert-incr", 0.15)
    both(b, "cheek/%s-cheek-bones-incr", 0.55)
    both(b, "cheek/%s-cheek-volume-decr", 0.25)
    b.target("chin/chin-bones-incr", 0.42)
    b.target("chin/chin-width-incr", 0.22)
    b.target("chin/chin-prominent-incr", 0.28)
    b.target("chin/chin-jaw-drop-decr", 0.2)
    b.target("nose/nose-width2-incr", 0.28)
    b.target("nose/nose-width3-incr", 0.22)
    b.target("nose/nose-greek-incr", 0.30)
    b.target("nose/nose-point-down", 0.15)
    b.target("nose/nose-scale-vert-incr", 0.15)
    b.target("nose/nose-volume-decr", 0.15)
    b.target("mouth/mouth-scale-horiz-incr", 0.42)
    b.target("mouth/mouth-upperlip-volume-incr", 0.25)
    b.target("mouth/mouth-angles-up", 0.18)
    b.target("mouth/mouth-lowerlip-volume-incr", 0.35)
    b.target("eyebrows/eyebrows-trans-down", 0.10)
    b.target("eyebrows/eyebrows-trans-forward", 0.18)
    b.target("eyebrows/eyebrows-angle-down", 0.05)
    both(b, "eyes/%s-eye-scale-incr", 0.10)
    both(b, "eyes/%s-eye-height2-incr", 0.30)
    both(b, "eyes/%s-eye-height3-incr", 0.15)
    both(b, "eyes/%s-eye-bag-decr", 0.3)
    both(b, "eyes/%s-eye-eyefold-up", 0.10)
    body = b.group_verts("body")
    y = b.v[body, 1]
    scale = HEIGHT / (y.max() - y.min())
    ground = y.min() * scale
    return b, scale, ground


def coords(b, scale, ground):
    return mh.to_blender(b.v, scale, ground)
