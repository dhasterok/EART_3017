"""
GP3A color system.  One import gives every video the same palette machinery:

    from lecture_base import *          # exports P, and the helpers below
    C_G   = P.ink[0]                    # a role is just a name for a palette slot

Choose the palette without editing any file:

    PALETTE=kingfisher manim -ql week_5_gravity/v16_buried_sphere.py BuriedSphere
    PALETTE=wheatfield ...              # roller | kingfisher | iceland | wheatfield

What the attributes are
-----------------------
    P.c[0..5]     the six palette colors, exactly as chosen (use for FILLS)
    P.ink[0..5]   same hue, lightened only as far as needed to read on the
                  background (>= 4.5:1) -- use for TEXT, EQUATIONS and LINES
    P.a[0], P.a[1]  the two high-contrast accents (emphasis only)
    P.bg, P.text, P.dim, P.emph   near-black / default text+axes / de-emphasized
                  graphics / white (lines we have not yet given a role)
    P.div         red-white-blue diverging colormap (negative -> positive), 256 hex
    pseudocolor   magnitudes use viridis (see `heat_image`)
"""
import os
import numpy as np
from gp3a_palettes import PALETTES, NEUTRAL, on_dark, diverging, contrast


class Palette:
    def __init__(self, name):
        name = name.lower()
        if name not in PALETTES:
            raise ValueError(f"PALETTE={name!r}: use one of {list(PALETTES)}")
        p = PALETTES[name]
        self.name = name
        self.c = list(p["c"])
        self.a = list(p["accent"])
        self.ink = [on_dark(c, NEUTRAL["bg"], 4.5) for c in self.c]
        self.bg, self.text = NEUTRAL["bg"], NEUTRAL["text"]
        self.dim, self.emph = NEUTRAL["dim"], NEUTRAL["emph"]
        self.div = diverging()

    def __repr__(self):
        return f"Palette({self.name}: {self.c} accents {self.a})"


P = Palette(os.environ.get("PALETTE", "kingfisher"))


def heat_image(arr, vmin=None, vmax=None, cmap="viridis", height=3.0, origin_lower=True):
    """A 2-D array as a Manim ImageMobject (viridis by default, for magnitudes).
    Pass cmap='div' for the red-white-blue map (signed anomalies; set vmin=-vmax)."""
    from manim import ImageMobject
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap, Normalize
    cm = ListedColormap(P.div) if cmap == "div" else colormaps[cmap]
    a = np.asarray(arr, float)
    if origin_lower:
        a = a[::-1]
    vmin = a.min() if vmin is None else vmin
    vmax = a.max() if vmax is None else vmax
    rgba = (cm(Normalize(vmin, vmax, clip=True)(a)) * 255).astype(np.uint8)
    img = ImageMobject(rgba)
    img.set_resampling_algorithm(__import__("manim").RESAMPLING_ALGORITHMS["nearest"])
    img.set_height(height)
    return img
