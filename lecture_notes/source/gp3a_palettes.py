"""GP3A palettes. Six palette colors + two high-contrast accents per option;
neutrals are shared by all options."""
import numpy as np

NEUTRAL = dict(bg="#0F0F0F", text="#D3D3D3", dim="#A7A9AC", emph="#FFFFFF")

PALETTES = {
    "roller":     dict(c=["#5F1016", "#98384F", "#AB5695", "#355DAA", "#41A5DC", "#55B0A9"],
                       accent=["#FBB040", "#8DC63F"]),
    "kingfisher": dict(c=["#34489E", "#6E2C91", "#B4216A", "#ED645A", "#F09B20", "#DDBA89"],
                       accent=["#F9ED32", "#8DC63F"]),
    "iceland":    dict(c=["#1C627F", "#6291AF", "#A5BED0", "#BFB53C", "#6E7933", "#786651"],
                       accent=["#FBB040", "#D35FAC"]),
    "wheatfield": dict(c=["#CE6728", "#FEC553", "#F9DEA9", "#B6D6E9", "#76B0D0", "#3D83AF"],
                       accent=["#D35FAC", "#8DC63F"]),
}

# ---------- color math -------------------------------------------------------
def _rgb(h): return np.array([int(h[i:i+2], 16) / 255 for i in (1, 3, 5)])
def _hex(c): return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in np.clip(c, 0, 1))
def _lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def _gam(c): return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055)
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
def to_oklab(h): return _M2 @ np.cbrt(_M1 @ _lin(_rgb(h)))
def from_oklab(lab): return _hex(_gam(np.linalg.inv(_M1) @ (np.linalg.inv(_M2) @ lab) ** 3))
def lum(h): return float(_lin(_rgb(h)) @ [0.2126, 0.7152, 0.0722])
def contrast(a, b):
    la, lb = sorted([lum(a), lum(b)], reverse=True); return (la + 0.05) / (lb + 0.05)

def on_dark(h, bg=NEUTRAL["bg"], min_contrast=3.0):
    """Same hue/chroma, lightened in OKLab until it reads as a line/text on bg."""
    lab = to_oklab(h)
    while contrast(from_oklab(lab), bg) < min_contrast and lab[0] < 0.98:
        lab = lab.copy(); lab[0] += 0.01
    return from_oklab(lab)

# ---------- diverging colormap: red (negative) - white - blue (positive) -----
def diverging(n=256, neg="#c8574f", pos="#4d84c4", mid="#ffffff"):
    a, m, b = to_oklab(neg), to_oklab(mid), to_oklab(pos)
    t = np.linspace(-1, 1, n)
    out = [from_oklab(m + (b - m) * x) if x >= 0 else from_oklab(m + (a - m) * -x) for x in t]
    return out
