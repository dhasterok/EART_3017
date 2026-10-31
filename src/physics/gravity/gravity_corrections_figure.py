"""
gravity_corrections_figure.py
------------------------------
Five-panel figure illustrating the sequence of gravity corrections, for
course_notes/gravity/gravity.tex (Fig. gcorr).  Each panel shows a gravity
profile above the cross section that produces it; the sixth slot of the
2 x 3 layout holds a density key.

Model (2-D, Talwani polygons; x in km, z in km positive down):
    * a two-layer crust over mantle: upper crust RHO_UC from the surface to
      Z_CONRAD, lower crust RHO_LC from Z_CONRAD to the Moho at Z_MOHO, and
      mantle RHO_M.  The average density of this crust is about 2810 kg m^-3:
      2670 kg m^-3, the conventional Bouguer reduction density, is the
      density of the upper crust that forms topography, not the average
      density of the crust;
    * a triangular mountain range of upper crust, height H0 and half-width
      A, compensated by an Airy root of lower crust displacing mantle.  Its
      depth is proportional to the local topography,
      r(x) = h(x) RHO_UC / (RHO_M - RHO_LC), so every column is compensated;
    * a small body of density RHO_B in the upper crust beneath the western
      flank, part of which lies above the datum (inside the mountain).

Stations lie on the topographic surface.  The profile runs north (x > 0)
from latitude LAT0, so normal gravity varies along it.

Panels:
    (a) observed gravity, g_obs, with the true densities;
    (b) g_obs - g_lambda: normal gravity (the reference ellipsoid, i.e. a
        flat, layered crust over mantle with no lateral variations)
        removed.  What is left is the elevation effect plus the anomalous
        masses: topography (+RHO_UC relative to air), root
        (RHO_LC - RHO_M) and body (RHO_B - RHO_UC);
    (c) free-air anomaly: the elevation effect (0.3086 h) removed;
    (d) complete Bouguer anomaly: the attraction of the topography above
        the datum (reduction density RHO_UC) removed, leaving the root and
        the body, including the part of the body above the datum, whose
        density still differs from the reduction density;
    (e) isostatic anomaly: the root removed, leaving only the body.

Usage
-----
    python -m src.physics.gravity.gravity_corrections_figure
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Polygon
from matplotlib.lines import Line2D

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.physics.gravity.talwani_model import compute_gz  # noqa: E402
from src.utils.figure_utils import figutils               # noqa: E402

FIGDIR = _ROOT / "course_notes" / "gravity" / "figures"

# ---------------------------------------------------------------- model --
RHO_UC, RHO_LC, RHO_M, RHO_B = 2670.0, 3000.0, 3300.0, 2800.0   # kg m^-3
Z_CONRAD = 20.0        # km, base of the upper crust below the datum
Z_MOHO = 35.0          # km, crustal thickness below the datum
H0, A = 4.0, 60.0      # km, mountain height and half-width
R0 = H0 * RHO_UC / (RHO_M - RHO_LC)             # km, Airy root depth
BODY_X = (-30.0, -20.0)                         # km
BODY_Z = (-1.0, 6.0)                            # km (top above the datum)
LAT0 = 45.0            # degrees, latitude at x = 0
FA_GRAD = 0.3086       # mGal m^-1
XMIN, XMAX = -150.0, 150.0
Z_BOTTOM = Z_MOHO + R0 + 8.0   # km, base of the drawn section
TOPO_EXAG = 5.0        # vertical exaggeration above the datum (drawing only)

TOPO = [(-A, 0.0), (0.0, -H0), (A, 0.0)]
ROOT = [(-A, Z_MOHO), (A, Z_MOHO), (0.0, Z_MOHO + R0)]
BODY = [(BODY_X[0], BODY_Z[0]), (BODY_X[1], BODY_Z[0]),
        (BODY_X[1], BODY_Z[1]), (BODY_X[0], BODY_Z[1])]

# colors
C_UC, C_LC, C_M, C_B = "#eadcbf", "#cfb48e", "#b07f66", "#6f6f6f"
C_POS, C_NEG = "#e3a27a", "#8fb3d9"


def _positive_area(verts):
    """Order vertices so the signed (shoelace) area in (x, z) is positive,
    which is the orientation compute_gz expects for gz > 0 when rho > 0."""
    v = np.asarray(verts, dtype=float)
    area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1)
                        - np.roll(v[:, 0], -1) * v[:, 1])
    return [tuple(p) for p in (v if area > 0 else v[::-1])]


def topography(x):
    return H0 * np.clip(1.0 - np.abs(x) / A, 0.0, None)


def normal_gravity(lat_deg):
    """WGS84 Somigliana normal gravity (mGal), as in the gravity chapter."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    return 978032.67714 * (1 + 0.00193185138639 * s2) / np.sqrt(
        1 - 0.00669437999013 * s2)


def compute_profiles(x):
    h = topography(x)
    z_obs = -(h + 0.001)          # stations 1 m above the ground surface

    # Laterally uniform layers are part of normal gravity; only lateral
    # contrasts relative to the layered reference Earth produce anomalies.
    g_topo = compute_gz(x, _positive_area(TOPO), RHO_UC, z_obs)
    g_root = compute_gz(x, _positive_area(ROOT), RHO_LC - RHO_M, z_obs)
    g_body = compute_gz(x, _positive_area(BODY), RHO_B - RHO_UC, z_obs)

    elevation = -FA_GRAD * h * 1000.0           # h in m
    g_lambda = normal_gravity(LAT0 + x / 111.2)

    g_obs = g_lambda + elevation + g_topo + g_root + g_body
    obs_minus_normal = g_obs - g_lambda
    free_air = obs_minus_normal - elevation
    bouguer = free_air - g_topo
    isostatic = bouguer - g_root
    return g_obs, obs_minus_normal, free_air, bouguer, isostatic


# ------------------------------------------------------------- drawing --
def _exag_scale(ax):
    fwd = lambda z: np.where(z < 0, z * TOPO_EXAG, z)
    inv = lambda y: np.where(y < 0, y / TOPO_EXAG, y)
    ax.set_yscale("function", functions=(fwd, inv))


def _poly(ax, verts, **kw):
    ax.add_patch(Polygon(verts, closed=True, **kw))


def _label(ax, x, z, text, **kw):
    ax.text(x, z, text, ha="center", va="center", fontsize=6.5, **kw)


def draw_section(ax, stage):
    _exag_scale(ax)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(Z_BOTTOM, -H0 - 0.8)

    outline = dict(fill=False, ec="0.55", lw=0.7, ls="--")
    edge = dict(ec="k", lw=0.5)
    surface = [(XMIN, 0.0), (-A, 0.0), (0.0, -H0), (A, 0.0), (XMAX, 0.0)]
    conrad = [(XMAX, Z_CONRAD), (XMIN, Z_CONRAD)]
    moho = [(XMAX, Z_MOHO), (A, Z_MOHO), (0.0, Z_MOHO + R0),
            (-A, Z_MOHO), (XMIN, Z_MOHO)]

    if stage == "a":
        _poly(ax, surface + conrad, fc=C_UC, **edge)
        _poly(ax, conrad[::-1] + moho, fc=C_LC, **edge)
        _poly(ax, moho[::-1] + [(XMAX, Z_BOTTOM), (XMIN, Z_BOTTOM)],
              fc=C_M, **edge)
        _poly(ax, BODY, fc=C_B, **edge)
        return

    # Reference: flat datum, Conrad and Moho of the layered theoretical Earth
    ax.axhline(0.0, color="k", lw=0.6)
    ax.axhline(Z_CONRAD, color="0.55", lw=0.6, ls="--")
    ax.axhline(Z_MOHO, color="0.55", lw=0.6, ls="--")

    if stage in ("b", "c"):
        _poly(ax, TOPO, fc=C_POS, **edge)
        _label(ax, 32, -2.6, rf"$+{RHO_UC:.0f}$")
    else:
        _poly(ax, TOPO, **outline)

    if stage in ("b", "c", "d"):
        _poly(ax, ROOT, fc=C_NEG, **edge)
        _label(ax, 0, Z_MOHO + 0.4 * R0, rf"${RHO_LC - RHO_M:.0f}$")
    else:
        _poly(ax, ROOT, **outline)

    _poly(ax, BODY, fc=C_POS, **edge)
    _label(ax, BODY_X[0] - 22, 10, rf"$+{RHO_B - RHO_UC:.0f}$")


def draw_key(ax):
    ax.axis("off")
    true_d = [Patch(fc=C_UC, ec="k", lw=0.5, label=rf"upper crust, {RHO_UC:.0f}"),
              Patch(fc=C_LC, ec="k", lw=0.5, label=rf"lower crust, {RHO_LC:.0f}"),
              Patch(fc=C_M, ec="k", lw=0.5, label=rf"mantle, {RHO_M:.0f}"),
              Patch(fc=C_B, ec="k", lw=0.5, label=rf"body, {RHO_B:.0f}")]
    contrasts = [Patch(fc=C_POS, ec="k", lw=0.5, label="positive contrast"),
                 Patch(fc=C_NEG, ec="k", lw=0.5, label="negative contrast"),
                 Line2D([], [], color="0.55", lw=0.7, ls="--",
                        label="removed / reference")]
    l1 = ax.legend(handles=true_d, loc="upper left", frameon=False,
                   title=r"Densities (kg m$^{-3}$), panel (a)",
                   title_fontsize=7, fontsize=7, alignment="left")
    ax.add_artist(l1)
    ax.legend(handles=contrasts, loc="lower left", frameon=False,
              title="Contrasts, panels (b)–(e)", title_fontsize=7,
              fontsize=7, alignment="left")


def main():
    plt.rcParams.update({"font.size": 7.5})
    fu = figutils(FIGDIR)
    x = np.linspace(XMIN, XMAX, 601)
    profiles = compute_profiles(x)
    profiles = (profiles[0] - 980000.0,) + profiles[1:]

    stages = ["a", "b", "c", "d", "e"]
    titles = [r"(a) Observed gravity, $g_{\mathrm{obs}} - 980\,000$",
              r"(b) Normal gravity removed, $g_{\mathrm{obs}} - g_\lambda$",
              r"(c) Free-air anomaly, $\Delta g_{\mathrm{FA}}$",
              r"(d) Complete Bouguer anomaly, $\Delta g_{\mathrm{CB}}$",
              r"(e) Isostatic anomaly, $\Delta g_{\mathrm{I}}$"]
    slots = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]   # (row, col)
    bottom_of_column = {"d", "e"}

    fig = plt.figure(figsize=(6.5, 7.6))
    gs = GridSpec(9, 2, figure=fig, hspace=0.0, wspace=0.32,
                  height_ratios=[1.0, 1.1, 0.62] * 3,
                  left=0.09, right=0.98, top=0.97, bottom=0.07)

    for i, stage in enumerate(stages):
        r, c = slots[i]
        axg = fig.add_subplot(gs[3 * r, c])
        axs = fig.add_subplot(gs[3 * r + 1, c], sharex=axg)

        axg.plot(x, profiles[i], color="k", lw=1.1)
        lo, hi = profiles[i].min(), profiles[i].max()
        span = hi - lo
        axg.set_ylim(lo - 0.1 * span, hi + 0.15 * span)
        axg.set_xlim(XMIN, XMAX)
        axg.set_ylabel("mGal")
        axg.tick_params(labelbottom=False)
        axg.set_title(titles[i], loc="left", fontsize=7.5, pad=3)
        if stage != "a":
            axg.axhline(0.0, color="0.75", lw=0.5, zorder=0)

        draw_section(axs, stage)
        axs.set_yticks([0, Z_CONRAD, Z_MOHO])
        axs.set_yticklabels(["0", f"{Z_CONRAD:.0f}", f"{Z_MOHO:.0f}"])
        axs.set_ylabel("km")
        if stage in bottom_of_column:
            axs.set_xlabel(r"Distance (km), south $\rightarrow$ north")
        else:
            axs.tick_params(labelbottom=False)

    draw_key(fig.add_subplot(gs[6:8, 1]))

    fu.savefig(fig, "gravity_corrections_talwani")
    plt.close(fig)

    names = ["g_obs-980000", "g_obs-g_lambda", "free-air", "Bouguer", "isostatic"]
    for n, p in zip(names, profiles):
        print(f"{n:15s} min {p.min():9.1f}  max {p.max():9.1f}")
    avg = (Z_CONRAD * RHO_UC + (Z_MOHO - Z_CONRAD) * RHO_LC) / Z_MOHO
    print(f"Airy root depth R0 = {R0:.1f} km; mean crustal density {avg:.0f}")


if __name__ == "__main__":
    main()
