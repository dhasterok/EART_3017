"""
spherical_harmonics_basis.py
-----------------------------
Small illustrative figure for the "Spherical Harmonics" ntextbox in
course_notes/gravity/gravity.tex: the first few real spherical harmonics,
shown individually on an orthographic (globe) projection, so students see
how progressively higher degree and order build up progressively finer
spatial detail on a sphere -- directly analogous to progressively
higher-frequency terms in a Fourier series.

Shows:
    (l, m) = (0, 0)  -- constant: the "DC term" / monopole.
    (l, m) = (1, 0)  -- one cycle in latitude, none in longitude: the
                        axial (zonal) dipole term.
    (l, m) = (1, 1)  -- one cycle in longitude, none in latitude: the
                        equatorial (sectoral) dipole term.
    (l, m) = (2, 0)  -- two cycles in latitude: the zonal term
                        responsible for Earth's oblateness (J2).

Usage
-----
    python -m src.physics.gravity.spherical_harmonics_basis
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cmcrameri.cm as cmc

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.figure_utils import figutils  # noqa: E402

FIGDIR = _ROOT / "course_notes" / "gravity" / "figures"

TERMS = [(0, 0), (1, 0), (1, 1), (2, 0)]
DISPLAY_LMAX = 90          # finer display grid regardless of the term's own degree
CENTRAL_LON = 20.0
CENTRAL_LAT = 20.0


def harmonic_grid(l, m):
    import pyshtools as pysh

    c = pysh.SHCoeffs.from_zeros(lmax=max(l, 1))
    c.set_coeffs(1.0, l, m)
    grid = c.expand(grid="DH2", lmax=DISPLAY_LMAX)
    return grid.lats(), grid.lons(), grid.data


def main():
    fu = figutils(FIGDIR)
    proj = ccrs.Orthographic(central_longitude=CENTRAL_LON,
                              central_latitude=CENTRAL_LAT)
    fig, axes = plt.subplots(
        1, len(TERMS), figsize=(11, 3.0), subplot_kw={"projection": proj}
    )

    for ax, (l, m) in zip(axes, TERMS):
        lats, lons, data = harmonic_grid(l, m)
        vmax = np.max(np.abs(data))
        ax.set_global()
        ax.pcolormesh(
            lons, lats, data, cmap=cmc.vik, vmin=-vmax, vmax=vmax,
            shading="gouraud", transform=ccrs.PlateCarree(), rasterized=True,
        )
        ax.set_title(rf"$l={l},\ m={m}$")

    fig.tight_layout()
    fu.savefig(fig, "spherical_harmonics_basis")
    plt.close(fig)
    print(f"Wrote figure to {FIGDIR}")


if __name__ == "__main__":
    main()
