"""
icgem_gravity_maps.py
----------------------
Global gravity map from an ICGEM spherical-harmonic gravity-field model,
for the "Global Gravity Models and Spherical Harmonics" figure in
course_notes/gravity/gravity.tex.

Produces one global map from the WHU-CASM-UGM2025 model (Liu, Wang &
Jiang, 2026; data/gravity/ICGEM/WHU-CASM-UGM2025_2159.gfc):

    Lithospheric gravity anomaly -- the gravity disturbance after
    zeroing out the low-degree coefficients (degree < DEGREE_CUTOFF)
    responsible for the long-wavelength geoid undulations tied to deep
    mantle density structure. What remains is the degree band most
    associated with crust/lithosphere-scale mass contrasts: subduction
    zones, orogens, cratons, ocean ridges, and sedimentary basins.

A plain "total gravity" map is deliberately not produced here: at any
degree, total gravity is overwhelmingly the smooth, latitude-banded
field of a rotating oblate spheroid (the same Somigliana formula already
used for the latitude correction earlier in the chapter) -- the
lithospheric-scale signal is only a part-per-100,000 ripple on top of
it and is invisible on a linear total-gravity color scale.

Usage
-----
    python -m src.physics.gravity.icgem_gravity_maps
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cmcrameri.cm as cmc

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]          # repo root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.figure_utils import figutils  # noqa: E402

GFC_PATH = _ROOT / "data" / "gravity" / "ICGEM" / "WHU-CASM-UGM2025_2159.gfc"
FIGDIR = _ROOT / "course_notes" / "gravity" / "figures"

LMAX = 720              # upper truncation degree
DEGREE_CUTOFF = 20      # degrees below this are zeroed (geoid/mantle band)


def load_model(lmax=LMAX):
    """Load the ICGEM .gfc coefficients, truncated to `lmax`."""
    import pyshtools as pysh

    if not GFC_PATH.exists():
        raise FileNotFoundError(
            f"Gravity model not found at {GFC_PATH}. Expected the ICGEM "
            "WHU-CASM-UGM2025_2159.gfc file there."
        )
    return pysh.SHGravCoeffs.from_file(
        str(GFC_PATH), format="icgem", lmax=lmax, quiet=True
    )


def compute_lithospheric_anomaly(clm, lmax=LMAX, degree_cutoff=DEGREE_CUTOFF):
    """
    Zero out spherical harmonic degrees below `degree_cutoff` (the
    long-wavelength geoid/mantle band) and synthesize the gravity
    disturbance from what remains, in mGal, on a sphere at the model's
    reference radius.
    """
    filtered = clm.copy()
    filtered.coeffs[:, :degree_cutoff, :] = 0.0

    # No ellipsoid geometry or rotation here: those corrections (and the
    # centrifugal term in particular) are only reconciled against the
    # reference field when normal_gravity=True. With the low-degree,
    # near-reference content already zeroed out directly, evaluating on
    # a plain sphere is the correct, standard way to compute a
    # band-limited disturbance -- passing (a, f, omega) without
    # normal_gravity=True would leave the full, uncompensated
    # centrifugal term (~3400 mGal at the equator) in the result.
    grid = filtered.expand(lmax=lmax, normal_gravity=False)

    # grid.total is a vector *magnitude* (always >= 0) when
    # normal_gravity=False, which is the wrong quantity for a signed
    # anomaly -- use the radial component instead (grid.rad, positive
    # "upwards" in pyshtools' convention, hence the sign flip here to
    # match the usual geophysical convention of positive anomalies over
    # excess mass).
    lats = grid.rad.lats()
    lons = grid.rad.lons()
    anom_mgal = -grid.rad.data * 1e5     # m/s^2 -> mGal
    return lons, lats, anom_mgal


def plot_gravity_anomaly(lons, lats, anom_mgal, fu):
    fig = plt.figure(figsize=(8, 4.2))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    vmax = np.percentile(np.abs(anom_mgal), 98)
    ax.set_global()
    ax.coastlines(linewidth=0.4, color="0.2")
    mesh = ax.pcolormesh(
        lons, lats, anom_mgal, cmap=cmc.vik, vmin=-vmax, vmax=vmax,
        shading="auto", transform=ccrs.PlateCarree(), rasterized=True,
    )
    cb = plt.colorbar(mesh, ax=ax, orientation="horizontal",
                       pad=0.05, shrink=0.75, extend="both")
    cb.set_label("Gravity anomaly (mGal)")
    ax.set_title(f"Lithospheric gravity anomaly (degree {DEGREE_CUTOFF}–{LMAX})")
    fu.savefig(fig, "gravity_anomaly_global")
    plt.close(fig)


def main():
    fu = figutils(FIGDIR)
    clm = load_model(LMAX)
    lons, lats, anom_mgal = compute_lithospheric_anomaly(clm, LMAX, DEGREE_CUTOFF)
    plot_gravity_anomaly(lons, lats, anom_mgal, fu)
    print(f"Wrote figure to {FIGDIR}")


if __name__ == "__main__":
    main()
