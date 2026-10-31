"""
Figures for Chapter 12 (Electrostatics) of the Geophysics Course Notes.

Generates three PDF figures in ./figures:

  es_halfspace_current.pdf   (a) equipotentials and current lines for a
                             current dipole (A,B) on a uniform half-space;
                             (b) fraction of injected current flowing below
                             depth z, I(z)/I = 1 - (2/pi) arctan(2z/L).
  es_schlumberger_2layer.pdf two-layer Schlumberger apparent-resistivity
                             curves from the image series (Eq. 12.29, label eq:es-schlumberger-2layer).
  es_sp_dipole.pdf           self-potential profiles over a vertical
                             current dipole (geobattery model, Eq. 12.38, label eq:es-sp-dipole).

Every analytic expression here matches an equation in electrostatics.tex;
check_limits() verifies the asymptotes quoted in the text before plotting.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FIGDIR = Path(__file__).resolve().parent / "figures"
FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


# ----------------------------------------------------------------------
# Analytic building blocks
# ----------------------------------------------------------------------
def v_halfspace(x, z, xs, rho=1.0, I=1.0):
    """Potential of a surface point source at (xs, 0) on a half-space,
    evaluated in the vertical plane y = 0 (Eq. 12.18): V = I rho / (2 pi r)."""
    r = np.hypot(x - xs, z)
    return I * rho / (2 * np.pi * r)


def current_fraction_below(z_over_L):
    """Fraction of current crossing the midplane below depth z (Eq. 12.24)."""
    return 1.0 - (2.0 / np.pi) * np.arctan(2.0 * z_over_L)


def schlumberger_two_layer(L_over_h, k, nterms=4000):
    """rho_a / rho_1 for an ideal Schlumberger array (MN -> 0) over a
    two-layer earth (Eq. 12.29, label eq:es-schlumberger-2layer):
        rho_a/rho_1 = 1 + 2 sum_n k^n [1 + (2n h/L)^2]^(-3/2)
    """
    n = np.arange(1, nterms + 1)[:, None]
    u = 2.0 * n / np.atleast_1d(L_over_h)[None, :]      # 2 n h / L
    return 1.0 + 2.0 * np.sum(k**n * (1.0 + u**2) ** -1.5, axis=0)


def sp_vertical_dipole(x, z_top, z_bot, rhoI=1.0):
    """SP over a vertical current dipole with the current sink at z_top and
    source at z_bot, surface image included (Eq. 12.38)."""
    return rhoI / (2 * np.pi) * (1 / np.hypot(x, z_bot) - 1 / np.hypot(x, z_top))


def check_limits():
    # Two-layer asymptotes: L/h -> 0 gives rho_1; L/h -> inf gives rho_2,
    # i.e. (1 + k)/(1 - k) in units of rho_1.
    for k in (-0.8, -0.3, 0.3, 0.8):
        lo = schlumberger_two_layer(np.array([1e-3]), k)[0]
        hi = schlumberger_two_layer(np.array([1e4]), k, nterms=200000)[0]
        assert abs(lo - 1.0) < 1e-6, (k, lo)
        assert abs(hi - (1 + k) / (1 - k)) / ((1 + k) / (1 - k)) < 1e-2, (k, hi)
    # Half of the current flows below z = L/2.
    assert abs(current_fraction_below(0.5) - 0.5) < 1e-12
    # Numerically integrate J_x over the midplane below z0 and compare.
    L, z0 = 1.0, 0.3
    # J_x on the midplane is I L / (2 pi r^3); integrate over y analytically
    # (int dy (a^2+y^2)^(-3/2) = 2/a^2) and numerically over z.
    z = np.concatenate([np.linspace(z0, 10, 20001), np.logspace(1, 7, 20001)[1:]])
    a2 = L**2 / 4 + z**2
    frac_num = np.trapezoid(L / np.pi / a2, z)
    assert abs(frac_num - current_fraction_below(z0 / L)) < 1e-5, frac_num
    print("limit checks passed")


# ----------------------------------------------------------------------
# Figure 1: current dipole on a half-space
# ----------------------------------------------------------------------
def fig_halfspace():
    L = 1.0                                   # A at -L/2, B at +L/2
    x = np.linspace(-1.5, 1.5, 601)
    z = np.linspace(1e-3, 1.5, 301)
    X, Z = np.meshgrid(x, z)
    V = v_halfspace(X, Z, -L / 2) - v_halfspace(X, Z, +L / 2)
    # E = -grad V ; compute analytically for smooth streamlines
    def E_point(xs, s):
        r3 = np.hypot(X - xs, Z) ** 3
        return s * (X - xs) / (2 * np.pi * r3), s * Z / (2 * np.pi * r3)
    Exa, Eza = E_point(-L / 2, +1)
    Exb, Ezb = E_point(+L / 2, -1)
    Ex, Ez = Exa + Exb, Eza + Ezb

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6),
                                   gridspec_kw={"width_ratios": [2.3, 1]})
    lev = np.array([-2, -1, -0.5, -0.25, -0.12, 0, 0.12, 0.25, 0.5, 1, 2])
    ax1.contour(X, Z, V, levels=lev, colors="0.45", linewidths=0.6,
                linestyles="dashed")
    ang = np.linspace(0.08, np.pi - 0.08, 14)
    seeds = np.column_stack([-L / 2 + 0.03 * np.cos(ang), 0.03 * np.sin(ang)])
    ax1.streamplot(X, Z, Ex, Ez, start_points=seeds, color="C3",
                   linewidth=0.8, arrowsize=0.6, density=5,
                   broken_streamlines=False)
    ax1.axhline(L / 2, color="k", lw=0.5, ls=":")
    ax1.text(1.47, L / 2 - 0.03, r"$z=L/2$", ha="right", va="bottom")
    ax1.plot([-L / 2, L / 2], [0, 0], "kv", ms=6, clip_on=False)
    ax1.text(-L / 2, -0.06, "A (+I)", ha="center", va="bottom")
    ax1.text(L / 2, -0.06, r"B ($-I$)", ha="center", va="bottom")
    ax1.set_xlim(-1.5, 1.5); ax1.set_ylim(1.5, 0)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x/L$"); ax1.set_ylabel(r"$z/L$")
    ax1.set_title("(a)", loc="left")

    zz = np.linspace(0, 1.5, 300)
    ax2.plot(current_fraction_below(zz), zz, "C3")
    ax2.axhline(0.5, color="k", lw=0.5, ls=":")
    ax2.plot(0.5, 0.5, "ko", ms=3)
    ax2.set_ylim(1.5, 0); ax2.set_xlim(0, 1)
    ax2.set_xlabel(r"$I(z)/I$"); ax2.set_ylabel(r"$z/L$")
    ax2.set_title("(b)", loc="left")
    fig.savefig(FIGDIR / "es_halfspace_current.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 2: two-layer Schlumberger curves
# ----------------------------------------------------------------------
def fig_two_layer():
    Lh = np.logspace(-1, 3, 400)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ks = [-0.9, -0.6, -0.3, 0.3, 0.6, 0.9]
    cmap = plt.get_cmap("coolwarm")
    for k in ks:
        ra = schlumberger_two_layer(Lh, k)
        ax.loglog(Lh, ra, color=cmap(0.5 + 0.5 * k), lw=1.1)
        r2 = (1 + k) / (1 - k)
        ax.text(1.2e3, r2, rf"$k={k:+.1f}$", va="center", fontsize=7)
    ax.axvline(1, color="0.6", lw=0.5, ls=":")
    ax.set_xlim(1e-1, 4e3)
    ax.set_xlabel(r"$L/h$  (half current-electrode spacing / layer thickness)")
    ax.set_ylabel(r"$\rho_a/\rho_1$")
    fig.savefig(FIGDIR / "es_schlumberger_2layer.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 3: SP over a vertical current dipole
# ----------------------------------------------------------------------
def fig_sp():
    x = np.linspace(-300, 300, 1201)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    # rho*I chosen so the shallowest case peaks near -400 mV (typical of
    # large sulfide/graphite anomalies); scale is illustrative only.
    rhoI = -0.4 / (sp_vertical_dipole(0.0, 20, 120, 1.0))
    for zt, zb, c in [(20, 120, "C0"), (50, 150, "C1"), (100, 200, "C2")]:
        ax.plot(x, 1e3 * sp_vertical_dipole(x, zt, zb, rhoI), color=c,
                label=rf"$z_1={zt}$ m, $z_2={zb}$ m")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$x$ (m)"); ax.set_ylabel("SP (mV)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIGDIR / "es_sp_dipole.pdf")
    plt.close(fig)


if __name__ == "__main__":
    check_limits()
    fig_halfspace()
    fig_two_layer()
    fig_sp()
    print("figures written to", FIGDIR)
