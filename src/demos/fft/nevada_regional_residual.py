# %% [markdown]
# # Regional-residual separation on real data: Nevada Complete Bouguer gravity
#
# Same grid and loader as nevada_fft.py.  Everything is done in 2-D on the grid and
# the results are shown along the E-W cross-section used in that notebook.
#
# Methods compared
#   * polynomial trend surface of total order n (least squares, Legendre basis)
#   * Gaussian low-pass,  H = exp(-(nu/nu_c)^2), nu_c = 1/lambda_c
#     (definition from the Fourier Transforms chapter)
#   * upward continuation, H = exp(-2 pi h nu)
# lambda_c is NOT chosen by eye: it is the knee of the radially averaged power
# spectrum, found by a two-segment fit (the idea behind spectral/matched
# filtering, e.g. Spector and Grant, 1970).  h is tied to lambda_c so that the
# Gaussian and the upward continuation both have gain 1/e at lambda_c.
# Residual = data - regional.

# %%
from pathlib import Path
import sys

_ROOT    = Path(__file__).resolve().parent.parent.parent.parent   # src/demos/fft/ -> project root
DATAPATH = _ROOT / "data"
FIGDIR   = Path(__file__).resolve().parent / "tmp_figures"
FIGDIR.mkdir(exist_ok=True)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import legendre as L
from src.common.grids.grid_io import read_pacs_grd

grd     = read_pacs_grd(DATAPATH / "nevboug.grd.txt")
gravity = grd.grid                      # (ny, nx) mGal, NaN outside the survey
x, y    = grd.x, grd.y                  # km (LCC)
dx, dy  = grd.meta['dx'], grd.meta['dy']
ny, nx  = gravity.shape
valid   = np.isfinite(gravity)

Y_TARGET = 4600                         # cross-section used in nevada_fft.py
row = int(np.argmin(np.abs(y - Y_TARGET)))
print(f'grid {ny} x {nx}, dx = {dx:g} km, profile y = {y[row]:.0f} km')

# %% [markdown]
# ## Tools

# %%
def poly_regional(g, valid, n, step=3):
    """Total-order-n polynomial surface sum_{i+j<=n} c_ij P_i(x) P_j(y) (Legendre basis),
    fitted by least squares to every `step`-th valid node, evaluated on the full grid."""
    xs = 2*(x - x.min())/(x.max() - x.min()) - 1
    ys = 2*(y - y.min())/(y.max() - y.min()) - 1
    Vx, Vy = L.legvander(xs, n), L.legvander(ys, n)
    terms = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    rs, cs = np.arange(ny)[::step], np.arange(nx)[::step]
    m = valid[np.ix_(rs, cs)]
    A = np.column_stack([(Vy[rs, j][:, None]*Vx[cs, i][None, :])[m] for i, j in terms])
    c, *_ = np.linalg.lstsq(A, g[np.ix_(rs, cs)][m], rcond=None)
    C = np.zeros((n + 1, n + 1))            # C[j, i]
    for (i, j), cij in zip(terms, c):
        C[j, i] = cij
    return Vy @ C @ Vx.T

def fill_grid(g, valid):
    """Fill the gaps outside the survey with a smooth, low-order surface so the FFT sees
    no step at the survey edge."""
    gf = g.copy()
    reg3 = poly_regional(g, valid, 3)
    gf[~valid] = reg3[~valid]
    return gf

def fft_filter(gf, H, pad=64):
    """Apply a wavenumber-domain filter H(nu) [nu in cycles/km] with reflected padding."""
    gp = np.pad(gf, pad, mode='reflect')
    nu = np.hypot(*np.meshgrid(np.fft.fftfreq(gp.shape[1], d=dx),
                               np.fft.fftfreq(gp.shape[0], d=dy)))
    return np.real(np.fft.ifft2(np.fft.fft2(gp)*H(nu)))[pad:-pad, pad:-pad]

def radial_spectrum(gf, nbins=80):
    """Radially averaged power spectrum vs spatial frequency nu (cycles/km)."""
    g0 = gf - gf.mean()
    g0 = g0*np.outer(np.hanning(g0.shape[0]), np.hanning(g0.shape[1]))
    P = np.abs(np.fft.fft2(g0))**2
    nu = np.hypot(*np.meshgrid(np.fft.fftfreq(g0.shape[1], d=dx),
                               np.fft.fftfreq(g0.shape[0], d=dy)))
    edges = np.linspace(0, 0.5/max(dx, dy), nbins + 1)
    idx = np.digitize(nu.ravel(), edges) - 1
    Pr = np.array([P.ravel()[idx == i].mean() if np.any(idx == i) else np.nan
                   for i in range(nbins)])
    return 0.5*(edges[1:] + edges[:-1]), Pr

def spectral_knee(nu, P, lam_min=12.0, lam_max=300.0):
    """Automatic cutoff: fit ln P = a + b1*nu + b2*max(nu - nu_b, 0) (two straight
    segments joined at nu_b) for every candidate nu_b and keep the best.  For a source
    at depth z, ln P falls with slope -4*pi*z (nu in cycles/km), so the two slopes also
    give mean depths of the deep (regional) and shallow (residual) source groups."""
    m = np.isfinite(P) & (nu >= 1/lam_max) & (nu <= 1/lam_min)
    nv, lp = nu[m], np.log(P[m])
    best = None
    for nb in nv[3:-3]:
        A = np.column_stack([np.ones_like(nv), nv, np.maximum(nv - nb, 0)])
        c, res, *_ = np.linalg.lstsq(A, lp, rcond=None)
        sse = np.sum((A @ c - lp)**2)
        if best is None or sse < best[0]:
            best = (sse, nb, c)
    _, nb, c = best
    z_deep, z_shallow = -c[1]/(4*np.pi), -(c[1] + c[2])/(4*np.pi)
    return 1.0/nb, z_deep, z_shallow, (nv, lp, nb, c)

# %% [markdown]
# ## Automatic choice of lambda_c

# %%
gfill = fill_grid(gravity, valid)
nu_r, P_obs = radial_spectrum(gfill)
LAM_C, z_deep, z_shallow, fitinfo = spectral_knee(nu_r, P_obs)
H_UP = LAM_C/(2*np.pi)                     # gain 1/e at lambda_c, like the Gaussian
print(f'knee: lambda_c = {LAM_C:.0f} km;  mean source depths  deep {z_deep:.1f} km, '
      f'shallow {z_shallow:.1f} km;  upward continuation height h = {H_UP:.0f} km')

nv, lp, nb, c = fitinfo
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.semilogy(1/nu_r[1:], P_obs[1:], 'k.', ms=3)
nn = np.linspace(nv.min(), nv.max(), 200)
ax.semilogy(1/nn, np.exp(c[0] + c[1]*nn + c[2]*np.maximum(nn - nb, 0)), 'C3', lw=1.4,
            label=f'two-segment fit')
ax.axvline(LAM_C, color='C0', ls='--', lw=1, label=f'knee, $\\lambda_c$ = {LAM_C:.0f} km')
ax.set_xscale('log'); ax.set_xlim(400, 5)
ax.set_xlabel('wavelength (km)'); ax.set_ylabel('radially averaged power')
ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(FIGDIR / 'regres_nevada_knee.pdf'); plt.show()

# %% [markdown]
# ## Regional estimates and residuals

# %%
N_POLY = 8
H_gauss = lambda nu: np.exp(-(nu*LAM_C)**2)
H_up    = lambda nu: np.exp(-2*np.pi*H_UP*nu)

reg = {
    f'polynomial, n = {N_POLY}': poly_regional(gravity, valid, N_POLY),
    f'Gaussian low-pass, $\\lambda_c$ = {LAM_C:.0f} km': fft_filter(gfill, H_gauss),
    f'upward continued {H_UP:.0f} km': fft_filter(gfill, H_up),
}
colors = ['C1', 'C2', 'C4']

# %%
fig = plt.figure(figsize=(8.2, 7.6))
gs  = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.5, wspace=0.28)
xv = x[valid[row]]

ax = fig.add_subplot(gs[0, :])
ax.plot(x, gravity[row], 'k', lw=1.0, label='Complete Bouguer')
for (name, r), cc in zip(reg.items(), colors):
    ax.plot(x, np.where(valid[row], r[row], np.nan), color=cc, lw=1.4, label=name)
ax.set_ylabel('gravity (mGal)'); ax.legend(fontsize=7, frameon=False, ncol=2)
ax.set_title(f'(a) E-W profile at y = {y[row]:.0f} km and regional estimates', fontsize=9, loc='left')

ax = fig.add_subplot(gs[1, :], sharex=ax)
for (name, r), cc in zip(reg.items(), colors):
    ax.plot(x, np.where(valid[row], gravity[row] - r[row], np.nan), color=cc, lw=1.0)
ax.axhline(0, color='0.6', lw=0.5)
ax.set_ylabel('residual (mGal)'); ax.set_xlabel('Easting (km, LCC)')
ax.set_title('(b) residual = data - regional', fontsize=9, loc='left')

# (c) spectra of data and residuals
ax = fig.add_subplot(gs[2, 0])
ax.loglog(1/nu_r[1:], P_obs[1:], 'k', lw=1.3, label='data')
for (name, r), cc in zip(reg.items(), colors):
    nu_, Pres = radial_spectrum(np.where(valid, gravity - r, 0.0))
    ax.loglog(1/nu_[1:], Pres[1:], color=cc, lw=1.0)
ax.axvline(LAM_C, color='C0', ls='--', lw=0.8)
ax.set_xlim(300, 5); ax.set_xlabel('wavelength (km)'); ax.set_ylabel('power')
ax.set_title('(c) spectra: data and residuals', fontsize=9, loc='left')
ax.legend(fontsize=7, frameon=False, loc='lower left')

# (d) filters
ax = fig.add_subplot(gs[2, 1])
lam = np.geomspace(5, 300, 300); nu_l = 1/lam
ax.semilogx(lam, H_gauss(nu_l), 'C2', lw=1.4, label='Gaussian low-pass')
ax.semilogx(lam, 1 - H_gauss(nu_l), 'C2', lw=1.0, ls='--')
ax.semilogx(lam, H_up(nu_l), 'C4', lw=1.4, label='upward continuation')
ax.semilogx(lam, 1 - H_up(nu_l), 'C4', lw=1.0, ls='--')
r3 = reg[f'polynomial, n = {N_POLY}']
nu_p, Pr3 = radial_spectrum(np.where(valid, r3, gfill))
ax.semilogx(1/nu_p[1:], np.sqrt(Pr3[1:]/P_obs[1:]), 'C1', lw=1.2, label=f'polynomial $n$ = {N_POLY} (effective)')
ax.axvline(LAM_C, color='C0', ls=':', lw=0.8)
ax.set_xlim(300, 5); ax.set_ylim(-0.05, 1.1)
ax.set_xlabel('wavelength (km)'); ax.set_ylabel('gain')
ax.set_title('(d) filters (solid: regional, dashed: residual)', fontsize=9, loc='left')
ax.legend(fontsize=7, frameon=False, loc='center left')
plt.savefig(FIGDIR / 'regres_nevada_profile.pdf', bbox_inches='tight'); plt.show()

# %% [markdown]
# ## Misfit vs polynomial order: it always decreases, so look for the elbow

# %%
ns = np.arange(1, 17)
rms = [np.sqrt(np.mean((gravity - poly_regional(gravity, valid, n))[valid]**2)) for n in ns]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.semilogy(ns, rms, 'ko-', ms=3)
ax.set_xlabel('polynomial order $n$'); ax.set_ylabel('residual RMS (mGal)')
plt.tight_layout(); plt.savefig(FIGDIR / 'regres_nevada_rms_vs_order.pdf'); plt.show()
for n, r in zip(ns, rms):
    print(f'order {n:2d}: RMS {r:6.2f} mGal   shortest wavelength ~ 2L/n = {2*max(x.max()-x.min(), y.max()-y.min())/n:5.0f} km')

# %% [markdown]
# ## A window the size of one or two basins: low order is enough

# %%
WIN = 120.0                                   # km
xc, yc = x[valid[row]].mean(), y[row]
mx = (x >= xc - WIN/2) & (x <= xc + WIN/2)
my = (y >= yc - WIN/2) & (y <= yc + WIN/2)
xw, yw = x[mx], y[my]
gw, vw = gravity[np.ix_(my, mx)], valid[np.ix_(my, mx)]
rw = int(np.argmin(np.abs(yw - y[row])))

def poly_window(n):
    xs = 2*(xw - xw.min())/(xw.max() - xw.min()) - 1
    ys = 2*(yw - yw.min())/(yw.max() - yw.min()) - 1
    Vx, Vy = L.legvander(xs, n), L.legvander(ys, n)
    terms = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    A = np.column_stack([(Vy[:, j][:, None]*Vx[:, i][None, :])[vw] for i, j in terms])
    c, *_ = np.linalg.lstsq(A, gw[vw], rcond=None)
    C = np.zeros((n + 1, n + 1))
    for (i, j), cij in zip(terms, c):
        C[j, i] = cij
    return Vy @ C @ Vx.T

fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
ax[0].plot(xw, gw[rw], 'k', lw=1.0, label='data')
for n, cc in zip([1, 2, 3, 4], ['C0', 'C1', 'C3', 'C4']):
    rr = poly_window(n)
    ax[0].plot(xw, rr[rw], color=cc, lw=1.3, label=f'$n$ = {n}')
    ax[1].plot(xw, gw[rw] - rr[rw], color=cc, lw=1.0)
ax[0].set_ylabel('gravity (mGal)'); ax[0].legend(fontsize=7, frameon=False, ncol=5)
ax[1].axhline(0, color='0.6', lw=0.5)
ax[1].set_ylabel('residual (mGal)'); ax[1].set_xlabel('Easting (km, LCC)')
plt.tight_layout(); plt.savefig(FIGDIR / 'regres_nevada_window.pdf'); plt.show()
