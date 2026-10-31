# %% [markdown]
# # Regional-residual separation along a cross-section: Nevada Complete Bouguer gravity
# Same grid, loader and cross-section (y = 4600 km) as nevada_fft.py.  All regionals are
# computed ALONG THE PROFILE (1-D), the situation a student faces with a single line.
# Regionals: Legendre polynomial of order n; Gaussian low-pass exp[-(nu/nu_c)^2],
# nu_c = 1/lambda_c; upward continuation exp(-2 pi h nu).  lambda_c comes from the knee of
# the power spectrum (two-segment fit; cf. Spector and Grant, 1970), h = lambda_c/(2 pi).
# %%
from pathlib import Path
import sys
_ROOT    = Path(__file__).resolve().parent.parent.parent.parent
DATAPATH = _ROOT / "data"
FIGDIR   = Path(__file__).resolve().parent / "tmp_figures"; FIGDIR.mkdir(exist_ok=True)
sys.path.insert(0, str(_ROOT))
import numpy as np, matplotlib.pyplot as plt
from numpy.polynomial import legendre as L
from src.common.grids.grid_io import read_pacs_grd

grd = read_pacs_grd(DATAPATH / "nevboug.grd.txt")
G, x, y, dx = grd.grid, grd.x, grd.y, grd.meta['dx']
Y_TARGET = 4600
row = int(np.argmin(abs(y - Y_TARGET)))
v   = np.isfinite(G[row]);  xp, gp = x[v], G[row][v]          # profile (contiguous)
assert np.all(np.diff(np.where(v)[0]) == 1)

def poly_regional(xp, gp, n):
    t = 2*(xp - xp.min())/np.ptp(xp) - 1
    return L.legval(t, L.legfit(t, gp, n))

def fft_filter(gp, H, pad=128):
    q = np.pad(gp, pad, mode='reflect')
    nu = np.fft.rfftfreq(q.size, d=dx)
    return np.fft.irfft(np.fft.rfft(q)*H(nu), n=q.size)[pad:-pad]

def radial_spectrum(gf, nbins=80):
    """Radially averaged 2-D power spectrum of the whole grid (Hann taper), nu in cycles/km."""
    g0 = gf - gf.mean(); g0 = g0*np.outer(np.hanning(g0.shape[0]), np.hanning(g0.shape[1]))
    Pw = np.abs(np.fft.fft2(g0))**2
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(g0.shape[1], d=dx), np.fft.fftfreq(g0.shape[0], d=dx)))
    e = np.linspace(0, 0.5/dx, nbins + 1); k = np.digitize(f.ravel(), e) - 1
    Pr = np.array([Pw.ravel()[k == i].mean() if np.any(k == i) else np.nan for i in range(nbins)])
    return 0.5*(e[1:] + e[:-1]), Pr

def fill_grid(g):
    """Fill gaps outside the survey with a low-order surface so the FFT sees no edge step."""
    ok = np.isfinite(g); r, c = np.where(ok); r, c = r[::9], c[::9]
    xs = 2*(x - x.min())/np.ptp(x) - 1; ys = 2*(y - y.min())/np.ptp(y) - 1
    Vx, Vy = L.legvander(xs, 3), L.legvander(ys, 3)
    t = [(i, j) for i in range(4) for j in range(4 - i)]
    A = np.column_stack([Vy[r, j]*Vx[c, i] for i, j in t])
    co, *_ = np.linalg.lstsq(A, g[r, c], rcond=None)
    C = np.zeros((4, 4))
    for (i, j), q in zip(t, co): C[j, i] = q
    out = g.copy(); out[~ok] = (Vy @ C @ Vx.T)[~ok]; return out

def spectrum(g):
    """1-D power spectrum: remove linear trend, Hann taper."""
    t = np.arange(g.size); g0 = g - np.polyval(np.polyfit(t, g, 1), t)
    g0 = g0*np.hanning(g.size)
    return np.fft.rfftfreq(g.size, d=dx), np.abs(np.fft.rfft(g0))**2

def spectral_knee(nu, P, lam_min=12.0, lam_max=300.0, nb=40):
    """ln P = a + b1 nu + b2 max(nu-nu_b,0).  Slope of ln P is -4 pi z (nu in cycles/km)."""
    # bin in equal nu so each decade of the log-axis does not dominate; average ln P
    e = np.linspace(1/lam_max, 1/lam_min, nb + 1)
    idx = np.digitize(nu, e) - 1
    nv = np.array([nu[idx == i].mean() for i in range(nb) if np.any(idx == i)])
    lp = np.array([np.log(P[idx == i]).mean() for i in range(nb) if np.any(idx == i)])
    best = None
    for b in nv[3:-3]:
        A = np.column_stack([np.ones_like(nv), nv, np.maximum(nv - b, 0)])
        c, *_ = np.linalg.lstsq(A, lp, rcond=None)
        s = np.sum((A@c - lp)**2)
        if best is None or s < best[0]: best = (s, b, c)
    _, b, c = best
    return 1/b, -c[1]/(4*np.pi), -(c[1] + c[2])/(4*np.pi), (nv, lp, b, c)


# lambda_c from the radially averaged spectrum of the WHOLE GRID: a single line is too noisy
# (its knee moved between 14 and 94 km with the fit range; the grid's moved 58-71 km)
nu2, P2 = radial_spectrum(fill_grid(G))
LAM_C, zd, zs, info = spectral_knee(nu2[1:], P2[1:])
print(f'grid knee: lambda_c = {LAM_C:.0f} km; mean depth deep {zd:.0f} km, shallow {zs:.1f} km')
H_UP = LAM_C/(2*np.pi)
H_g  = lambda f: np.exp(-(f*LAM_C)**2)
H_u  = lambda f: np.exp(-2*np.pi*H_UP*f)
N_POLY = 6
reg = {f'polynomial, $n$ = {N_POLY}': poly_regional(xp, gp, N_POLY),
       f'Gaussian, $\\lambda_c$ = {LAM_C:.0f} km': fft_filter(gp, H_g),
       f'upward continued {H_UP:.0f} km': fft_filter(gp, H_u)}
res = {k: gp - r for k, r in reg.items()}
for k in reg: print(f'{k:36s} residual RMS {res[k].std():5.2f} min {res[k].min():6.1f} max {res[k].max():6.1f}')
cols = ['C1', 'C2', 'C4']

# %%
fig = plt.figure(figsize=(8.2, 7.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.5, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
ax.plot(xp, gp, 'k', lw=1.0, label='Complete Bouguer')
for (k, r), c in zip(reg.items(), cols): ax.plot(xp, r, color=c, lw=1.4, label=k)
ax.set_ylabel('gravity (mGal)'); ax.legend(fontsize=7, frameon=False, ncol=2)
ax.set_title(f'(a) E-W profile at y = {y[row]:.0f} km and regional estimates', fontsize=9, loc='left')
ax = fig.add_subplot(gs[1, :], sharex=ax)
for (k, r), c in zip(res.items(), cols): ax.plot(xp, r, color=c, lw=1.0)
ax.axhline(0, color='0.6', lw=0.5); ax.set_ylabel('residual (mGal)'); ax.set_xlabel('Easting (km, LCC)')
ax.set_title('(b) residual = data - regional', fontsize=9, loc='left')

ax = fig.add_subplot(gs[2, 0])
nu, P = spectrum(gp)
ax.loglog(1/nu[1:], P[1:], 'k', lw=1.0, label='data')
for (k, r), c in zip(res.items(), cols):
    n_, P_ = spectrum(r); ax.loglog(1/n_[1:], P_[1:], color=c, lw=0.8)
ax.axvline(LAM_C, color='C0', ls='--', lw=0.8)
ax.set_xlim(500, 5); ax.set_xlabel('wavelength (km)'); ax.set_ylabel('power')
ax.set_title('(c) profile spectra: data, residuals', fontsize=9, loc='left'); ax.legend(fontsize=7, frameon=False, loc='lower right')

ax = fig.add_subplot(gs[2, 1])
lam = np.geomspace(5, 500, 300); f = 1/lam
ax.semilogx(lam, H_g(f), 'C2', lw=1.4, label='Gaussian'); ax.semilogx(lam, 1 - H_g(f), 'C2', lw=1.0, ls='--')
ax.semilogx(lam, H_u(f), 'C4', lw=1.4, label='upward cont.'); ax.semilogx(lam, 1 - H_u(f), 'C4', lw=1.0, ls='--')
# effective polynomial gain: |F(regional)|/|F(data)|, averaged in log-wavelength bins
Fd = np.abs(np.fft.rfft(gp*np.hanning(gp.size))); Fr = np.abs(np.fft.rfft(reg[list(reg)[0]]*np.hanning(gp.size)))
fq = np.fft.rfftfreq(gp.size, d=dx)[1:]; b = np.geomspace(1/500, 1/10, 22); k = np.digitize(fq, b)
fb = [fq[k == i].mean() for i in range(1, len(b)) if np.any(k == i)]
gb = [np.sum(Fr[1:][k == i]**2)**.5/np.sum(Fd[1:][k == i]**2)**.5 for i in range(1, len(b)) if np.any(k == i)]
ax.semilogx(1/np.array(fb), gb, 'C1o-', ms=3, lw=1.0, label=f'polynomial $n$ = {N_POLY}')
ax.axvline(LAM_C, color='C0', ls=':', lw=0.8); ax.set_xlim(500, 5); ax.set_ylim(-0.05, 1.15)
ax.set_xlabel('wavelength (km)'); ax.set_ylabel('gain')
ax.set_title('(d) filters (solid: regional, dashed: residual)', fontsize=9, loc='left'); ax.legend(fontsize=7, frameon=False, loc='center right')
plt.savefig(FIGDIR / 'regres_nevada_profile.pdf', bbox_inches='tight'); plt.savefig(FIGDIR / 'regres_nevada_profile.png', dpi=110, bbox_inches='tight')

# knee figure (grid spectrum)
nv, lp, nb, c = info
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.semilogy(1/nu2[1:], P2[1:], 'k.', ms=3); nn = np.linspace(nv.min(), nv.max(), 200)
ax.semilogy(1/nn, np.exp(c[0] + c[1]*nn + c[2]*np.maximum(nn - nb, 0)), 'C3', lw=1.4, label='two-segment fit')
ax.axvline(LAM_C, color='C0', ls='--', lw=1, label=f'knee, $\\lambda_c$ = {LAM_C:.0f} km')
ax.set_xscale('log'); ax.set_xlim(400, 5); ax.set_xlabel('wavelength (km)'); ax.set_ylabel('radially averaged power'); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(FIGDIR / 'regres_nevada_knee.pdf')

# polynomial order along the profile
ns = np.arange(1, 13); rr = [np.std(gp - poly_regional(xp, gp, n)) for n in ns]
print('1-D order: RMS', ' '.join(f'{n}:{r:.1f}' for n, r in zip(ns, rr)))
