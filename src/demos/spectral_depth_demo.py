"""Radially averaged power spectrum of a 2-D gravity grid and spectral depth estimate.

Two spheres (shallow target, deep regional) plus noise.  For a source at depth z
the 2-D spectrum is proportional to exp(-|k| z), so ln P(k) = const - 2 z k.
"""
import numpy as np
import matplotlib.pyplot as plt

G = 6.6743e-11; mGal = 1e5
def sphere(X, Y, x0, y0, z, R, drho):
    m = 4/3*np.pi*R**3*drho
    return G*m*z/((X-x0)**2 + (Y-y0)**2 + z**2)**1.5*mGal

dx = 500.0; n = 512
x = (np.arange(n) - n//2)*dx
X, Y = np.meshgrid(x, x)
g = (sphere(X, Y, 2e3, 1e3, 1.0e3, 0.6e3, +400)       # shallow, z = 1 km
   + sphere(X, Y, -5e3, 0, 15e3, 8e3, -150)           # deep, z = 15 km
   + 0.03*np.random.default_rng(2).standard_normal(X.shape))

# taper to reduce edge leakage, remove mean
w = np.hanning(n); g = (g - g.mean())*np.outer(w, w)
P = np.abs(np.fft.fftshift(np.fft.fft2(g)))**2
kx = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(n, d=dx))
KX, KY = np.meshgrid(kx, kx); K = np.hypot(KX, KY)

# radial average
kbins = np.linspace(0, np.pi/dx, 160)
idx = np.digitize(K.ravel(), kbins)
Pr = np.array([P.ravel()[idx == i].mean() if np.any(idx == i) else np.nan
               for i in range(1, len(kbins))])
kc = 0.5*(kbins[1:] + kbins[:-1])

def fit(lo, hi):
    m = (kc >= lo) & (kc <= hi) & np.isfinite(Pr)
    s, c = np.polyfit(kc[m], np.log(Pr[m]), 1)
    return -s/2, kc[m]                          # depth estimate = -slope/2

zd, kd = fit(0.03e-3, 0.12e-3)                  # k = 0.03-0.12 rad/km (wavelengths 210-52 km)
zs, ks = fit(0.6e-3, 2.0e-3)                    # k = 0.6-2 rad/km (wavelengths 10-3 km)
print('deep depth estimate  %.1f km (true 15)'  % (zd/1e3))
print('shallow depth est.   %.1f km (true  1)'  % (zs/1e3))

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.semilogy(kc*1e3, Pr, 'k.', ms=4)
for z, kk, c in ((zd, kd, 'C0'), (zs, ks, 'C3')):
    s = -2*z
    i0 = np.argmin(abs(kc - kk[len(kk)//2]))
    ref = Pr[i0]*np.exp(s*(kc - kc[i0]))
    ax.semilogy(kc*1e3, ref, color=c, lw=1.2, label=f'slope $-2z$, $z$ = {z/1e3:.1f} km')
ax.set_ylim(Pr[np.isfinite(Pr)].min()/10, Pr[np.isfinite(Pr)].max()*10)
ax.set_xlabel('wavenumber $k$ (rad/km)'); ax.set_ylabel('radially averaged power')
ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig('spectral_depth_demo.pdf'); plt.savefig('spectral_depth_demo.png', dpi=160)
