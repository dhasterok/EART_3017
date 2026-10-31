"""Vertical-column basin model: iterative thickness estimate (Bott / Cordell-Henderson) on a synthetic
asymmetric 2-D basin, plus slab accuracy and the effect of compaction (exponential density contrast)."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from talwani import *

drho = -400.0; dxc = 1000.0                          # kg/m^3, column width (m)
xc = (np.arange(-30, 30) + 0.5)*dxc                  # column centres
t_true = 2800*np.exp(-((xc + 3000)/3500)**2) + 1400*np.exp(-((xc - 5000)/7000)**2)
t_true[t_true < 50] = 0.0
slab = 2*np.pi*G*drho*MGAL                           # mGal per metre of thickness (negative)

def fwd(t, xs):
    g = np.zeros_like(xs)
    for a, tt in zip(xc, t):
        if tt > 0: g += polygon_gz(xs, [a-dxc/2, a+dxc/2, a+dxc/2, a-dxc/2], [0, 0, tt, tt], drho)
    return g

rng = np.random.default_rng(3); sigma = 0.3          # mGal noise
g_true = fwd(t_true, xc); gobs = g_true + rng.normal(0, sigma, xc.size)
t = np.maximum(gobs/slab, 0); hist = [t.copy()]
rms, derr = [], []
for it in range(0, 25):
    r = gobs - fwd(t, xc); rms.append(np.sqrt(np.mean(r**2))); derr.append(np.sqrt(np.mean((t - t_true)**2)))
    t = np.maximum(t + r/slab, 0); hist.append(t.copy())
stop = next(i for i, v in enumerate(rms) if v <= sigma)      # first iteration whose misfit <= noise
print('peak anomaly %.1f mGal; noise %.2f; slab-only max depth %.0f m (true %.0f m)' % (gobs.min(), sigma, hist[0].max(), t_true.max()))
print('misfit<=noise after %d iterations (rms %.3f), depth rms err then %.0f m, max depth %.0f m' % (stop, rms[stop], derr[stop], hist[stop].max()))
print('rms misfit by iteration:', np.round(rms[:12], 2)); print('depth rms err:', np.round(derr[:12], 0)); print('at 24 iterations: misfit %.3f depth err %.0f' % (rms[-1], derr[-1]))

fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.6)); ax = ax.ravel()
# (a) model
a = ax[0]
for p, tt in zip(xc, t_true):
    if tt > 0: a.add_patch(Rectangle(((p-dxc/2)/1e3, 0), dxc/1e3, tt/1e3, fc='0.85', ec='0.35', lw=0.4))
a.set_xlim(-18, 18); a.set_ylim(4, -0.4); a.set_xlabel('x (km)'); a.set_ylabel('depth (km)')
a.set_title('(a) true basin as 1-km columns', fontsize=9, loc='left'); a.axhline(0, color='k', lw=0.8)
# (b) data and iterations
b = ax[1]; xs_km = xc/1e3
b.plot(xs_km, gobs, 'k.', ms=3, label='observed (+ noise)')
for k, c in zip([0, 1, 3], ['C1', 'C2', 'C0']):
    b.plot(xs_km, fwd(hist[k], xc), color=c, lw=1.2, label='iteration %d' % k)
b.set_xlabel('x (km)'); b.set_ylabel('$g_z$ (mGal)'); b.legend(fontsize=7, frameon=False, loc='lower right'); b.set_xlim(-18, 18)
b.set_title('(b) data and model response', fontsize=9, loc='left')
# (c) thickness estimates
c = ax[2]; c.step(xs_km, t_true/1e3, where='mid', color='k', lw=1.6, label='true')
for k, col in zip([0, 1, 3, stop], ['C1', 'C2', 'C0', 'C3']):
    c.step(xs_km, hist[k]/1e3, where='mid', color=col, lw=1.0, label='iteration %d' % k, ls='-' if k != stop else '--')
c.set_xlim(-18, 18); c.set_ylim(4, -0.4); c.set_xlabel('x (km)'); c.set_ylabel('depth to base (km)'); c.legend(fontsize=7, frameon=False, loc='lower right')
c.set_title('(c) recovered thickness', fontsize=9, loc='left')
# (d) convergence
d = ax[3]; d.semilogy(np.arange(len(rms)), rms, 'C3o-', ms=3, label='misfit (mGal)')
d.axhline(sigma, color='C3', ls=':', lw=0.9); d.text(12, sigma*0.8, 'noise level', fontsize=7, color='C3')
d.set_xlabel('iteration'); d.set_ylabel('rms misfit (mGal)', color='C3')
d2 = d.twinx(); d2.plot(np.arange(len(derr)), derr, 'C0s-', ms=3); d2.set_ylabel('rms thickness error (m)', color='C0')
d.set_title('(d) convergence', fontsize=9, loc='left')
plt.tight_layout(); plt.savefig('forward_columns_demo.pdf'); plt.savefig('forward_columns_demo.png', dpi=110)

# ---- Figure 2: slab accuracy and compaction
fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.0))
# (a) centre response of a column / slab vs width-to-thickness
wt = np.geomspace(0.5, 100, 40); ratio = []
for w_t in wt:
    t0 = 1000.; w = w_t*t0
    ratio.append(polygon_gz([0.0], [-w/2, w/2, w/2, -w/2], [0, 0, t0, t0], drho)[0]/(2*np.pi*G*drho*t0*MGAL))
ratio = np.array(ratio); ax[0].semilogx(wt, ratio, 'k', lw=1.5); ax[0].axhline(1, color='0.7', lw=0.6)
for lvl in (0.9, 0.95):
    wl = np.interp(lvl, ratio, wt); ax[0].plot([wl], [lvl], 'C3o', ms=3); print('slab reaches %.0f%% at width/thickness = %.1f' % (100*lvl, wl))
ax[0].set_xlabel('width / thickness'); ax[0].set_ylabel('column / slab'); ax[0].set_title('(a) when is a column a slab?', fontsize=9, loc='left')
# (b) density contrast with depth
z = np.linspace(0, 6, 200); ell = 2.0
ax[1].plot(400*np.ones_like(z), z, 'C1', lw=1.4, label='constant'); ax[1].plot(400*np.exp(-z/ell), z, 'C0', lw=1.4, label='exponential, $\\ell=2$ km')
ax[1].set_ylim(6, 0); ax[1].set_xlabel('$|\\Delta\\rho|$ (kg m$^{-3}$)'); ax[1].set_ylabel('depth (km)'); ax[1].legend(fontsize=7, frameon=False, loc='lower left')
ax[1].set_title('(b) density contrast', fontsize=9, loc='left')
# (c) slab response vs thickness
tk = np.linspace(0, 8, 200); k2 = 2*np.pi*G*400*MGAL*1e3      # mGal per km, |drho| = 400
ax[2].plot(tk, k2*tk, 'C1', lw=1.4, label='constant'); ax[2].plot(tk, k2*ell*(1 - np.exp(-tk/ell)), 'C0', lw=1.4, label='exponential')
sat = k2*ell; ax[2].axhline(sat, color='C0', ls=':', lw=0.9); ax[2].text(0.2, sat + 1.2, 'saturation %.1f mGal' % sat, fontsize=7, color='C0')
ax[2].set_ylim(0, 45); ax[2].set_xlabel('thickness (km)'); ax[2].set_ylabel('slab $|g_z|$ (mGal)'); ax[2].legend(fontsize=7, frameon=False, loc='lower right')
ax[2].set_title('(c) response vs thickness', fontsize=9, loc='left')
g20 = 20.; t_c = g20/k2; t_e = -ell*np.log(1 - g20/sat)
ax[2].plot([t_c, t_e], [g20, g20], 'k|-', lw=0.6, ms=6); print('20 mGal: constant %.2f km, exponential %.2f km; saturation %.1f mGal' % (t_c, t_e, sat))
plt.tight_layout(); plt.savefig('forward_compaction_demo.pdf'); plt.savefig('forward_compaction_demo.png', dpi=110)
