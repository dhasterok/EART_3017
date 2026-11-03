"""
Figures for the geothermics transient chapter.
  fig_sed_rates.pdf   - steady sedimentation / erosion: gradient (= apparent heat flow) vs depth
  fig_climate.pdf     - annual wave (a) and surface step (b): reduced temperature vs depth
Run:  python geothermics_figs.py
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.special import erfc

mpl.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'mathtext.default': 'regular'})

kappa = 1.0e-6                      # thermal diffusivity, m^2/s
yr = 365.25*24*3600.0               # s
Ma = 1e6*yr
kap_Ma = kappa*Ma                   # m^2/Ma  (= 3.16e7)

# ---------------------------------------------------------------- climate
def G(xi):                                     # ramp kernel = 4 i^2erfc(xi); G(0) = 1
    return (1 + 2*xi**2)*erfc(xi) - 2*xi/np.sqrt(np.pi)*np.exp(-xi**2)

kyr = kappa*yr                                  # kappa in m^2/yr
def ramp_from_waves(z, t, wmax=None, N=400001):
    """T_r/(s t) for a surface ramp T_s = s t (t>0) built from sinusoidal waves.
    Step: H(t) = 1/2 + (1/pi) int_0^inf sin(w t)/w dw; each wave arrives at depth z as
          exp(-phi) sin(w t - phi),  phi = z/delta(w) = z sqrt(w/2kappa).
    Ramp = time integral of the step response:
          T_r/s = t/2 + (1/pi) int_0^inf exp(-phi)[cos(phi) - cos(w t - phi)]/w^2 dw,
    evaluated on a log-spaced frequency grid; wmax truncates the spectrum (periods < 2 pi/wmax omitted)."""
    wlo, whi = 1e-8/t, (1e8/t if wmax is None else wmax)
    lw = np.linspace(np.log(wlo), np.log(whi), N); w = np.exp(lw)
    phi = z*np.sqrt(w/(2*kyr))
    f = np.exp(-phi)*(np.cos(phi) - np.cos(w*t - phi))/w
    return (t/2 + np.trapezoid(f, lw)/np.pi)/t

fig, ax = plt.subplots(2, 2, figsize=(6.8, 6.8))
MK = [(1, 'o'), (2, 's'), (3, '^')]
tyr = 10.0**np.arange(0, 5.1)                  # 1 yr ... 1e5 yr
cb = plt.cm.plasma(np.linspace(0.0, 0.85, len(tyr)))
def tlab(t): return f'{t:g} yr' if t < 1e3 else f'$10^{{{int(np.log10(t))}}}$ yr'
def mklegend(a, labels, ncol=3):
    for (n, mk), lb in zip(MK, labels):
        a.plot([], [], mk, color='w', mec='k', mew=0.6, ms=4.5, label=lb)

# (a) annual wave, snapshots every two months over the most recent year
tau = yr; omega = 2*np.pi/tau
delta = np.sqrt(kappa*tau/np.pi)               # skin depth, m
zz = np.linspace(0, 14, 600)
months = np.arange(0, 12, 2)
cm = plt.cm.viridis(np.linspace(0.0, 0.88, len(months)))
a = ax[0, 0]
for m, c in zip(months, cm):
    t = -m/12*tau
    a.plot(np.exp(-zz/delta)*np.cos(omega*t - zz/delta), zz, color=c, lw=1.2,
           label='present' if m == 0 else f'{m} mo earlier')
a.plot( np.exp(-zz/delta), zz, 'k--', lw=0.9, label='envelope')
a.plot(-np.exp(-zz/delta), zz, 'k--', lw=0.9)
for n, mk in MK:
    a.plot([np.exp(-n), -np.exp(-n)], [n*delta, n*delta], mk, color='k', ms=4, zorder=5,
           label=(r'$\delta$' if n == 1 else rf'${n}\delta$') + f' = {n*delta:.1f} m')
a.set_ylim(14, 0); a.set_xlim(-1.05, 1.05)
a.set_xlabel(r'$T_r/T_a$'); a.set_ylabel('Depth (m)')
a.axvline(0, color='k', lw=0.5, ls=':')
a.legend(frameon=False, loc='lower right', handlelength=1.3, labelspacing=0.2, fontsize=6)
a.set_title('(a) Annual wave', fontsize=8)

# (b) transfer function: amplitude of a wave of period tau at depth z, exp(-z/delta(tau))
a = ax[0, 1]
taus = np.logspace(0, 7, 700)                  # yr
depths = [10, 100, 1000, 3000]
cd = plt.cm.cividis(np.linspace(0.0, 0.85, len(depths)))
for zd, c in zip(depths, cd):
    d = np.sqrt(kyr*taus/np.pi)
    a.plot(taus, np.exp(-zd/d), color=c, lw=1.3)
    t85 = np.pi*(zd/0.35)**2/kyr                # period where amplitude = exp(-0.35) = 0.70
    a.text(t85*0.8, 0.70, f'{zd/1000:g} km' if zd >= 1000 else f'{zd} m', color=c, fontsize=6.5, ha='right', va='center', fontweight='bold')
    for n, mk in MK:                           # period at which z = n*delta
        tn = np.pi*zd**2/(n**2*kyr)
        if taus[0] < tn < taus[-1]:
            a.plot(tn, np.exp(-n), mk, color=c, mec='k', mew=0.5, ms=4.5, zorder=5)
a.axhline(np.exp(-3), color='k', ls=':', lw=0.6)
a.set_xscale('log'); a.set_xlim(1, 1e7); a.set_ylim(0, 1.02)
a.set_xlabel(r'Period $\tau$ (yr)'); a.set_ylabel(r'Amplitude $T_r/T_a$ at depth')
a.set_title('(b) Depth as a low-pass filter', fontsize=8)
mklegend(a, [r'$z=\delta$', r'$z=2\delta$', r'$z=3\delta$'])
a.legend(frameon=False, loc='upper left', fontsize=6.5, handlelength=1.4, labelspacing=0.3)

# (c) ramps built from waves, spectrum truncated at period tau_c:
#     older ramp started 10,000 yr ago with total change DT; younger ramp started 1,000 yr ago with DT/2
a = ax[1, 0]
zl = np.logspace(0, np.log10(3000), 140)
co = plt.cm.viridis(np.linspace(0.05, 0.65, 3))
cy = plt.cm.YlOrRd(np.linspace(0.45, 0.9, 3))
cases = [(3000., 1.0, [10000, 3000, 1000, 300], co, '-', 'k'), (1000., 0.5, [1000, 300, 100], cy, '-', 'brown')]
hs_o, hs_y = [], []
for (t0, amp, cuts, cols, ls, ce_), hs in zip(cases, (hs_o, hs_y)):
    for tc, c in zip(cuts, cols):
        h, = a.plot([amp*ramp_from_waves(z, t0, wmax=2*np.pi/tc, N=60001) for z in zl], zl, color=c, lw=1.2,
                    label=rf'$\tau \geq$ {tc:,} yr'.replace(',', ' ') if False else rf'$\tau \geq$ {tc} yr')
        hs.append(h)
    h, = a.plot(amp*G(zl/np.sqrt(4*kyr*t0)), zl, '--', color=ce_, lw=1.0, label='all periods')
    hs.append(h)
leg1 = a.legend(handles=hs_o, title='Older: $t$ = 10,000 yr, $\\Delta T$', loc='lower right', fontsize=6, title_fontsize=6,
                handlelength=1.3, labelspacing=0.2, frameon=False, bbox_to_anchor=(1.0, 0.0))
a.set_yscale('log'); a.set_ylim(3e3, 1.0); a.set_xlim(-0.03, 1.03)
a.set_xlabel(r'$T_r/\Delta T$'); a.set_ylabel('Depth (m)')
a.set_title('(c) Ramps as sums of waves', fontsize=8)
a.add_artist(leg1)
a.legend(handles=hs_y, title='Younger: $t$ = 1,000 yr, $\\Delta T/2$', loc='lower right', fontsize=6, title_fontsize=6,
         handlelength=1.3, labelspacing=0.2, frameon=False, bbox_to_anchor=(0.6, 0.0))

# (d) ramp response at several elapsed times
a = ax[1, 1]
zl = np.logspace(-0.3, 3.8, 800)
for t, c in zip(tyr, cb):
    sq = np.sqrt(kyr*t)
    a.plot(G(zl/(2*sq)), zl, color=c, lw=1.2)
    xl = 0.12
    a.text(G(xl)-0.03, xl*2*sq, tlab(t), color=c, fontsize=6.5, ha='right', va='center', fontweight='bold')
    for n, mk in MK:
        a.plot(G(n/2), n*sq, mk, color=c, mec='k', mew=0.5, ms=4.5, zorder=5)
a.set_yscale('log'); a.set_ylim(6e3, 1.0); a.set_xlim(-0.03, 1.03)
a.set_xlabel(r'$T_r/\Delta T = G(z/2\sqrt{\kappa t})$'); a.set_ylabel('Depth (m)')
a.set_title('(d) Linear ramp from $t=0$', fontsize=8)
mklegend(a, [r'$\sqrt{\kappa t}$', r'$2\sqrt{\kappa t}$', r'$3\sqrt{\kappa t}$'])
a.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), fontsize=6.5, handlelength=1.3, columnspacing=0.8, ncol=3)
fig.tight_layout(h_pad=1.2, w_pad=1.0)
fig.savefig('fig_climate.pdf')
print('delta annual = %.2f m' % delta)
