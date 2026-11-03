"""
Figures for the geothermics transient chapter.
  fig_sed_rates.pdf   - steady sedimentation / erosion: gradient (= apparent heat flow) vs depth
Run:  python sed_erosion_fig.py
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

# ---------------------------------------------------------------- sedimentation / erosion
# Steady state in the surface-fixed frame:  kappa T'' = v T'   =>
#   q_app(z)/q_H = (dT/dz)/(q_H/k) = exp(-v (H - z)/kappa)
# v > 0 sedimentation, v < 0 erosion; H = depth at which the gradient is undisturbed.
def q_ratio(z, v, H):               # z, H in m; v in m/Ma
    return np.exp(-v*(H - z)/kap_Ma)

rates = 10**np.arange(0, 3.01, 0.5)            # 1, 3.2, 10, ... 1000 m/Ma (half decades)
H = 10e3
z = np.linspace(0, H, 400)
cs = plt.cm.Blues(np.linspace(0.30, 1.0, len(rates)))
ce = plt.cm.Reds(np.linspace(0.30, 1.0, len(rates)))

def lab(v):
    return f'{v/1000:g} km/Ma' if v >= 1000 else f'{v:.3g} m/Ma'.replace('3.16', '3.2').replace('31.6', '32').replace('316', '320')

fig, ax = plt.subplots(1, 3, figsize=(6.8, 3.5), gridspec_kw={'width_ratios': [1, 1, 1.2]})
for a, sgn, cols, name in [(ax[0], +1, cs, '(a) Sedimentation'), (ax[1], -1, ce, '(b) Erosion')]:
    hs = []
    for v, c in zip(rates, cols):
        h, = a.plot(q_ratio(z, sgn*v, H), z/1e3, color=c, lw=1.2, label=lab(v)); hs.append(h)
    a.axvline(1, color='k', ls=':', lw=0.7)
    a.set_ylim(H/1e3, 0); a.set_xlabel(r'$q_{app}/q_H$')
    a.set_title(name, fontsize=8)
    a.legend(handles=hs, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2,
             handlelength=1.2, labelspacing=0.2, columnspacing=0.8, fontsize=6)
ax[0].set_xlim(0.70, 1.02); ax[1].set_xlim(0.98, 1.42)
ax[0].set_ylabel('Depth below surface (km)')
ax[1].yaxis.set_ticklabels([])

# (c) surface heat flow as a function of signed rate, for several reference depths
a = ax[2]
vv = np.concatenate([-np.logspace(3.2, 0, 200), [0.0], np.logspace(0, 3.2, 200)])
for Hk, ls, lw in [(5, ':', 1.0), (10, '-', 1.6), (20, '--', 1.0)]:
    a.plot(vv, q_ratio(0, vv, Hk*1e3), color='k', lw=lw, ls=ls, label=f'$H$ = {Hk} km')
for v, c in zip(rates, cs):  a.plot(v,  q_ratio(0,  v, H), 'o', color=c, ms=3.8, mec='k', mew=0.4, zorder=5)
for v, c in zip(rates, ce):  a.plot(-v, q_ratio(0, -v, H), 'o', color=c, ms=3.8, mec='k', mew=0.4, zorder=5)
a.set_xscale('symlog', linthresh=1, linscale=0.4); a.set_yscale('log')
a.set_xlim(-1.6e3, 1.6e3); a.set_ylim(0.45, 2.2)
a.set_yticks([0.5, 0.7, 1, 1.4, 2.0]); a.set_yticklabels(['0.5', '0.7', '1', '1.4', '2'])
a.minorticks_off()
a.set_xticks([-1000, -100, -10, -1, 0, 1, 10, 100, 1000])
a.set_xticklabels(['-1000', '-100', '-10', '-1', '0', '1', '10', '100', '1000'], rotation=60, ha='right')
a.axhline(1, color='k', ls=':', lw=0.6); a.axvline(0, color='k', ls=':', lw=0.6)
a.set_xlabel('Burial rate $v$ (m/Ma; $-$ = erosion)'); a.set_ylabel(r'Surface $q_{app}/q_H$')
a.yaxis.set_label_position('right'); a.yaxis.tick_right()
a.set_title('(c) Surface ($z$ = 0)', fontsize=8)
a.legend(frameon=False, loc='upper right', fontsize=6, handlelength=1.8, labelspacing=0.2)
fig.tight_layout(w_pad=0.8)
fig.savefig('fig_sed_rates.pdf')