"""Forward modeling a horizontal infinite cylinder three ways: analytic, Talwani polygon, pixels.
Also compares the 2-D cylinder response with a 3-D sphere at the same depth.
Uses the singularity-free line-integral form of the Talwani polygon (talwani.py)."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from talwani import *

R, z0, drho = 1000., 2000., 300.                    # m, m, kg/m^3
x = np.linspace(-8000, 8000, 801)
ga = cylinder_gz(x, R, z0, drho); pk = ga.max()

def pix(m):
    d = R/m; c = (np.arange(-m, m) + 0.5)*d
    X, Z = np.meshgrid(c, c); k = X**2 + Z**2 <= R**2
    return d, X[k], z0 + Z[k]

fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.6)); ax = ax.ravel()
# (a) geometry
a = ax[0]; a.add_patch(Circle((0, z0/1e3), R/1e3, fc='0.85', ec='k', lw=1.2, label='cylinder'))
vx, vz = inscribed(8, R, z0, equal_area=True)
a.add_patch(Polygon(np.c_[vx/1e3, vz/1e3], fc='none', ec='C3', lw=1.5, label='polygon, $N=8$'))
d, xc, zc = pix(4)
for p, q in zip(xc, zc): a.add_patch(Rectangle(((p-d/2)/1e3, (q-d/2)/1e3), d/1e3, d/1e3, fc='none', ec='C0', lw=0.5))
a.plot([], [], color='C0', lw=0.8, label='pixels, $R/\\Delta=4$')
a.set_xlim(-2.2, 2.2); a.set_ylim(3.5, 0.3); a.set_aspect('equal'); a.set_xlabel('x (km)'); a.set_ylabel('depth (km)')
a.legend(fontsize=7, frameon=False, loc='lower right'); a.set_title('(a) models of the same cylinder', fontsize=9, loc='left')
# (b) responses
gp = polygon_gz(x, vx, vz, drho); gx = pixels_gz(x, xc, zc, d, d, drho)
b = ax[1]; b.plot(x/1e3, ga, 'k', lw=1.6, label='analytic'); b.plot(x/1e3, gp, 'C3--', lw=1.2, label='polygon, $N=8$')
b.plot(x/1e3, gx, 'C0:', lw=1.4, label='pixels, $R/\\Delta=4$')
b.set_xlabel('x (km)'); b.set_ylabel('$g_z$ (mGal)'); b.legend(fontsize=7, frameon=False)
b.set_title('(b) vertical attraction', fontsize=9, loc='left')
# (c) convergence
c = ax[2]
Ns = np.array([4, 6, 8, 12, 16, 24, 32, 48, 64, 128])
ei = [np.abs(polygon_gz(x, *inscribed(N, R, z0), drho) - ga).max()/pk*100 for N in Ns]
ee = [np.abs(polygon_gz(x, *inscribed(N, R, z0, equal_area=True), drho) - ga).max()/pk*100 for N in Ns]
ms = [2, 3, 4, 6, 8, 12, 16]; npx, ep = [], []
for m in ms:
    dd, xx, zz = pix(m); npx.append(len(xx)); ep.append(np.abs(pixels_gz(x, xx, zz, dd, dd, drho) - ga).max()/pk*100)
c.loglog(Ns, ei, 'C3o-', ms=3, label='polygon, inscribed')
ee = np.array(ee); ok = ee > 1e-3
c.loglog(Ns[ok], ee[ok], 'C1s-', ms=3, label='polygon, equal area')
c.annotate('equal-area polygons:\n< 0.001% for $N\\geq 12$', (12, 1.2e-3), fontsize=7, color='C1')
c.loglog(npx, ep, 'C0^-', ms=3, label='pixels')
c.set_xlabel('number of vertices / pixels'); c.set_ylabel('max error (% of peak)'); c.legend(fontsize=7, frameon=False, loc='upper right')
c.set_ylim(5e-4, 80)
c.set_title('(c) error vs model size', fontsize=9, loc='left')
# (d) 2-D vs 3-D
dd_ = ax[3]; xz = x/z0
g2 = 1/(1 + xz**2); g3 = (1 + xz**2)**-1.5
dd_.plot(xz, g2, 'k', lw=1.4, label='2-D cylinder'); dd_.plot(xz, g3, 'C2', lw=1.4, label='3-D sphere')
dd_.axhline(0.5, color='0.7', lw=0.6); dd_.set_xlim(-5, 5)
dd_.set_xlabel('x / z'); dd_.set_ylabel('normalized $g_z$'); dd_.legend(fontsize=7, frameon=False)
dd_.set_title('(d) 2-D versus 3-D at the same depth', fontsize=9, loc='left')
plt.tight_layout(); plt.savefig('forward_cylinder_demo.pdf'); plt.savefig('forward_cylinder_demo.png', dpi=110)
print('analytic peak %.3f mGal' % pk)
print('N=8 polygon equal-area max err %.4f%%, inscribed %.1f%%' % (np.abs(gp-ga).max()/pk*100, np.abs(polygon_gz(x,*inscribed(8,R,z0),drho)-ga).max()/pk*100))
print('pixels R/dx=4: %d pixels, max err %.1f%% of peak' % (len(xc), np.abs(gx-ga).max()/pk*100))
print('convergence (N, inscribed %, equal-area %):', list(zip(Ns, np.round(ei,3), np.round(ee,4))))
print('pixels (n, %):', list(zip(npx, np.round(ep,2))))
print('FWHM/z: 2-D %.3f, 3-D %.3f' % (2.0, 2*np.sqrt(2**(2/3)-1)))
