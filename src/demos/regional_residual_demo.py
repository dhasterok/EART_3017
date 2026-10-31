"""Regional-residual separation on a synthetic profile (gravity chapter demo).

Truth: a broad, deep, low-density body (the regional) plus a small shallow dense
body (the target), plus noise.  We try three ways of estimating the regional:
  1. least-squares polynomial of order n
  2. Gaussian low-pass filter with cutoff wavelength lam_c
  3. upward continuation by h
and compare each residual (data - regional) with the true target anomaly.
Conventions follow the chapter: z positive down, g_z positive for positive
density contrast, source primed / observer unprimed.
"""
import numpy as np
import matplotlib.pyplot as plt

G = 6.6743e-11
mGal = 1e5                                    # m/s^2 -> mGal

def sphere_gz(x, z, R, drho):
    """Vertical gravity (mGal) of a buried sphere, centre depth z, radius R."""
    m = 4.0/3.0*np.pi*R**3*drho
    return G*m*z/(x**2 + z**2)**1.5*mGal

# ---- synthetic data --------------------------------------------------------
dx = 250.0                                    # station spacing (m)
x  = np.arange(-30e3, 30e3 + dx, dx)          # 60 km profile
target   = sphere_gz(x - 2e3, 1.0e3, 0.6e3, +400.0)    # shallow, dense, ~2.4 mGal
regional = sphere_gz(x + 5e3, 15e3,  8.0e3, -150.0)    # deep, broad, low density
rng = np.random.default_rng(1)
g = target + regional + 0.03*rng.standard_normal(x.size)

# ---- three regional estimates ----------------------------------------------
def poly_regional(x, g, n):
    xs = x/x.max()                            # scale for conditioning
    return np.polyval(np.polyfit(xs, g, n), xs)

def fft_filter(g, dx, H, pad=256):
    """Apply a wavenumber-domain filter H(k) with reflected padding."""
    gp = np.pad(g, pad, mode='reflect')
    k = 2*np.pi*np.fft.fftfreq(gp.size, d=dx)             # rad/m
    out = np.fft.ifft(np.fft.fft(gp)*H(np.abs(k))).real
    return out[pad:-pad]

lam_c = 20e3                                  # Gaussian cutoff wavelength (m)
kc = 2*np.pi/lam_c
reg_gauss = fft_filter(g, dx, lambda k: np.exp(-0.5*(k/kc)**2))

h_up = 5e3                                    # upward continuation height (m)
reg_up = fft_filter(g, dx, lambda k: np.exp(-k*h_up))

regs = {
    'polynomial, n = 1': poly_regional(x, g, 1),
    'polynomial, n = 2': poly_regional(x, g, 2),
    'polynomial, n = 8': poly_regional(x, g, 8),
    'polynomial, n = 30': poly_regional(x, g, 30),
    'Gaussian low-pass, $\\lambda_c$ = 20 km': reg_gauss,
    'upward continued 5 km': reg_up,
}

print(f'{"method":40s} RMS error of residual (mGal), recovered target peak')
for name, r in regs.items():
    resid = g - r
    print(f'{name:40s} {np.sqrt(np.mean((resid-target)**2)):.3f}   peak {resid.max():.2f} mGal')
print('target peak %.2f mGal, regional range %.1f to %.1f mGal'
      % (target.max(), regional.min(), regional.max()))

# ---- figure ----------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
xk = x/1e3
ax[0].plot(xk, g, 'k', lw=1.4, label='observed')
ax[0].plot(xk, regional, color='0.6', lw=3, label='true regional')
for (name, r), c in zip(regs.items(), ['C0','C1','C3','C5','C2','C4']):
    ax[0].plot(xk, r, color=c, lw=1.2, label=name)
ax[0].set_ylabel('gravity (mGal)')
ax[0].legend(fontsize=7, ncol=2, frameon=False)
ax[0].set_title('(a) data and estimated regional fields', fontsize=9, loc='left')

ax[1].plot(xk, target, color='0.6', lw=3, label='true target')
for (name, r), c in zip(regs.items(), ['C0','C1','C3','C5','C2','C4']):
    ax[1].plot(xk, g - r, color=c, lw=1.2, label=name)
ax[1].set_ylabel('residual (mGal)'); ax[1].set_xlabel('x (km)')
ax[1].set_title('(b) residual = data - regional', fontsize=9, loc='left')
ax[1].set_ylim(-3, 4)
plt.tight_layout()
plt.savefig('regional_residual_demo.pdf')
plt.savefig('regional_residual_demo.png', dpi=160)
plt.show()
# ---- numbers quoted in the text --------------------------------------------
print('\nupward continuation attenuation exp(-2*pi*h/lambda):')
for hl in [0.1, 0.16, 0.25, 0.5, 1.0]:
    print(f'  h/lambda = {hl:4.2f}: {np.exp(-2*np.pi*hl):.3f}')
print('downward amplification exp(+2*pi*h/lambda):')
for hl in [0.1, 0.25, 0.5, 1.0]:
    print(f'  h/lambda = {hl:4.2f}: {np.exp(2*np.pi*hl):.1f}')
print('sphere peak ratio, z=500 m continued up 500 m: %.3f' % ((500/1000)**2))
print('SH wavelength 2*pi*R/sqrt(l(l+1)) [km]:',
      {l: round(2*np.pi*6371/np.sqrt(l*(l+1))) for l in (2, 20, 100, 720)})
