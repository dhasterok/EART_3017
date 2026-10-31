import numpy as np
G = 6.674e-11            # m^3 kg^-1 s^-2
MGAL = 1e5               # (m/s^2) -> mGal

def polygon_gz(xp, vx, vz, drho):
    """Vertical attraction (mGal) of an infinite horizontal body with polygonal cross-section.
    Singularity-free line-integral form:  g = 2 G drho  iint z/r^2 dA = -2 G drho  sum_edges  int ln r dx
    (Green's theorem; z positive down, observer at (x0, 0)).  vx, vz: vertices (m); xp: stations (m)."""
    xp = np.atleast_1d(np.asarray(xp, float))
    vx, vz = np.asarray(vx, float), np.asarray(vz, float)
    area = 0.5*np.sum(vx*np.roll(vz, -1) - np.roll(vx, -1)*vz)
    if area < 0: vx, vz = vx[::-1], vz[::-1]          # counter-clockwise in the (x, z) plane
    tot = np.zeros_like(xp)
    n = len(vx)
    for i in range(n):
        x1, z1 = vx[i] - xp, vz[i]
        x2, z2 = vx[(i+1) % n] - xp, vz[(i+1) % n]
        dx, dz = x2 - x1, z2 - z1
        if np.all(dx == 0.0):                          # vertical edge: dx = 0, contributes nothing
            continue
        Lq = dx*dx + dz*dz
        b, cross = x1*dx + z1*dz, x1*dz - z1*dx
        t0, q = -b/Lq, np.abs(cross)/Lq
        def F(s):
            s2q = s*s + q*q
            with np.errstate(divide='ignore', invalid='ignore'):
                lg = np.where(s2q > 0, s*np.log(s2q), 0.0)
            at = q*np.arctan2(s, q)                    # = 0 when q = 0, no division
            return 0.5*s*np.log(Lq) + 0.5*(lg - 2*s + 2*at)
        tot += dx*(F(1.0 - t0) - F(-t0))
    return -2*G*drho*tot*MGAL

def classic_talwani(xp, vx, vz, drho):
    """Talwani et al. (1959) in the form given by Blakely (1995, eq. 9.?). NO special-case handling:
    breaks for horizontal sides (a_i infinite), vertical sides (tan(phi) infinite), and when the
    observation point lies on the line containing a side."""
    xp = np.atleast_1d(np.asarray(xp, float)); out = np.zeros_like(xp)
    vx, vz = np.asarray(vx, float), np.asarray(vz, float)
    area = 0.5*np.sum(vx*np.roll(vz, -1) - np.roll(vx, -1)*vz)
    if area < 0: vx, vz = vx[::-1], vz[::-1]
    with np.errstate(all='ignore'):
        for k, x0 in enumerate(xp):
            X, Z = vx - x0, vz
            s = 0.0
            for i in range(len(X)):
                x1, z1, x2, z2 = X[i], Z[i], X[(i+1) % len(X)], Z[(i+1) % len(X)]
                phi = np.arctan2(z2 - z1, x2 - x1)
                th1, th2 = np.arctan2(z1, x1), np.arctan2(z2, x2)
                a = x2 - z2*(x2 - x1)/(z2 - z1)     # x-intercept of the line through the side
                s += a*np.sin(phi)*np.cos(phi)*(th1 - th2 + np.tan(phi)*np.log(
                    np.cos(th1)*(np.tan(th1) - np.tan(phi))/(np.cos(th2)*(np.tan(th2) - np.tan(phi)))))
            out[k] = 2*G*drho*s*MGAL
    return out

def cylinder_gz(xp, R, z0, drho):
    xp = np.asarray(xp, float)
    return 2*np.pi*G*drho*R**2*z0/(xp**2 + z0**2)*MGAL

def inscribed(N, R, z0, xc=0.0, equal_area=False):
    r = R*np.sqrt(2*np.pi/(N*np.sin(2*np.pi/N))) if equal_area else R
    a = 2*np.pi*np.arange(N)/N + np.pi/N
    return xc + r*np.cos(a), z0 + r*np.sin(a)

def pixels_gz(xp, xc, zc, dx, dz, drho):
    """Sum of exact rectangle responses; xc, zc: pixel centres (arrays), dx, dz: pixel size."""
    g = np.zeros(np.atleast_1d(xp).shape)
    for a, b in zip(xc, zc):
        g += polygon_gz(xp, [a-dx/2, a+dx/2, a+dx/2, a-dx/2], [b-dz/2, b-dz/2, b+dz/2, b+dz/2], drho)
    return g

def prism_gz(x0, y0, bounds, drho):
    """Plouff/Nagy (1966, 1976) vertical attraction (mGal) of a rectangular prism; observer at
    (x0, y0, 0), z down.  bounds = (x1,x2,y1,y2,z1,z2) in metres.  Terms of the form 0*ln(0) are set to 0."""
    xs, ys, zs = [np.array([bounds[0], bounds[1]]) - x0, np.array([bounds[2], bounds[3]]) - y0, np.array([bounds[4], bounds[5]])]
    g = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                x, y, z = xs[i], ys[j], zs[k]
                R = np.sqrt(x*x + y*y + z*z)
                mu = -(-1)**(i + j + k)      # = (-1)^(i+j+k) with indices counted from 1
                t1 = z*np.arctan2(x*y, z*R) if z != 0 else 0.0
                t2 = x*np.log(R + y) if (x != 0 and R + y > 0) else 0.0
                t3 = y*np.log(R + x) if (y != 0 and R + x > 0) else 0.0
                g += mu*(t1 - t2 - t3)
    return G*drho*g*MGAL
