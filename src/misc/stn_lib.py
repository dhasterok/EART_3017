import numpy as np
from scipy.special import k0
def R(A,B): return np.hypot(A[:,None,0]-B[None,:,0],A[:,None,1]-B[None,:,1])
def k_tp(r,s):
    with np.errstate(all='ignore'): v=r**2*np.log(r)
    return np.where(r==0,0.0,v)
def k_tn(r,s):
    z=s*r
    with np.errstate(all='ignore'): v=np.log(z)+k0(z)
    return np.where(r==0,np.log(2)-np.euler_gamma,v)
def k_mat(r,s):
    q=np.sqrt(5)*r/s; return (1+q+q*q/3)*np.exp(-q)
def k_es(r,s): return s**3/(r*r+s*s)**1.5
METH={'minimum curvature':(k_tp,[1.0],True),
      'spline in tension':(k_tn,[4,16,64],True),
      'kriging':(k_mat,[0.04,0.08,0.16,0.32,0.64],False),
      'equivalent sources':(k_es,[0.01,0.02,0.04,0.08,0.16,0.32],False)}
MUS=10.0**np.arange(-8,0.1,2)       # 5 values
def _pm(Xn): return np.c_[np.ones(len(Xn)),Xn]
def tune(Xn,y,kf,shapes,poly):
    """choose (shape,mu) by closed-form LOO on normalized coords Xn (n,2); y standardized"""
    n=len(y); Rm=R(Xn,Xn); best=(1e99,None,None)
    Pm=_pm(Xn)
    for s in shapes:
        K0=kf(Rm,s)
        for mu in MUS:
            K=K0+mu*np.eye(n)
            try:
                if poly:
                    M=np.zeros((n+3,n+3)); M[:n,:n]=K; M[:n,n:]=Pm; M[n:,:n]=Pm.T
                    Mi=np.linalg.inv(M); c=Mi@np.r_[y,0,0,0]; e=np.sqrt(np.mean((c[:n]/np.diag(Mi)[:n])**2))
                else:
                    Ki=np.linalg.inv(K); c=Ki@y; e=np.sqrt(np.mean((c/np.diag(Ki))**2))
            except np.linalg.LinAlgError: continue
            if e<best[0]: best=(e,s,mu)
    return best
def fit_predict(Xn,y,Xe,kf,s,mu,poly):
    n=len(y); K=kf(R(Xn,Xn),s)+mu*np.eye(n); Ke=kf(R(Xe,Xn),s)
    if poly:
        Pm=_pm(Xn); M=np.zeros((n+3,n+3)); M[:n,:n]=K; M[:n,n:]=Pm; M[n:,:n]=Pm.T
        c=np.linalg.solve(M,np.r_[y,0,0,0]); return Ke@c[:n]+_pm(Xe)@c[n:]
    return Ke@np.linalg.solve(K,y)
def grid_method(P,v,Xe,L,name):
    """detrend plane, standardize, tune by LOO, predict at Xe (km coords); returns pred, params"""
    kf,shapes,poly=METH[name]
    A=np.c_[np.ones(len(P)),P/L]; cf=np.linalg.lstsq(A,v,rcond=None)[0]; r=v-A@cf; sd=r.std()+1e-12
    e,s,mu=tune(P/L,r/sd,kf,shapes,poly)
    pred=fit_predict(P/L,r/sd,Xe/L,kf,s,mu,poly)*sd+np.c_[np.ones(len(Xe)),Xe/L]@cf
    return pred,(s,mu,e*sd)
