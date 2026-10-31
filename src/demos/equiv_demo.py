import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
G=6.674e-11; MG=1e5
rng=np.random.default_rng(7)

# truth: two horizontal cylinders (2-D), z positive down; obs plane z (m)
cyl=[(-3000.,1500.,600.,300.),(4000.,3000.,1200.,300.)]   # xc, z0, R, drho
def truth(x,z=0.0):
    g=np.zeros_like(x)
    for xc,z0,R,dr in cyl:
        zc=z0-z                      # depth of axis below observation level
        g+=2*np.pi*G*dr*R**2*zc/((x-xc)**2+zc**2)
    return g*MG

# irregular stations with a gap
xs=np.sort(rng.uniform(-12000,12000,70)); xs=xs[~((xs>6500)&(xs<8500))]
sig=0.03
dobs=truth(xs)+rng.normal(0,sig,xs.size)
dx=np.mean(np.diff(xs))
xg=np.linspace(-9000,9000,361)            # evaluation grid (inside data)

def kern(xo,zo,xe,ze):                     # line mass: g = 2G (ze-zo)/r^2 per unit lambda
    dxm=xo[:,None]-xe[None,:]; dz=ze-zo
    return 2*G*dz/(dxm**2+dz**2)*MG

def fit(d_depth,mu_rel=1e-3,pad=1.0):
    xe=np.arange(xs.min()-pad*d_depth, xs.max()+pad*d_depth+1e-6, dx)
    K=kern(xs,0.0,xe,d_depth)
    s=np.linalg.svd(K,compute_uv=False)
    mu=mu_rel*s[0]**2
    a=np.linalg.solve(K.T@K+mu*np.eye(xe.size),K.T@dobs)
    return xe,a,s

ratios=np.array([0.25,0.5,1,2,3,5,8,12,20,40])
err=[];cond=[]
for r in ratios:
    xe,a,s=fit(r*dx)
    err.append(np.sqrt(np.mean((kern(xg,0.0,xe,r*dx)@a-truth(xg))**2)))
    cond.append(s[0]/s[-1])
err=np.array(err); print("dx",dx); 
for r,e,c in zip(ratios,err,cond): print(f"d/dx={r:5.2f} rms err={e:.4f} cond={c:.1e}")
rbest=ratios[np.argmin(err)]
xe,a,s=fit(3*dx)
print("chosen d/dx=3, sigma",sig)

fig,ax=plt.subplots(1,3,figsize=(15,4.2))
ax[0].plot(xg/1e3,truth(xg),'k',lw=2,label='true')
ax[0].plot(xs/1e3,dobs,'o',ms=3,color='tab:red',label='stations (noisy)')
ax[0].plot(xg/1e3,kern(xg,0.0,xe,3*dx)@a,color='tab:blue',label='equivalent-source fit')
ax[0].axvspan(6.5,8.5,color='0.9'); ax[0].set_xlabel('x (km)'); ax[0].set_ylabel('g (mGal)'); ax[0].legend(fontsize=8); ax[0].set_title('(a) Gridding irregular stations')
ax[1].loglog(ratios,err,'o-',color='tab:blue'); ax[1].axhline(sig,color='0.5',ls='--'); ax[1].text(0.3,sig*1.1,'noise level',color='0.4',fontsize=8)
ax[1].set_xlabel('source depth / station spacing'); ax[1].set_ylabel('rms error vs truth (mGal)'); ax[1].set_title('(b) Choice of source depth')
for h,c,l in [(1000,'tab:green','up 1 km'),(-500,'tab:purple','down 0.5 km')]:
    # observation level z=-h (h>0 up)
    z=-h
    ax[2].plot(xg/1e3,truth(xg,z),color=c,lw=2,label=l+' (true)')
    ax[2].plot(xg/1e3,kern(xg,z,xe,3*dx)@a,'--',color='k',lw=1)
ax[2].plot(xg/1e3,truth(xg),color='0.6',lw=1,label='surface')
ax[2].plot([],[],'--k',lw=1,label='equivalent-source')
ax[2].set_xlabel('x (km)'); ax[2].set_title('(c) Continuation from the same sources'); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig('forward_equiv_demo.pdf'); plt.savefig('forward_equiv_demo.png',dpi=150)

# continuation errors
for h in [1000,2000,-500,-900]:
    z=-h; e=np.sqrt(np.mean((kern(xg,z,xe,3*dx)@a-truth(xg,z))**2)); print("h",h,"rms",round(e,4),"signal rms",round(np.sqrt(np.mean(truth(xg,z)**2)),3))
# Fourier check: layer of surface density at depth d: gz = 2 pi G sigma e^{-k d}(3-D); 2-D line masses: ghat=2piG*lam_hat*e^{-|k|d}
print("2pi G*2670*1e5 =",2*np.pi*G*2670*1e5)
