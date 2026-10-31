import numpy as np, matplotlib, itertools, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import k0
G=6.674e-11; MG=1e5
L=40000.                                   # domain 40 km
# --- truth: three buried spheres (z down, obs plane z=zo)
sph=[(12000,10000,3000,1800,300.),(28000,22000,5000,2800,300.),(18000,32000,3500,2200,300.)]
def gz(x,y,zo=0.0,dz=False):
    out=np.zeros_like(x)
    for xc,yc,z0,R,dr in sph:
        M=4/3*np.pi*R**3*dr; z=z0-zo
        r2=(x-xc)**2+(y-yc)**2+z**2
        if dz:   # d g/d z_obs (z down): g=GMz/r^3 with z=z0-zo  -> dg/dzo = -dg/dz
            out+= -G*M*(1/r2**1.5-3*z**2/r2**2.5)
        else: out+=G*M*z/r2**1.5
    return out*MG
def run(seed,verbose=False):
    global P,n,d,dn,dmean,dstd,Pn,Gn,Tg,Tdz,Tuc,sl,XX,YY,ng,sig
    rng=np.random.default_rng(seed)
    # stations: scattered + two clustered "tracks", gap disc
    pts=rng.uniform(0,L,(170,2))
    t=rng.uniform(0,1,60); trk1=np.c_[t*L, 8000+6000*t+rng.normal(0,300,60)]
    t=rng.uniform(0,1,50); trk2=np.c_[22000+rng.normal(0,300,50), t*L]
    P=np.vstack([pts,trk1,trk2]); P=P[(P.min(1)>=0)&(P.max(1)<=L)]
    gap=(np.hypot(P[:,0]-31000,P[:,1]-9000)<5500)|(np.hypot(P[:,0]-8000,P[:,1]-30000)<3500)
    P=P[~gap]; n=len(P); sig=0.02
    d=gz(P[:,0],P[:,1])+rng.normal(0,sig,n)
    print("stations",n,"mean spacing km",np.sqrt(L**2/n)/1e3)
    # evaluation grid 64x64
    ng=64; xg=(np.arange(ng)+0.5)*L/ng; XX,YY=np.meshgrid(xg,xg)
    Tg=gz(XX,YY); Tdz=gz(XX,YY,dz=True); hUC=1000.; Tuc=gz(XX,YY,zo=-hUC)
    Pn=P/L; Gn=np.c_[XX.ravel(),YY.ravel()]/L
    dmean,dstd=d.mean(),d.std()
    dn=(d-dmean)/dstd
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
    meth={'thin plate (min. curvature)':(k_tp,[1.0],True),
          'spline in tension':(k_tn,[2,4,8,16,32,64],True),
          'kriging (Matern 5/2)':(k_mat,[0.05,0.1,0.2,0.4,0.8],True),
          'equivalent sources':(k_es,[0.01,0.02,0.03,0.045,0.07,0.1,0.15,0.25],False)}
    mus=10.0**np.arange(-9,1.1,1)
    def solve(kf,s,mu,poly,Xe,y):
        K=kf(R(Pn,Pn),s)+mu*np.eye(n)
        if poly:
            Pm=np.c_[np.ones(n),Pn]; A=np.zeros((n+3,n+3)); A[:n,:n]=K; A[:n,n:]=Pm; A[n:,:n]=Pm.T
            c=np.linalg.solve(A,np.r_[y,0,0,0]); 
            Ke=kf(R(Xe,Pn),s); return Ke@c[:n]+np.c_[np.ones(len(Xe)),Xe]@c[n:], A
        c=np.linalg.solve(K,y); return kf(R(Xe,Pn),s)@c, K
    def loo(kf,s,mu,poly):
        K=kf(R(Pn,Pn),s)+mu*np.eye(n)
        if poly:
            Pm=np.c_[np.ones(n),Pn]; A=np.zeros((n+3,n+3)); A[:n,:n]=K; A[:n,n:]=Pm; A[n:,:n]=Pm.T
            Ai=np.linalg.inv(A); c=Ai@np.r_[dn,0,0,0]; return np.sqrt(np.mean((c[:n]/np.diag(Ai)[:n])**2))
        Ai=np.linalg.inv(K); c=Ai@dn; return np.sqrt(np.mean((c/np.diag(Ai))**2))
    # FFT operators on gridded field (reflect pad, 2-D)
    def fftop(F,kind,h=0.0):
        pad=32; Fp=np.pad(F,pad,mode='reflect')
        N=Fp.shape[0]; dxg=L/ng
        k=2*np.pi*np.fft.fftfreq(N,dxg); KX,KY=np.meshgrid(k,k); kk=np.hypot(KX,KY)
        H=kk if kind=='dz' else np.exp(-kk*h)
        out=np.fft.ifft2(np.fft.fft2(Fp)*H).real
        return out[pad:-pad,pad:-pad]
    sl=slice(int(0.1*ng),int(0.9*ng))
    def rms(a,b): return np.sqrt(np.mean((a[sl,sl]-b[sl,sl])**2))
    res={}; fields={}
    for name,(kf,shapes,poly) in meth.items():
        best=(1e9,)
        for s in shapes:
            for mu in mus:
                try: e=loo(kf,s,mu,poly)
                except np.linalg.LinAlgError: continue
                if e<best[0]: best=(e,s,mu)
        e,s,mu=best
        pred,_=solve(kf,s,mu,poly,Gn,dn); F=(pred*dstd+dmean).reshape(ng,ng)
        fields[name]=F
        res[name]=dict(shape=s,mu=mu,loo=e*dstd,g=rms(F,Tg),dz=rms(fftop(F,'dz'),Tdz),uc=rms(fftop(F,'uc',hUC),Tuc))
        print(f"{name:30s} shape={s:<7} mu={mu:.0e} LOO={e*dstd:.4f}  rms g={res[name]['g']:.4f}  dz={res[name]['dz']*1e3:.3f} uGal/m?  uc={res[name]['uc']:.4f}")
    print("signal rms: g",np.sqrt(np.mean(Tg[sl,sl]**2)),"dz",np.sqrt(np.mean(Tdz[sl,sl]**2)),"uc",np.sqrt(np.mean(Tuc[sl,sl]**2)))


    return res,fields,P,Tg,Tdz

if __name__=="__main__":
    allr=[]
    for seed in range(8):
        r,f,Pp,Tg_,Tdz_=run(seed)
        allr.append(r)
        if seed==0: F0=(f,Pp,Tg_,Tdz_,r)
        print(seed,{k:(round(v['g'],3),round(v['dz']*1e3,3)) for k,v in r.items()},flush=True)
    names=list(allr[0])
    for key,lab in [('g','rms g (mGal)'),('dz','rms dg/dz (mGal/km)'),('uc','rms UC 1 km (mGal)')]:
        sc=1e3 if key=='dz' else 1
        M=np.array([[r[nm][key]*sc for nm in names] for r in allr])
        print(lab,"mean",M.mean(0).round(4),"sd",M.std(0).round(4),"wins",np.bincount(M.argmin(1),minlength=4))
    np.save('allres.npy',allr,allow_pickle=True)
    f,Pp,Tg_,Tdz_,res=F0
    P=Pp
