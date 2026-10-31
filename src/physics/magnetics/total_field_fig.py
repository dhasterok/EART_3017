"""Figures for the 'From the Field to the Total-Field Anomaly' subsection.
Fig. 1  mag_fig_total_field : geometry, field of the body alone (B_x, B_z, |B|), total-field anomaly (exact vs linearized), error vs amplitude
Fig. 2  mag_fig_rtp         : observed total-field anomaly at two inclinations and the result of reduction to the pole
Body: 2-D dike (infinite along strike), closed-form field from rect_field (x north, z down; units mu0*M/2pi).
Profile along the magnetic meridian (A=0); induced magnetization M parallel to F."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.gridspec import GridSpec
from rect_figs import rect_field
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
POS='#c0392b'; NEG='#2471a3'; GRY='#555555'; BLU='#2471a3'; GRN='#1e8449'
F0=58000.0; Id=-65.0; w,z1,z2=0.5,1.0,9.0
x=np.linspace(-8,8,1601)
def setup(I_deg):
    I=np.radians(I_deg); Fh=np.array([np.cos(I),np.sin(I)])
    bx,bz=rect_field(x,w,z1,z2,M=tuple(Fh)); return Fh,bx,bz
def scaled(I_deg,peak):
    Fh,bx,bz=setup(I_deg); s=peak/np.abs(bx*Fh[0]+bz*Fh[1]).max(); Bx,Bz=s*bx,s*bz
    lin=Bx*Fh[0]+Bz*Fh[1]; exact=np.hypot(F0*Fh[0]+Bx,F0*Fh[1]+Bz)-F0
    return Fh,Bx,Bz,lin,exact
def arrow(a,x0,z0,dx,dz,c='k',lw=1.8,ms=12):
    a.add_patch(FancyArrowPatch((x0,z0),(x0+dx,z0+dz),arrowstyle='-|>',mutation_scale=ms,lw=lw,color=c,zorder=6))

# ======================= Figure 1 =======================
Fh,Bx,Bz,lin,ex=scaled(Id,8000.)
fig=plt.figure(figsize=(11.5,8.6)); gs=GridSpec(3,2,width_ratios=[2.1,1],height_ratios=[1.15,1,1],hspace=0.32,wspace=0.28)
ag=fig.add_subplot(gs[0,0]); ab=fig.add_subplot(gs[1,0],sharex=ag); at=fig.add_subplot(gs[2,0],sharex=ag)
# (a) geometry, same horizontal scale as the profiles
ag.axhline(0,color='k',lw=1.6); ag.add_patch(Rectangle((-w/2,z1),w,z2-z1,fc='0.8',ec='k',lw=1.1))
for xx in np.arange(-7,7.1,1.0): ag.plot(xx,-0.0,marker='v',color='k',ms=3.5,clip_on=False)
ag.text(7.9,-0.35,'survey line',ha='right',fontsize=8.5,color=GRY)
ag.text(0.55,5.0,'dike',fontsize=9.5,va='center'); ag.text(0.55,5.9,r'$w=0.5$',fontsize=8.5,color=GRY,va='center')
ag.annotate('',xy=(-1.3,z1),xytext=(-1.3,0),arrowprops=dict(arrowstyle='<->',lw=0.9,color=GRY)); ag.text(-1.4,0.5,r'$z_1$',ha='right',va='center',fontsize=9,color=GRY)
ag.annotate('',xy=(-1.3,z2),xytext=(-1.3,z1),arrowprops=dict(arrowstyle='<->',lw=0.9,color=GRY)); ag.text(-1.4,5.0,r'$z_2-z_1$',ha='right',va='center',fontsize=9,color=GRY)
# induced magnetization (parallel to F) inside the dike, and the Earth's field direction at the left
for zc in (3.0,5.0,7.0): arrow(ag,0.0-0.55*Fh[0],zc-0.55*Fh[1],1.1*Fh[0],1.1*Fh[1],c='k',lw=1.4,ms=10)
ag.text(0.55,7.6,r'$\mathbf{M}\parallel\mathbf{F}$',fontsize=9,va='center')
cx,cz=-6.2,5.2; ag.plot([cx-1.0,cx+1.0],[cz,cz],color='0.6',lw=0.8); arrow(ag,cx-1.0*Fh[0],cz-1.0*Fh[1],2.0*Fh[0],2.0*Fh[1],c=POS,lw=2.2,ms=14)
ag.text(cx,cz-1.75,r'$\hat{\mathbf{F}}$, $I=-65^\circ$',ha='center',fontsize=9,color=POS); ag.text(cx+1.15,cz+0.35,'N',fontsize=8,color=GRY)
ag.set_ylim(10,-0.9); ag.set_xlim(-8,8); ag.set_ylabel('depth (arbitrary units)'); ag.set_title('(a) Source geometry',fontsize=10); plt.setp(ag.get_xticklabels(),visible=False)
# (b) field of the body alone
ab.plot(x,Bx,color=BLU,lw=1.7,label=r'$B_x$ (north)'); ab.plot(x,Bz,color=GRN,lw=1.7,label=r'$B_z$ (down)'); ab.plot(x,np.hypot(Bx,Bz),color='k',lw=1.2,ls=':',label=r'$|\mathbf{B}|$')
ab.axhline(0,color='k',lw=0.6); ab.set_ylabel('anomaly field (nT)'); ab.set_title(r'(b) Field of the body alone, $\mathbf{B}$ (components a vector magnetometer would record)',fontsize=10); ab.legend(frameon=False,fontsize=9,ncol=1,loc='lower left'); plt.setp(ab.get_xticklabels(),visible=False)
# (c) total-field anomaly
at.plot(x,lin,'k',lw=1.8,label=r'$\hat{\mathbf{F}}\cdot\mathbf{B}$ (linearized)'); at.plot(x,ex,color=POS,lw=1.4,ls='--',label=r'$|\mathbf{F}+\mathbf{B}|-|\mathbf{F}|$ (exact)')
at.axhline(0,color='k',lw=0.6); at.set_ylabel(r'$\Delta T$ (nT)'); at.set_xlabel('distance along the magnetic meridian (north $\\rightarrow$), arbitrary units'); at.set_title(r'(c) Total-field anomaly, $\Delta T$ (peak 8000 nT)',fontsize=10); at.legend(frameon=False,fontsize=9,loc='lower right')
for a in (ag,ab,at): a.axvspan(-w/2,w/2,color='0.88',zorder=0)
# parameter box and (d) error
ap=fig.add_subplot(gs[0,1]); ap.axis('off')
ap.text(0,0.95,'Model',fontsize=10,weight='bold',va='top'); ap.text(0,0.78,'2-D dike, strike east--west\n'+r'$F=58\,000$ nT, $I=-65^\circ$, $D=0$'+'\n'+r'$\mathbf{M}\parallel\mathbf{F}$ (induced)'+'\nprofile along the magnetic meridian\n'+r'$z_1=1$, $z_2=9$, $w=0.5$',fontsize=9,va='top',linespacing=1.5)
ad=fig.add_subplot(gs[1:,1]); peaks=np.geomspace(10,2e4,40); err=[]; bnd=[]
for p in peaks:
    _,bx_,bz_,l,e=scaled(Id,p); err.append(np.abs(e-l).max()); bnd.append(np.hypot(bx_,bz_).max()**2/(2*F0))
ad.loglog(peaks,err,'k',lw=1.8,label='dike, computed'); ad.loglog(peaks,bnd,color=POS,ls='--',lw=1.2,label=r'bound $B_{\max}^2/2F$'); ad.axhline(1.0,color='0.5',ls=':',lw=1); ad.text(11,1.25,'1 nT',fontsize=8,color='0.35')
ad.set_xlabel('peak anomaly (nT)'); ad.set_ylabel('largest difference, exact $-$ linearized (nT)'); ad.set_title('(d) Error of the linearized anomaly',fontsize=10); ad.legend(frameon=False,fontsize=9,loc='upper left')
fig.savefig('mag_fig_total_field.pdf',bbox_inches='tight'); fig.savefig('mag_fig_total_field.png',dpi=130,bbox_inches='tight'); plt.close(fig)

# ======================= Figure 2: reduction to the pole =======================
N=2**16; L=800.; xx=(np.arange(N)-N//2)*L/N; k=2*np.pi*np.fft.fftfreq(N,d=L/N)
def dT_long(I_deg):
    I=np.radians(I_deg); F=np.array([np.cos(I),np.sin(I)]); bx,bz=rect_field(xx,w,z1,z2,M=tuple(F)); return bx*F[0]+bz*F[1]
def rtp(d,I_deg):
    I=np.radians(I_deg); Th=np.sin(I)+1j*np.cos(I)*np.sign(k)     # Theta_f = f_z + i f_x k_x/|k| (profile along the meridian)
    return np.real(np.fft.ifft(np.fft.fft(d)/Th**2))               # Theta_m = Theta_f for induced magnetization
sel=np.abs(xx)<=8; pole=rect_field(xx,w,z1,z2,M=(0,1))[1][sel]
fig,ax=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
cols={90:'k',-65:POS,-25:BLU,25:GRN}
for a,I in zip(ax[:2],[-65,-25]):
    d=dT_long(I)[sel]; a.plot(xx[sel],d,color=cols[I],lw=1.8); a.plot(xx[sel],pole,color='0.6',lw=1.0,ls=':')
    a.axhline(0,color='k',lw=0.6); a.axvspan(-w/2,w/2,color='0.88',zorder=0); a.set_title(fr'({"ab"[[-65,-25].index(I)]}) Observed, $I={I}^\circ$',fontsize=10); a.set_xlabel('distance along the magnetic meridian')
for I in (-65,-25):
    r=rtp(dT_long(I),I)[sel]; ax[2].plot(xx[sel],r,color=cols[I],lw=1.8,label=fr'RTP of $I={I}^\circ$ data')
ax[2].plot(xx[sel],pole,color='k',lw=1.0,ls=':',label='anomaly at the pole (exact)'); ax[2].axhline(0,color='k',lw=0.6); ax[2].axvspan(-w/2,w/2,color='0.88',zorder=0)
ax[2].set_title('(c) After reduction to the pole',fontsize=10); ax[2].set_xlabel('distance along the magnetic meridian'); ax[2].legend(frameon=False,fontsize=8.5,loc='upper right')
ax[0].set_ylabel(r'$\Delta T$ ($\mu_0M/2\pi$)'); ax[0].text(0.03,0.04,'dotted: anomaly at the pole',transform=ax[0].transAxes,fontsize=8,color=GRY)
plt.tight_layout(); plt.savefig('mag_fig_rtp.pdf'); plt.savefig('mag_fig_rtp.png',dpi=130); plt.close()
for I in (-65,-25):
    r=rtp(dT_long(I),I)[sel]; print(I,'RTP vs exact pole anomaly, max rel diff %.1e'%(np.abs(r-pole).max()/np.abs(pole).max()))
