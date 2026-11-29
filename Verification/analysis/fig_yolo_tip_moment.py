"""Figure: the YOLO mask of one cell measured two ways - tip-to-tip (L_pred_px, w_pred_px -> p_fitted_tip_to_tip)
and moment ellipse (reference_L/w_moment_px -> p_pred_image).

Run from the repository root:  python analysis/fig_yolo_tip_moment.py
Output: results/verification_640/figures/
"""
import os, numpy as np, cv2
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
from ultralytics import YOLO
from skimage.measure import regionprops
from scipy.special import gamma
from scipy.optimize import brentq
import os
os.makedirs('results/verification_640/figures', exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
from matplotlib import font_manager as fm
for _f in ["/usr/share/fonts/opentype/tlwg/Loma.otf", "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf"]:
    try: fm.fontManager.addfont(_f)
    except Exception: pass
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "Loma", "DejaVu Sans"]   # Thai labels (Windows / Linux)
D='data/Verification_Images_20_Shared_p'; IMG='verification_shared_p_01.png'; CID=28
img=cv2.imread(f'{D}/images/{IMG}')
inst=cv2.imread(f'{D}/instance_masks/{IMG[:-4]}_instances.png',-1); inst=inst[...,0] if inst.ndim==3 else inst
g=inst==CID
r=YOLO('models/best_640.pt').predict(img,imgsz=640,conf=0.6,retina_masks=True,verbose=False)[0]
pm=[m>0.5 for m in r.masks.data.cpu().numpy()]
import sys, pandas as pd; sys.path.insert(0, D + "/source")
from phantom_geometry import p_fit
def _img_p(kind):
    vals=[]
    for m in pm:
        if not m.any(): continue
        a=int(m.sum())
        if kind=="moment":
            q=regionprops(m.astype(np.uint8))[0]; vals.append(q.axis_major_length*q.axis_minor_length/a)
        else:
            yy_,xx_=np.nonzero(m); z_=np.c_[xx_,yy_].astype(float); z_-=z_.mean(0); _,v_=np.linalg.eigh(z_.T@z_)
            pu_,pv_=z_@v_[:,1],z_@v_[:,0]; vals.append((np.ptp(pu_)+1)*(np.ptp(pv_)+1)/a)
    return float(p_fit(vals)[0])
P_TIP, P_MOM = _img_p("tip"), _img_p("moment")
P_TRUE = float(pd.read_csv(f"{D}/ground_truth_images.csv").set_index("image").loc[IMG,"p_true_image"])
y=max(pm,key=lambda p:(p&g).sum()/(p|g).sum())
cfun=lambda p: np.sqrt(np.pi)/2*gamma(p+1)/gamma(p+1.5)
pof=lambda c: brentq(lambda p:cfun(p)-c,.01,8)
cy,cx=regionprops(y.astype(np.uint8))[0].centroid
R=42; y0,x0=int(cy)-R,int(cx)-R; S=(slice(y0,y0+2*R),slice(x0,x0+2*R))
A=int(y.sum())
yy,xx=np.nonzero(y); z=np.c_[xx+.5,yy+.5]; ctr=z.mean(0); z0=z-ctr
_,v=np.linalg.eigh(z0.T@z0); a,b=v[:,1],v[:,0]
pu,pv=z0@a,z0@b
Lt=pu.max()-pu.min()+1; wt=pv.max()-pv.min()+1
q=regionprops(y.astype(np.uint8))[0]; Lm,wm=q.axis_major_length,q.axis_minor_length
c0=ctr-[x0,y0]
fig,axs=plt.subplots(1,2,figsize=(14,7.6))
def base(ax,t):
    ax.imshow(img[S][...,::-1])
    ov=np.zeros((2*R,2*R,4)); ov[y[S]]=(.84,.15,.16,.35); ax.imshow(ov)
    ax.contour(y[S],[.5],colors=['#d62728'],linewidths=1.8)
    ax.contour(g[S],[.5],colors=['#1f77b4'],linewidths=1.2,linestyles='dashed')
    ax.set_title(t,fontsize=14,fontweight='bold'); ax.set_xticks([]); ax.set_yticks([])
# tip-to-tip
base(axs[0],'YOLO วัดแบบปลายถึงปลาย  (L_pred_px, w_pred_px)')
umin,umax=pu.min()-.5,pu.max()+.5; vmin,vmax=pv.min()-.5,pv.max()+.5
box=[c0+a*u_+b*v_ for u_,v_ in [(umin,vmin),(umax,vmin),(umax,vmax),(umin,vmax)]]
axs[0].add_patch(Polygon(box,fill=False,ec='purple',lw=1.8,ls=':'))
iu=np.argmax(pu); il=np.argmin(pu)
vm=(vmin+vmax)/2
axs[0].annotate('',c0+a*umax+b*vm,c0+a*umin+b*vm,arrowprops=dict(arrowstyle='<->',color='#D85A30',lw=2.5))
axs[0].annotate('',c0+b*vmax,c0+b*vmin,arrowprops=dict(arrowstyle='<->',color='#712B13',lw=2.5))
ct=A/(Lt*wt)
axs[0].text(.02,.02,f'ยาว (ปลายสุด-ปลายสุด) = {Lt:.1f} px\nกว้าง (กว้างสุด) = {wt:.1f} px\n'
            f'เต็มกรอบ c = {A} ÷ ({Lt:.1f}×{wt:.1f}) = {ct:.3f}\np เซลล์นี้ ≈ {pof(ct):.2f}   (ทั้งภาพ: p_fitted_tip_to_tip = {P_TIP:.2f})',
            transform=axs[0].transAxes,fontsize=11.5,bbox=dict(fc='white',ec='#D85A30',alpha=.92))
# moment
base(axs[1],'YOLO วัดแบบวงรี regionprops  (reference_L/w_moment_px)')
o=q.orientation; uL=np.array([np.sin(o),np.cos(o)]); uW=np.array([np.cos(o),-np.sin(o)]); cc=np.array([q.centroid[1]-x0,q.centroid[0]-y0])
axs[1].add_patch(Ellipse(cc,wm,Lm,angle=-np.degrees(o),fill=False,ec='white',ls='--',lw=2))
axs[1].annotate('',cc+uL*Lm/2,cc-uL*Lm/2,arrowprops=dict(arrowstyle='<->',color='#1D9E75',lw=2.5))
axs[1].annotate('',cc+uW*wm/2,cc-uW*wm/2,arrowprops=dict(arrowstyle='<->',color='#085041',lw=2.5))
cm=A/(Lm*wm)
axs[1].text(.02,.02,f'ยาว (แกนยาววงรี) = {Lm:.1f} px\nกว้าง (แกนสั้นวงรี) = {wm:.1f} px\n'
            f'เต็มกรอบ c = {A} ÷ ({Lm:.1f}×{wm:.1f}) = {cm:.3f}\np เซลล์นี้ ≈ {pof(cm):.2f}   (ทั้งภาพ: p_pred_image = {P_MOM:.2f})',
            transform=axs[1].transAxes,fontsize=11.5,bbox=dict(fc='white',ec='#1D9E75',alpha=.92))
fig.suptitle(f'mask ของ YOLO ตัวเดียวกัน วัด 2 แบบ  ({IMG}, cell_id {CID})   เส้นแดง = YOLO, เส้นประน้ำเงิน = GT (p_true_image = {P_TRUE:.2f})',fontsize=13.5)
plt.tight_layout(); out='results/verification_640/figures/YOLO_tip_vs_moment_cell28.png'; plt.savefig(out,dpi=130,bbox_inches='tight'); print(out,Lt,wt,Lm,wm)
