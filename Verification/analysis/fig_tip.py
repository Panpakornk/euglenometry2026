"""Figure: ground-truth mask of one cell measured two ways - tip-to-tip (L_true_px, w_true_px; pairs with p_true)
and moment ellipse (reference_L/w_moment_px; pairs with reference_p_fitted).

Run from the repository root:  python analysis/fig_tip.py
Output: results/verification_640/figures/
"""
import numpy as np, cv2, pandas as pd
from skimage.measure import regionprops
import os
os.makedirs('results/verification_640/figures', exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib import font_manager as fm
for _f in ["/usr/share/fonts/opentype/tlwg/Loma.otf", "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf"]:
    try: fm.fontManager.addfont(_f)
    except Exception: pass
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "Loma", "DejaVu Sans"]   # Thai labels (Windows / Linux)
D='data/Verification_Images_20_Shared_p'; CID=28
inst=cv2.imread(D+'/instance_masks/verification_shared_p_01_instances.png',-1); inst=inst[...,0] if inst.ndim==3 else inst
r=pd.read_csv(D+'/ground_truth_cells.csv').query('image_id==1 and cell_id==@CID').iloc[0]
m=inst==CID; q=regionprops(m.astype(np.uint8))[0]
cy,cx=q.centroid; R=40; y0,x0=int(cy)-R,int(cx)-R; crop=m[y0:y0+2*R,x0:x0+2*R]
yy,xx=np.nonzero(m); t=np.deg2rad(r.theta_degrees)
ul=np.array([np.cos(t),-np.sin(t)]); vl=np.array([np.sin(t),np.cos(t)])   # image coords (y down)
z=np.c_[xx+.5-(cx+.5),yy+.5-(cy+.5)]; u=z@ul; v=z@vl
c=np.array([cx-x0,cy-y0])
fig,axs=plt.subplots(1,2,figsize=(13,6.6))
def base(ax,title):
    ax.imshow(crop,cmap='Greys',alpha=.45); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title,fontsize=14,fontweight='bold')
base(axs[0],"แบบปลายถึงปลาย (ค่าที่ใช้คู่กับ p_true = 1.6)")
Lh=r.L_true_px/2; wh=r.w_true_px/2
axs[0].annotate("",c+ul*Lh,c-ul*Lh,arrowprops=dict(arrowstyle="<->",color="#D85A30",lw=2.5))
axs[0].annotate("",c+vl*wh,c-vl*wh,arrowprops=dict(arrowstyle="<->",color="#993C1D",lw=2.5))
axs[0].text(.02,.03,f"L_true_px = {r.L_true_px:.1f} px  (วัดจากพิกเซลปลายสุด = {u.max()-u.min()+1:.1f})\n"
            f"w_true_px = {r.w_true_px:.1f} px  (วัดจากพิกเซลตรงกลาง = {v.max()-v.min()+1:.1f})",
            transform=axs[0].transAxes,fontsize=11.5,bbox=dict(fc='white',ec='#D85A30'))
base(axs[1],"แบบวงรี regionprops (ค่าที่ใช้คู่กับ p = 0.55)")
o=q.orientation; uL=np.array([np.sin(o),np.cos(o)]); uW=np.array([np.cos(o),-np.sin(o)]); cc=np.array([q.centroid[1]-x0,q.centroid[0]-y0])
axs[1].add_patch(Ellipse(cc,q.axis_minor_length,q.axis_major_length,angle=-np.degrees(o),fill=False,ls='--',lw=1.8,ec='#0F6E56'))
axs[1].annotate("",cc+uL*q.axis_major_length/2,cc-uL*q.axis_major_length/2,arrowprops=dict(arrowstyle="<->",color="#1D9E75",lw=2.5))
axs[1].annotate("",cc+uW*q.axis_minor_length/2,cc-uW*q.axis_minor_length/2,arrowprops=dict(arrowstyle="<->",color="#085041",lw=2.5))
axs[1].text(.02,.03,f"reference_L_moment_px = {r.reference_L_moment_px:.1f} px\nreference_w_moment_px = {r.reference_w_moment_px:.1f} px",
            transform=axs[1].transAxes,fontsize=11.5,bbox=dict(fc='white',ec='#1D9E75'))
fig.suptitle("ground_truth_cells.csv  ภาพ 01  cell_id 28  (mask สมบูรณ์ของอาจารย์)",fontsize=14)
plt.tight_layout(); out='results/verification_640/figures/GT_tip_vs_moment_cell28.png'; plt.savefig(out,dpi=130,bbox_inches='tight'); print(out)
