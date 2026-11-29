"""Figure: the 5 steps from mask to volume (mask -> pixel spread -> moment ellipse L, w -> fill ratio c -> p -> volume),
ground truth vs YOLO, for one cell (image 01, cell_id 28).

Run from the repository root:  python analysis/fig_steps.py
Output: results/verification_640/figures/
"""
import os, numpy as np, cv2, pandas as pd
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO
from skimage.measure import regionprops
from scipy.special import gamma, beta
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

D = "data/Verification_Images_20_Shared_p"; IMG = "verification_shared_p_01.png"; CID = 28
UM = 1000 / 1775
img = cv2.imread(f"{D}/images/{IMG}")[..., ::-1]
inst = cv2.imread(f"{D}/instance_masks/{IMG[:-4]}_instances.png", -1)
inst = (inst[..., 0] if inst.ndim == 3 else inst)
m_gt = inst == CID
res = YOLO("models/best_640.pt").predict(img[..., ::-1].copy(), imgsz=640, conf=0.6,
                                               retina_masks=True, verbose=False)[0]
pm = [m > 0.5 for m in res.masks.data.cpu().numpy()]
m_yolo = max(pm, key=lambda p: (p & m_gt).sum() / (p | m_gt).sum())

c_of = lambda p: np.sqrt(np.pi) / 2 * gamma(p + 1) / gamma(p + 1.5)
vol = lambda L, w, p: np.pi * w * w * L * beta(0.5, 2 * p + 1) / 8
import sys; sys.path.insert(0, D + "/source")
from phantom_geometry import p_fit
_gi = pd.read_csv(f"{D}/ground_truth_images.csv").set_index("image")
def _p_moment(masks):
    q = [regionprops(m.astype(np.uint8))[0] for m in masks if m.any()]
    return round(float(p_fit([x.axis_major_length * x.axis_minor_length / x.area for x in q])[0]), 4)
P_IMG = {"GT": round(float(_gi.loc[IMG, "reference_p_fitted"]), 4), "YOLO": _p_moment(pm)}

cy, cx = regionprops(m_gt.astype(np.uint8))[0].centroid
R = 48; y0, x0 = int(cy) - R, int(cx) - R
sl = (slice(y0, y0 + 2 * R), slice(x0, x0 + 2 * R))

fig, axs = plt.subplots(2, 5, figsize=(21, 9.6))
titles = ["ขั้น 1: ได้ mask ของเซลล์", "ขั้น 2: ดูการกระจายของพิกเซล",
          "ขั้น 3: วงรี moment > L, w", "ขั้น 4: เต็มกรอบแค่ไหน > p", "ขั้น 5: ปริมาตร"]
for row, (name, m, col) in enumerate([("GT", m_gt, "#1f77b4"), ("YOLO", m_yolo, "#d62728")]):
    q = regionprops(m.astype(np.uint8))[0]
    L, w, A = q.axis_major_length, q.axis_minor_length, q.area
    yc, xc = q.centroid[0] - y0, q.centroid[1] - x0
    o = q.orientation
    uL = np.array([np.sin(o), np.cos(o)]); uW = np.array([np.cos(o), -np.sin(o)])
    crop = m[sl]

    ax = axs[row, 0]; ax.imshow(img[sl])
    ov = np.zeros((2 * R, 2 * R, 4)); ov[crop] = (*matplotlib.colors.to_rgb(col), .5); ax.imshow(ov)
    ax.contour(crop, [.5], colors=[col], linewidths=1.5)
    ax.text(.03, .04, ("GT: mask สมบูรณ์\n(ของอาจารย์)" if name == "GT" else "YOLO: mask ที่ YOLO วาด\n(ของคุณ)")
            + f"\nนับได้ {int(A)} พิกเซล", transform=ax.transAxes, fontsize=11,
            bbox=dict(fc="white", alpha=.85, ec=col))

    ax = axs[row, 1]
    yy, xx = np.nonzero(crop)
    ax.scatter(xx, yy, s=2, c=col); ax.set_aspect("equal")
    for u, cc, lab in [(uL, "orange", "ทิศกระจายมากสุด"), (uW, "green", "ทิศตั้งฉาก")]:
        ax.annotate("", (xc + u[0] * 35, yc + u[1] * 35), (xc - u[0] * 35, yc - u[1] * 35),
                    arrowprops=dict(arrowstyle="<->", color=cc, lw=2))
    z = np.c_[xx - xc, yy - yc]
    sdL, sdW = np.std(z @ uL), np.std(z @ uW)
    ax.text(.03, .04, f"ส่วนเบี่ยงเบนตามแนวยาว = {sdL:.2f} px\nส่วนเบี่ยงเบนตามแนวกว้าง = {sdW:.2f} px",
            transform=ax.transAxes, fontsize=11, bbox=dict(fc="white", alpha=.85, ec="gray"))

    ax = axs[row, 2]; ax.imshow(crop, cmap="Greys", alpha=.35)
    ax.add_patch(Ellipse((xc, yc), w, L, angle=-np.degrees(o), fill=False, ec="black", ls="--", lw=1.8))
    ax.annotate("", (xc + uL[0] * L / 2, yc + uL[1] * L / 2), (xc - uL[0] * L / 2, yc - uL[1] * L / 2),
                arrowprops=dict(arrowstyle="<->", color="orange", lw=2.2))
    ax.annotate("", (xc + uW[0] * w / 2, yc + uW[1] * w / 2), (xc - uW[0] * w / 2, yc - uW[1] * w / 2),
                arrowprops=dict(arrowstyle="<->", color="green", lw=2.2))
    ax.text(.03, .04, f"L = 4 × {sdL:.2f} = {L:.1f} px\nw = 4 × {sdW:.2f} = {w:.1f} px",
            transform=ax.transAxes, fontsize=11, bbox=dict(fc="white", alpha=.85, ec="gray"))

    ax = axs[row, 3]; ax.imshow(crop, cmap="Greys", alpha=.55)
    corners = [np.array([xc, yc]) + sL * uL * L / 2 + sW * uW * w / 2 for sL, sW in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
    ax.add_patch(Polygon(corners, fill=False, ec="purple", lw=2))
    c = A / (L * w); p_cell = brentq(lambda p: c_of(p) - c, .01, 5)
    ax.text(.03, .04, f"กรอบ L × w = {L*w:.0f} px²\nc = {int(A)} ÷ {L*w:.0f} = {c:.3f}\n"
            f"c(p) = {c:.3f} เมื่อ p ≈ {p_cell:.2f}\n(ทั้งภาพ fit ได้ p = {P_IMG[name]})",
            transform=ax.transAxes, fontsize=11, bbox=dict(fc="white", alpha=.85, ec="purple"))

    ax = axs[row, 4]; ax.axis("off")
    V = vol(L * UM, w * UM, P_IMG[name])
    ax.text(.02, .55, f"สูตร TechNote (สมการ 14)\nV = π·w²·L/8 · Γ(2p+1)/Γ(2p+1.5)\n\n"
            f"L = {L:.1f} px × 0.5634 = {L*UM:.1f} µm\nw = {w:.1f} px × 0.5634 = {w*UM:.1f} µm\n"
            f"p = {P_IMG[name]}\n\nV = {V:,.0f} µm³", transform=ax.transAxes, fontsize=13, va="center",
            bbox=dict(fc="white", ec=col, lw=2))
    if row == 1:
        ax.text(.02, .02, f"YOLO ได้ปริมาตรมากกว่า GT {V/vol_gt-1:+.0%}", transform=ax.transAxes,
                fontsize=13, color="#d62728", fontweight="bold")
    else:
        vol_gt = V
    for k in range(4):
        axs[row, k].set_xticks([]); axs[row, k].set_yticks([])
        axs[row, k].set_xlim(0, 2 * R); axs[row, k].set_ylim(2 * R, 0)
    axs[row, 0].set_ylabel(name, fontsize=18, fontweight="bold", color=col)
for k in range(5):
    axs[0, k].set_title(titles[k], fontsize=14, fontweight="bold")
fig.suptitle(f"ขั้นตอนจาก mask ถึงปริมาตร ({IMG}, cell_id {CID}): GT กับ YOLO ใช้ขั้นตอนเดียวกันทุกขั้น ต่างกันแค่ mask ในขั้น 1",
             fontsize=15)
plt.tight_layout()
out = "results/verification_640/figures/Steps_mask_to_volume_cell28.png"
plt.savefig(out, dpi=130, bbox_inches="tight"); print(out)
