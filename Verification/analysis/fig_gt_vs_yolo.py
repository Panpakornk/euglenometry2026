"""Figure: the same measurement (moment ellipse of the mask) applied to the ground-truth mask and to the YOLO mask
of one typical cell (the cell whose width error is closest to the median of the image).

Run from the repository root:  python analysis/fig_gt_vs_yolo.py
Output: results/verification_640/figures/
"""
import os, sys, numpy as np, cv2, pandas as pd
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO
from skimage.measure import regionprops, label
from scipy.optimize import linear_sum_assignment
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

D = "data/Verification_Images_20_Shared_p"
IMG = sys.argv[1] if len(sys.argv) > 1 else "verification_shared_p_01.png"
img = cv2.imread(f"{D}/images/{IMG}")[..., ::-1]
H, W = img.shape[:2]
inst = cv2.imread(f"{D}/instance_masks/{IMG[:-4]}_instances.png", cv2.IMREAD_UNCHANGED)
inst = (inst[..., 0] if inst.ndim == 3 else inst).astype(np.int32)

res = YOLO("models/best_640.pt").predict(img[..., ::-1].copy(), imgsz=640, conf=0.6,
                                               retina_masks=True, verbose=False)[0]
pm = [m > 0.5 for m in res.masks.data.cpu().numpy()]
ids = [i for i in np.unique(inst) if i > 0]
iou = np.array([[ (p & (inst == g)).sum() / (p | (inst == g)).sum() for g in ids] for p in pm])
r, c = linear_sum_assignment(-iou)
pairs = [(ids[cc], pm[rr], iou[rr, cc]) for rr, cc in zip(r, c) if iou[rr, cc] >= 0.5]


def ell(mask):
    p = regionprops(mask.astype(np.uint8))[0]
    return p


rows = []
for cid, m, io in pairs:
    g = ell(inst == cid); y = ell(m)
    rows.append((cid, y.axis_minor_length / g.axis_minor_length - 1, io))
df = pd.DataFrame(rows, columns=["cid", "werr", "iou"])
med = df.werr.median()
cid = int(df.iloc[(df.werr - med).abs().argsort().iloc[0]].cid)
m_yolo = [m for c_, m, _ in pairs if c_ == cid][0]
m_gt = inst == cid
gt_row = pd.read_csv(f"{D}/ground_truth_cells.csv").query("image==@IMG and cell_id==@cid").iloc[0]

g, yp = ell(m_gt), ell(m_yolo)
cy, cx = g.centroid
R = int(max(g.axis_major_length, yp.axis_major_length) * 0.75) + 8
y0, x0 = int(cy) - R, int(cx) - R
sl = (slice(y0, y0 + 2 * R), slice(x0, x0 + 2 * R))


def draw(ax, mask, props, color, title, tip=None):
    ax.imshow(img[sl])
    ov = np.zeros((2 * R, 2 * R, 4)); ov[mask[sl]] = (*matplotlib.colors.to_rgb(color), 0.45)
    ax.imshow(ov)
    ax.contour(mask[sl], [0.5], colors=[color], linewidths=1.5)
    yc, xc = props.centroid; yc -= y0; xc -= x0
    o = props.orientation
    a, b = props.axis_major_length / 2, props.axis_minor_length / 2
    ax.add_patch(Ellipse((xc, yc), 2 * b, 2 * a, angle=-np.degrees(o), fill=False,
                         ec="white", ls="--", lw=1.5))
    dxL, dyL = np.sin(o) * a, np.cos(o) * a
    dxW, dyW = np.cos(o) * b, -np.sin(o) * b
    ax.annotate("", (xc + dxL, yc + dyL), (xc - dxL, yc - dyL),
                arrowprops=dict(arrowstyle="<->", color="yellow", lw=2))
    ax.annotate("", (xc + dxW, yc + dyW), (xc - dxW, yc - dyW),
                arrowprops=dict(arrowstyle="<->", color="lime", lw=2))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.text(0.03, 0.04,
            f"L (moment) = {2*a:.1f} px\nw (moment) = {2*b:.1f} px\nพื้นที่ = {int(mask.sum())} px²",
            transform=ax.transAxes, fontsize=11, color="white",
            bbox=dict(fc="black", alpha=0.6, ec="none"))
    ax.axis("off")


fig, axs = plt.subplots(1, 4, figsize=(17, 4.9))
axs[0].imshow(img[sl]); axs[0].set_title("1) ภาพต้นฉบับ", fontsize=13, fontweight="bold"); axs[0].axis("off")
draw(axs[1], m_gt, g, "#1f77b4", "2) GT: mask สมบูรณ์ (ของอาจารย์)")
draw(axs[2], m_yolo, yp, "#d62728", "3) YOLO: mask ที่ YOLO วาด (ของคุณ)")
axs[3].imshow(img[sl])
axs[3].contour(m_gt[sl], [0.5], colors=["#1f77b4"], linewidths=2)
axs[3].contour(m_yolo[sl], [0.5], colors=["#d62728"], linewidths=2)
axs[3].set_title("4) ซ้อนกัน: น้ำเงิน = GT, แดง = YOLO", fontsize=13, fontweight="bold"); axs[3].axis("off")
dl = yp.axis_major_length / g.axis_major_length - 1
dw = yp.axis_minor_length / g.axis_minor_length - 1
da = m_yolo.sum() / m_gt.sum() - 1
axs[3].text(0.03, 0.04, f"YOLO ใหญ่กว่า GT\nยาว {dl:+.0%}  กว้าง {dw:+.0%}\nพื้นที่ {da:+.0%}",
            transform=axs[3].transAxes, fontsize=11, color="white", bbox=dict(fc="black", alpha=0.6, ec="none"))
fig.suptitle(f"{IMG}  cell_id {cid}   |   ทั้งสองฝั่งวัดวิธีเดียวกัน: mask > วงรี moment (เส้นประขาว) > "
             f"ยาว (เหลือง) / กว้าง (เขียว)", fontsize=13)
plt.tight_layout()
out = f"results/verification_640/figures/GT_vs_YOLO_measurement_{IMG[:-4]}_cell{cid}.png"
plt.savefig(out, dpi=140, bbox_inches="tight")
print(out, "median werr", med, "cell", cid, gt_row.reference_L_moment_px, gt_row.reference_w_moment_px, g.axis_major_length, g.axis_minor_length)
