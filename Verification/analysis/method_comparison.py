"""Volume error of three measurement methods, on ground-truth masks and on YOLO masks.

Question answered: is the large volume error of YOLO caused by the moment ellipse
(regionprops), or by the YOLO mask itself?

Methods (all use the same mask):
  ellipse : moment-equivalent axes (regionprops) + fitted p      (method of the TechNote)
  tip     : tip-to-tip length / maximum width + fitted p
  slices  : no axes, no p - the mask is cut into 1-px slices along its long axis and each
            slice is treated as a disc of diameter = slice width (solid of revolution)

Masks:
  gt   : instance_masks of the dataset (perfect masks)
  yolo : YOLO masks matched to the ground truth (IoU >= 0.5)
  ero1 / ero2 : YOLO masks eroded by 1 / 2 px (3x3 ellipse kernel)

Run from the repository root:
    python analysis/method_comparison.py
Output:
    results/verification_640/method_comparison_cells.csv     (one row per cell and mask type)
    results/verification_640/method_comparison_summary.csv   (mean / SD % volume error)
"""
import os, glob, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2, pandas as pd
from ultralytics import YOLO
from skimage.measure import regionprops
from scipy.optimize import linear_sum_assignment

DATASET_DIR = "data/Verification_Images_20_Shared_p"
MODEL_PATH = "models/best_640.pt"
IMGSZ, CONF = 640, 0.6
OUT_DIR = "results/verification_640"

sys.path.insert(0, os.path.join(DATASET_DIR, "source"))
from phantom_geometry import p_fit, v_exact, UM   # functions shipped with the dataset

gt = pd.read_csv(os.path.join(DATASET_DIR, "ground_truth_cells.csv")).set_index(["image", "cell_id"])
model = YOLO(MODEL_PATH)
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def tip_axes(m):
    """Projection of the mask pixels on its principal axes -> (u, v, tip length, max width)."""
    yy, xx = np.nonzero(m)
    z = np.c_[xx, yy].astype(float); z -= z.mean(0)
    _, vec = np.linalg.eigh(z.T @ z)
    pu, pv = z @ vec[:, 1], z @ vec[:, 0]
    return pu, pv, pu.max() - pu.min() + 1, pv.max() - pv.min() + 1


def slice_volume_px3(m):
    pu, pv, _, _ = tip_axes(m)
    ui = np.round(pu).astype(int)
    vol = 0.0
    for u in np.unique(ui):
        s = pv[ui == u]
        vol += np.pi * ((s.max() - s.min() + 1) / 2) ** 2
    return vol


rows = []
for f in sorted(glob.glob(os.path.join(DATASET_DIR, "images", "*.png"))):
    name = os.path.basename(f)
    inst = cv2.imread(os.path.join(DATASET_DIR, "instance_masks", name[:-4] + "_instances.png"), cv2.IMREAD_UNCHANGED)
    inst = inst[..., 0] if inst.ndim == 3 else inst
    res = model.predict(f, imgsz=IMGSZ, conf=CONF, retina_masks=True, verbose=False)[0]
    pm = [m > 0.5 for m in res.masks.data.cpu().numpy()] if res.masks is not None else []
    ids = [i for i in np.unique(inst) if i > 0]
    iou = np.zeros((len(pm), len(ids)))
    for j, g in enumerate(ids):
        gm = inst == g
        ys, xs = np.nonzero(gm)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        for i, p in enumerate(pm):
            if p[y0:y1, x0:x1].any():
                iou[i, j] = (p & gm).sum() / (p | gm).sum()
    ri, ci = linear_sum_assignment(-iou)
    pairs = [(i, j) for i, j in zip(ri, ci) if iou[i, j] >= 0.5]

    for tag, erode in [("gt", None), ("yolo", 0), ("ero1", 1), ("ero2", 2)]:
        recs = []
        for i, j in pairs:
            if erode is None:
                m = inst == ids[j]
            elif erode == 0:
                m = pm[i]
            else:
                m = cv2.erode(pm[i].astype(np.uint8), K, iterations=erode) > 0
            q = regionprops(m.astype(np.uint8))[0]
            _, _, Lt, wt = tip_axes(m)
            recs.append(dict(cell_id=int(ids[j]), A=m.sum(), Lm=q.axis_major_length, wm=q.axis_minor_length,
                             Lt=Lt, wt=wt, Vs=slice_volume_px3(m)))
        d = pd.DataFrame(recs)
        p_m = p_fit(d.Lm * d.wm / d.A)[0]
        p_t = p_fit(d.Lt * d.wt / d.A)[0]
        for _, x in d.iterrows():
            Vt = gt.loc[(name, x.cell_id), "V_true_um3"]
            rows.append(dict(image=name, cell_id=x.cell_id, mask=tag, p_ellipse=p_m, p_tip=p_t,
                             err_ellipse_pct=100 * (v_exact(x.Lm, x.wm, p_m) * UM ** 3 / Vt - 1),
                             err_tip_pct=100 * (v_exact(x.Lt, x.wt, p_t) * UM ** 3 / Vt - 1),
                             err_slices_pct=100 * (x.Vs * UM ** 3 / Vt - 1)))
    print(name, len(pairs), "matched cells")

R = pd.DataFrame(rows)
os.makedirs(OUT_DIR, exist_ok=True)
R.to_csv(os.path.join(OUT_DIR, "method_comparison_cells.csv"), index=False)
S = R.groupby("mask")[["err_ellipse_pct", "err_tip_pct", "err_slices_pct"]].agg(["mean", "std"]).round(1)
S = S.reindex(["gt", "yolo", "ero1", "ero2"])
S.columns = [f"{a}_{b}" for a, b in S.columns]
S.insert(0, "n_cells", R.groupby("mask").size())
S.to_csv(os.path.join(OUT_DIR, "method_comparison_summary.csv"))
print(S.to_string())
