import cv2
import numpy as np
from scipy import ndimage as ndi

from .harmonization import _inside_distance
from .io import SIZE as IMAGE_SIZE


def seam_pairs(img, ref, mask):
    diffs, raw = [], []
    for axis in (0, 1):
        if axis == 0: cross = mask[1:,:] != mask[:-1,:]; a, b, t1, t0 = img[1:], img[:-1], ref[1:], ref[:-1]
        else: cross = mask[:,1:] != mask[:,:-1]; a, b, t1, t0 = img[:,1:], img[:,:-1], ref[:,1:], ref[:,:-1]
        if cross.any():
            d = (a-b)[cross]; dt = (t1-t0)[cross]
            diffs.append(np.abs(d-dt).ravel()); raw.append(np.abs(d).ravel())
    if not diffs: return np.nan, np.nan
    return float(np.concatenate(diffs).mean()), float(np.concatenate(raw).mean())


def nearest_fill(cond, missing):
    _, idx = ndi.distance_transform_edt(np.asarray(missing, bool), return_indices=True)
    return cond[tuple(idx)]


def cut_geometry(missing, direction):
    m = np.asarray(missing, bool)
    if direction in ('left','right'):
        cols = m.all(axis=0); k = int(cols.sum())
        return k if direction == 'left' else m.shape[1]-k
    rows = m.all(axis=1); k = int(rows.sum())
    return k if direction == 'top' else m.shape[0]-k


def ellipse_baseline(visible, missing):
    v = np.asarray(visible, bool); m = np.asarray(missing, bool)
    cs, _ = cv2.findContours(v.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return v.copy()
    pts = max(cs, key=cv2.contourArea).reshape(-1, 2)
    near_cut = _inside_distance(~m)[pts[:,1], pts[:,0]] <= 2.5     # exclude the artificial cut edge
    keep = pts[~near_cut] if (~near_cut).sum() >= 5 else pts
    if len(keep) < 5: return v.copy()
    (cx, cy), (a, b), ang = cv2.fitEllipse(keep.astype(np.float32))
    if not all(np.isfinite([cx, cy, a, b, ang])) or max(a, b) > 4*IMAGE_SIZE: return v.copy()
    e = np.zeros_like(v, np.uint8)
    cv2.ellipse(e, ((float(cx), float(cy)), (float(a), float(b)), float(ang)), 1, -1)
    return v | (e.astype(bool) & m)


def mirror_mask_baseline(visible, missing, direction):
    v = np.asarray(visible, bool); m = np.asarray(missing, bool); H, W = m.shape
    c = cut_geometry(m, direction)
    if direction in ('left','right'): src = v[:, np.clip(2*c-1-np.arange(W), 0, W-1)]
    else: src = v[np.clip(2*c-1-np.arange(H), 0, H-1), :]
    return v | (src & m)


def _dice(a, b):
    return float((2*np.logical_and(a, b).sum()+1)/(int(a.sum())+int(b.sum())+1))


def _boundary(m):
    m = m.astype(np.uint8)
    return m.astype(bool) & ~cv2.erode(m, np.ones((3,3), np.uint8)).astype(bool)


def _feret(m):
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is None or len(pts) < 2: return 0.
    h = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    d = np.sqrt(((h[:, None, :]-h[None, :, :])**2).sum(-1))
    return float(d.max())


def geometry_metrics(pred, lesion, missing, oracle_visible, tol=3.0):
    pr, L, M = np.asarray(pred, bool), np.asarray(lesion, bool), np.asarray(missing, bool)
    ht, hp = L & M, pr & M; inter = np.logical_and(hp, ht).sum()
    o = dict(full_dice=_dice(pr, L), full_iou=float((np.logical_and(pr, L).sum()+1)/(np.logical_or(pr, L).sum()+1)),
             hidden_dice=float((2*inter+1)/(int(hp.sum())+int(ht.sum())+1)),
             hidden_iou=float((inter+1)/(int(np.logical_or(hp, ht).sum())+1)),
             hidden_recall=float(inter/max(1, int(ht.sum()))),
             hidden_precision=float(inter/hp.sum()) if hp.sum() else np.nan,
             hidden_pred_area=int(hp.sum()), hidden_true_area=int(ht.sum()),
             visible_dice=_dice(pr & ~M, oracle_visible))
    bp, bt = _boundary(pr), _boundary(L)
    if bp.any() and bt.any():
        dt_t = ndi.distance_transform_edt(~bt); dt_p = ndi.distance_transform_edt(~bp)
        prec = float((dt_t[bp] <= tol).mean()); rec = float((dt_p[bt] <= tol).mean())
        o['boundary_f_tol3'] = 2*prec*rec/(prec+rec) if prec+rec else 0.
        o['hd95_px'] = float(max(np.percentile(dt_t[bp], 95), np.percentile(dt_p[bt], 95)))
    else: o['boundary_f_tol3'] = 0.; o['hd95_px'] = np.nan
    o['area_rel_error'] = float((pr.sum()-L.sum())/max(1, L.sum()))
    o['abs_area_rel_error'] = abs(o['area_rel_error'])
    ft = _feret(L); o['diameter_rel_error'] = float((_feret(pr)-ft)/max(ft, 1.)); o['abs_diameter_rel_error'] = abs(o['diameter_rel_error'])
    o['size_error_over_20pct'] = bool(o['abs_area_rel_error'] > .20)
    return o
