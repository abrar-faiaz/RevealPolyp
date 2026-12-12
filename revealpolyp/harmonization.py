import cv2
import numpy as np
from scipy import ndimage as ndi


T34_CFG = dict(strength=.70, falloff=55., sigma=11., iterations=70)
NATURAL = dict(width=24, strength=.9, sigma=5, iterations=24)
CROSS = ndi.generate_binary_structure(2, 1)


def _inside_distance(m):
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)


def _boundary_bands(mask, width=8):
    m = mask.astype(np.uint8); k = np.ones((3,3), np.uint8)
    inner = m.astype(bool) & (~cv2.erode(m, k, iterations=1).astype(bool))
    outer = (~mask) & cv2.dilate(m, k, iterations=1).astype(bool)
    if not inner.any() or not outer.any(): raise ValueError('Missing mask has no visible inner seam')
    din = _inside_distance(mask); dout = _inside_distance(~mask)
    return mask & (din <= width+.1), (~mask) & (dout <= width+.1), din, inner, outer


def _local_boundary_offset(rgb, m, strength, falloff, sigma):
    inside, outside, dist, inner, outer = _boundary_bands(m, width=2)
    _, nearest_observed = ndi.distance_transform_edt(m, return_indices=True)
    residual = np.clip(rgb[tuple(nearest_observed)]-rgb, -.22, .22)
    anchors = inner.astype(np.float32)
    den = cv2.GaussianBlur(anchors, (0,0), max(1, float(sigma)))
    smoothed = np.empty_like(rgb)
    for c in range(3):
        smoothed[:,:,c] = cv2.GaussianBlur(residual[:,:,c]*anchors, (0,0), max(1, float(sigma)))/np.maximum(den, 1e-6)
    _, nb = ndi.distance_transform_edt(~inner, return_indices=True)
    field = smoothed[tuple(nb)]
    weight = (float(strength)*np.exp(-dist/max(float(falloff), 1.0)))[..., None]
    out = rgb.copy(); out[m] = np.clip(rgb+weight*field, 0, 1)[m]
    return out


def _poisson_missing_only(rgb, m, iterations):
    kernel = np.array([[0,1,0],[1,0,1],[0,1,0]], np.float32)
    source = rgb.astype(np.float32).copy()
    _, nearest_hole = ndi.distance_transform_edt(~m, return_indices=True)
    source[~m] = source[tuple(nearest_hole)][~m]
    lap = 4*source-cv2.filter2D(source, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    cur = rgb.astype(np.float32).copy()
    for _ in range(int(iterations)):
        nxt = np.clip((cv2.filter2D(cur, -1, kernel, borderType=cv2.BORDER_REPLICATE)+lap)*.25, 0, 1)
        cur[m] = nxt[m]
    cur[~m] = source[~m]
    return cur


def harmonize_u8(pred_u8, missing, condition_u8):
    """Apply the controlled truncation correction to an RGB composite."""
    base = pred_u8.astype(np.float32)/255.; m = np.asarray(missing, bool)
    res = _poisson_missing_only(_local_boundary_offset(base, m, T34_CFG['strength'], T34_CFG['falloff'], T34_CFG['sigma']), m, T34_CFG['iterations'])
    out = np.rint(np.clip(res, 0, 1)*255).astype(np.uint8)
    out[~m] = condition_u8[~m]
    return out


def harmonize_natural(a,mask,observed):
    settings = NATURAL
    width,sigma,strength,iterations=(settings[k] for k in ("width","sigma","strength","iterations"))
    rgb=a.astype(np.float32)/255.
    dist=ndi.distance_transform_edt(mask)
    support=(dist>=4)&mask
    nearest=ndi.distance_transform_edt(~support,return_distances=False,return_indices=True)
    core=rgb[tuple(nearest)]
    base=rgb.copy()
    edge=(dist>0)&(dist<4)
    weight=(np.maximum(0,1-(dist/4))**1.4)
    base[edge]=rgb[edge]*(1-weight[edge,None])+core[edge]*weight[edge,None]
    anchors=mask & ndi.binary_dilation(observed,structure=CROSS)
    if not anchors.any():return a.copy()
    near=ndi.distance_transform_edt(~observed,return_distances=False,return_indices=True)
    residual=np.clip(rgb[tuple(near)]-base,-.33,.33)
    den=ndi.gaussian_filter(anchors.astype(np.float32),sigma)
    num=np.stack([ndi.gaussian_filter(residual[:,:,k]*anchors,sigma) for k in range(3)],axis=-1)
    residual=num/np.maximum(den[...,None],1e-6)
    near_edge=ndi.distance_transform_edt(~anchors,return_distances=False,return_indices=True)
    field=residual[tuple(near_edge)]
    taper=np.maximum(0,1-dist/width)**2
    working=base.copy()
    working[mask]=(base+strength*taper[...,None]*field)[mask]
    band=(dist>0)&(dist<=min(width,28))
    support_near=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    extrap=working.copy()
    extrap[~mask]=working[tuple(support_near)][~mask]
    residual_diag=working-extrap
    def neighbor(x):
        y=np.pad(x,((1,1),(1,1),(0,0)),mode="edge")
        return y[:-2,1:-1]+y[2:,1:-1]+y[1:-1,:-2]+y[1:-1,2:]
    working[~mask]=rgb[~mask]
    delta=working-extrap
    damp=.14
    for _ in range(iterations):
        delta[band]=((neighbor(delta)+damp*residual_diag)/(4+damp))[band]
    res=a.copy()
    res[band]=np.clip(np.rint((extrap+delta)[band]*255),0,255).astype(np.uint8)
    return res
