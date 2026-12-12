import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from revealpolyp.harmonization import CROSS, harmonize_natural
from revealpolyp.io import write_png


FOV = {
    (1158,1008): [(0,146),(142,0),(1015,0),(1157,141),(1157,868),(1017,1007),(139,1007),(1,870)],
    (1240,1080): [(0,209),(187,1),(1055,0),(1239,211),(1239,871),(1054,1079),(183,1079),(0,862)],
}


def seam_metrics(scene, completed):
    missing, known = scene["missing"], scene["known"]
    rgb = completed.astype(np.int16)
    g_all, pair_expected = [], []
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        yy,xx = np.nonzero(missing)
        y1,x1,y2,x2=yy+dy,xx+dx,yy+2*dy,xx+2*dx
        sz = len(missing)
        eligible = (y1>=0)&(y1<sz)&(x1>=0)&(x1<sz)
        eligible &= known[y1.clip(0,sz-1),x1.clip(0,sz-1)]
        g = np.abs(rgb[yy[eligible],xx[eligible]]-rgb[y1[eligible],x1[eligible]]).mean(axis=1)
        g_all.append(g)
        ctl = eligible & (y2>=0)&(y2<sz)&(x2>=0)&(x2<sz)
        ctl &= known[y2.clip(0,sz-1),x2.clip(0,sz-1)]
        if ctl.any():
            gp = np.abs(rgb[yy[ctl],xx[ctl]]-rgb[y1[ctl],x1[ctl]]).mean(axis=1)
            ci = np.abs(rgb[y1[ctl],x1[ctl]]-rgb[y2[ctl],x2[ctl]]).mean(axis=1)
            pair_expected.append(gp-ci)
    seam = np.concatenate(g_all)/255
    excess = np.concatenate(pair_expected)/255 if pair_expected else np.array([])
    changed = np.any(completed != scene["crop"],axis=2)
    native_src = completed[scene["dst"]]
    original_native_src = scene["crop"][scene["dst"]]
    protected = scene["known"][scene["dst"]]
    diff = np.abs(native_src.astype(np.int16) - original_native_src.astype(np.int16))
    values = dict(
        observed_pixels_in_roi=int(scene["known"].sum()),
        observed_pixels_changed=int((changed & known).sum()),
        pixels_changed_outside_target=int((changed & ~missing).sum()),
        max_observed_rgb_error_u8=int(diff[protected].max()) if protected.any() else 0,
        target_pixels_changed=int((changed & missing).sum()),
        seam_pairs=int(len(seam)),
        seam_rgb_jump=float(seam.mean()) if len(seam) else None,
        seam_control_pairs=int(len(excess)),
        seam_excess_vs_inward_gradient=float(excess.mean()) if len(excess) else None,
    )
    if values["pixels_changed_outside_target"] or values["max_observed_rgb_error_u8"] or values["observed_pixels_changed"]:
        raise AssertionError("Observed pixels changed during native composition.")
    return values


def full_native_result(rgb, scene, patch):
    h,w=rgb.shape[:2]
    x,y,side=scene["box"]
    x_min,y_min=min(0,x),min(0,y)
    x_max,y_max=max(w,x+side),max(h,y+side)
    canvas=np.zeros((y_max-y_min,x_max-x_min,3),np.uint8)
    source_slice=(slice(-y_min,h-y_min),slice(-x_min,w-x_min))
    canvas[source_slice]=rgb
    roi=(slice(y-y_min,y-y_min+side),slice(x-x_min,x-x_min+side))
    target=np.zeros(canvas.shape[:2],bool)
    target[roi]=scene["missing"]
    canvas[roi][scene["missing"]]=patch[scene["missing"]]
    equals=np.all(canvas[source_slice]==rgb,axis=2)
    changed_before=np.count_nonzero(~equals & ~target[source_slice])
    if changed_before:
        raise AssertionError("Full native output changed beyond the declared generation target.")
    return canvas,target,(x_min,y_min)


RIM_MAX_RGB=32


RIM_RELATIVE_MAX_RGB=76


RIM_DEPTH=7


def load(path):
    with Image.open(path) as im:return np.array(im)


def read_scene(row, prior):
    p=prior/row["result_folder"]
    rgb=load(p/"original_roi.png")
    orig=load(p/"native_original.png")
    m=load(p/"generation_region.png")>0
    k=load(p/"protected_observation.png")>0
    raw=load(p/"t27a_completion_roi.png")
    h,w=orig.shape[:2]
    left,top,s=map(int,(row["roi_left"],row["roi_top"],row["roi_side"]))
    ax,bx=max(0,left),min(w,left+s)
    ay,by=max(0,top),min(h,top+s)
    dst=(slice(ay-top,by-top),slice(ax-left,bx-left))
    src=(slice(ay,by),slice(ax,bx))
    region=np.zeros_like(m)
    edge_dark=np.zeros_like(m)
    strength=rgb.max(axis=2)
    size=(w,h)
    if size in FOV:
        pts=FOV[size]
        yy,xx=np.ogrid[ay:by,ax:bx]
        for j in (0,2,4,6):
            x1,y1=pts[j];x2,y2=pts[j+1]
            vx,vy=x2-x1,y2-y1
            u=((xx-x1)*vx+(yy-y1)*vy)/(vx*vx+vy*vy)
            dist=np.abs((xx-x1)*vy-(yy-y1)*vx)/np.hypot(vx,vy)
            diagonal=(u>=.025)&(u<=.975)&(dist<=RIM_DEPTH)
            region[dst] |= diagonal
            norm=np.hypot(vx,vy)
            ri=np.clip(np.rint(yy-ay+max(0,ay-top)+7*vx/norm).astype(int),0,s-1)
            ci=np.clip(np.rint(xx-ax+max(0,ax-left)-7*vy/norm).astype(int),0,s-1)
            near_bright=strength[ri,ci].astype(float)
            native_value=strength[dst].astype(float)
            edge_dark[dst] |= diagonal & (native_value<=RIM_RELATIVE_MAX_RGB) & (native_value<=near_bright*.45) & (near_bright-native_value>=48)
    add_mask=region & ~m & ((strength<=RIM_MAX_RGB) | edge_dark) & (ndi.distance_transform_edt(~m)<=RIM_DEPTH)
    revised=ndi.binary_propagation(m,structure=CROSS,mask=m|add_mask)
    rim=revised&~m
    keep=k&~rim
    assert not (rim&~region).any() and not (rim & (strength>RIM_RELATIVE_MAX_RGB)).any()
    return dict(row=row,raw=raw,crop=rgb,known=keep,missing=revised,rim=rim,older_mask=m,
                original=orig,src=src,dst=dst,box=(left,top,s))


def main():
    parser = argparse.ArgumentParser(description="Apply the selected SUN-SEG natural boundary correction.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest or args.predictions / "tables/per_frame_metrics.csv"
    rows = pd.read_csv(manifest, keep_default_na=False)
    records = []
    for row in rows.to_dict("records"):
        scene = read_scene(row, args.predictions)
        missing, rim = scene["missing"], scene["rim"]
        src = scene["older_mask"] & (ndi.distance_transform_edt(scene["older_mask"]) >= 5)
        nearest = ndi.distance_transform_edt(~src, return_distances=False, return_indices=True)
        raw = scene["raw"]
        rgb = raw.copy()
        rgb[rim] = raw[tuple(nearest)][rim]
        result = harmonize_natural(rgb, missing, scene["known"])
        scores = seam_metrics(scene, result)
        canvas, target, origin = full_native_result(scene["original"], scene, result)
        folder = args.output / "scenes" / row["split"] / row["scene_id"]
        write_png(folder / "completed_roi.png", result)
        write_png(folder / "completed.png", canvas)
        write_png(folder / "missing.png", target)
        scores["reclassified_rim_pixels"] = int(rim.sum())
        records.append(dict(split=row["split"], scene_id=row["scene_id"], case=row["case_num"],
                            canvas_origin_x=origin[0], canvas_origin_y=origin[1], **scores))
    data = pd.DataFrame(records)
    data.to_csv(args.output / "per_frame.csv", index=False)
    data.groupby(["split", "case"])[["seam_rgb_jump", "seam_excess_vs_inward_gradient"]].mean().to_csv(
        args.output / "per_case.csv"
    )


if __name__ == "__main__":
    main()
