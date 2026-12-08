"""Round 2, N4 - leaf-masked and background-only control images for the bell pepper data.

For every image in the split, a leaf mask is taken from the official segmented PlantVillage release
(matched by the image's unique ID; Kaggle dataset abdallahalidev/plantvillage-dataset, folder
segmented/Pepper,_bell___*), or, if no segmented copy is found, estimated by Otsu thresholding of the
HSV saturation channel with morphological clean-up. Three control image sets are written, each with a
split CSV that keeps the original groups, test set and CV folds, so train_eval.py runs on them unchanged:

  leaf_only        background set to black, leaf kept                (does the leaf alone suffice?)
  background_only  leaf (mask dilated by --dilate px) set to black, background kept
                   (how much can be learned without the leaf? the silhouette is still visible)
  corners_only     four corner patches (--corner px, leaf pixels blacked out) tiled 2 x 2
                   (background colour/texture only, no silhouette; cf. Noyan's 8-pixel experiment)

Example:
  python r2_make_masked.py --split splits/bell_split.csv --seg_root /kaggle/input/plantvillage-dataset/segmented \
      --out data_masked --name bell
"""
import argparse, os, re
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def index_segmented(seg_root):
    idx = {}
    if not seg_root:
        return idx
    for root, _, files in os.walk(seg_root):
        if "pepper" not in root.lower():
            continue
        for f in files:
            m = UUID.search(f)
            if m:
                idx[m.group(0).lower()] = os.path.join(root, f)
    return idx


def clean(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_fill_holes(ndi.binary_opening(keep, iterations=2))


def mask_from_segmented(seg_path, size):
    s = np.asarray(Image.open(seg_path).convert("RGB").resize(size, Image.NEAREST)).astype(np.int32)
    return clean(s.sum(-1) > 45)                     # segmented release: background is (near) black


def mask_from_saturation(img):
    hsv = np.asarray(img.convert("HSV")).astype(np.float32)
    sat = ndi.gaussian_filter(hsv[..., 1], 1.5)
    return clean(sat > threshold_otsu(sat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", default="bell")
    ap.add_argument("--seg_root", default=None, help="folder containing the segmented PlantVillage release")
    ap.add_argument("--out", default="data_masked")
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--corner", type=int, default=40)
    ap.add_argument("--qc", type=int, default=24, help="number of images in the QC sheet")
    a = ap.parse_args()
    df = pd.read_csv(a.split)
    seg = index_segmented(a.seg_root)
    variants = ("leaf_only", "background_only", "corners_only")
    new_paths = {v: [] for v in variants}; source, frac = [], []
    for i, r in df.iterrows():
        img = Image.open(r.path).convert("RGB"); W, H = img.size
        m = UUID.search(os.path.basename(r.path))
        sp = seg.get(m.group(0).lower()) if m else None
        mask = mask_from_segmented(sp, (W, H)) if sp else mask_from_saturation(img)
        source.append("segmented" if sp else "saturation"); frac.append(float(mask.mean()))
        x = np.asarray(img).copy()
        big = ndi.binary_dilation(mask, iterations=a.dilate)
        outs = {"leaf_only": np.where(mask[..., None], x, 0).astype(np.uint8),
                "background_only": np.where(big[..., None], 0, x).astype(np.uint8)}
        c = min(a.corner, W // 4, H // 4); bg = np.where(big[..., None], 0, x).astype(np.uint8)
        tl, tr_, bl, br = bg[:c, :c], bg[:c, -c:], bg[-c:, :c], bg[-c:, -c:]
        outs["corners_only"] = np.vstack([np.hstack([tl, tr_]), np.hstack([bl, br])])
        base = os.path.splitext(os.path.basename(r.path))[0]
        for v in variants:
            dst = os.path.join(a.out, v, r.class_name, f"{i:05d}_{base}.png"); os.makedirs(os.path.dirname(dst), exist_ok=True)
            Image.fromarray(outs[v]).save(dst)
            new_paths[v].append(os.path.abspath(dst))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(df)}")
    df["mask_source"], df["leaf_fraction"] = source, frac
    for v in variants:
        d2 = df.copy(); d2["original_path"] = d2.path; d2["path"] = new_paths[v]
        d2.to_csv(os.path.join(a.out, f"{a.name}_{v}_split.csv"), index=False)
    rep = df.groupby("class_name").agg(n=("path", "size"), mask_from_segmented=("mask_source", lambda s: (s == "segmented").sum()),
                                       leaf_fraction_mean=("leaf_fraction", "mean"))
    rep.to_csv(os.path.join(a.out, "mask_report.csv")); print(rep)
    # majority-class reference for the controls
    test = df[df.is_test]
    print(f"test majority-class accuracy: {test.label.value_counts(normalize=True).max():.4f}; chance balanced accuracy: "
          f"{1 / df.label.nunique():.4f}")

    # ---- QC sheet
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pick = df.groupby("label", group_keys=False).apply(lambda d: d.sample(min(len(d), a.qc // 2), random_state=0))
    fig, axes = plt.subplots(len(pick), 4, figsize=(6, 1.5 * len(pick)))
    for k, (i, r) in enumerate(pick.iterrows()):
        ims = [Image.open(r.path)] + [Image.open(new_paths[v][i]) for v in variants]
        for j, (im, t) in enumerate(zip(ims, ("original",) + variants)):
            axes[k, j].imshow(im); axes[k, j].axis("off")
            if k == 0:
                axes[k, j].set_title(t, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "mask_qc.png"), dpi=150)
    print("check", os.path.join(a.out, "mask_qc.png"))


if __name__ == "__main__":
    main()
