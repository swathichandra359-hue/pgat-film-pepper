"""Round 2, N1 - build the PlantDoc bell pepper field-image test sets (no training images involved).

Two external sets are written, both labelled with the class names of the bell pepper training split:
  plantdoc_full   whole photographs from the PlantDoc classification repository
                  ("Bell_pepper leaf" -> healthy, "Bell_pepper leaf spot" -> bacterial spot; train + test folders)
  plantdoc_crops  single-leaf crops cut from the bounding boxes of the PlantDoc object-detection repository
                  (boxes smaller than --min_box pixels on the short side are skipped)

Near-duplicate photographs inside PlantDoc are grouped with the same pHash rule as the training data, and
every crop keeps its source photograph as its group (used for clustered bootstrap intervals). Every PlantDoc
image is also compared with every bell pepper training/test image under the 8 flips/rotations, to confirm
that no field image is a copy of a PlantVillage image.

Get the data (Kaggle: Internet = On):
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git

Example:
  python r2_prepare_plantdoc.py --cls_repo PlantDoc-Dataset --det_repo PlantDoc-Object-Detection-Dataset \
      --train_split splits/bell_split.csv --out data_ext
"""
import argparse, os, urllib.parse
import numpy as np
import pandas as pd
from PIL import Image

from r2_utils import phash64, variant_hashes, hamming, UnionFind, class_order

PD_TO_KEY = {"Bell_pepper leaf": "healthy", "Bell_pepper leaf spot": "spot"}
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff")


def norm(s):
    for _ in range(4):
        s = urllib.parse.unquote(s)
    return s.replace("+", " ").lower()


def map_classes(train_classes):
    """Find the training class name for 'healthy' and for the spot disease (e.g. Pepper__bell___Bacterial_spot)."""
    out = {}
    for c in train_classes:
        if "healthy" in c.lower():
            out["healthy"] = c
        elif "spot" in c.lower():
            out["spot"] = c
    assert set(out) == {"healthy", "spot"}, f"cannot map PlantDoc classes onto {train_classes}"
    return out


def open_rgb(p):
    img = Image.open(p)
    if img.mode in ("P", "RGBA", "LA"):
        img = img.convert("RGBA"); bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def hash_groups(paths, thresh=2):
    H = np.array([phash64(open_rgb(p)) for p in paths], dtype=np.uint64)
    uf = UnionFind(len(H))
    for i in range(len(H)):
        for j in np.nonzero(hamming(H[i], H[i + 1:]) <= thresh)[0] + i + 1:
            uf.union(i, j)
    return pd.factorize(uf.labels())[0], H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls_repo", required=True)
    ap.add_argument("--det_repo", required=True)
    ap.add_argument("--train_split", required=True, help="bell pepper split CSV, for class names and the overlap check")
    ap.add_argument("--out", default="data_ext")
    ap.add_argument("--min_box", type=int, default=32)
    ap.add_argument("--pad", type=float, default=0.05, help="context margin added around each box (fraction)")
    ap.add_argument("--thresh", type=int, default=2)
    a = ap.parse_args()
    tr = pd.read_csv(a.train_split)
    classes = class_order(tr); cmap = map_classes(classes); lab = {c: k for k, c in enumerate(classes)}
    report = {}

    # ---------------------------------------------------------------- whole photographs
    rows = []
    for sub in ("train", "test"):
        for pd_cls, key in PD_TO_KEY.items():
            d = os.path.join(a.cls_repo, sub, pd_cls)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.lower().endswith(EXT):
                    rows.append((os.path.join(d, f), cmap[key], f"{sub}/{f}"))
    assert rows, f"no bell pepper images under {a.cls_repo}/(train|test)/Bell_pepper leaf*"
    full_dir = os.path.join(a.out, "plantdoc_full"); full = []
    for k, (src, cname, tag) in enumerate(rows):
        dst = os.path.join(full_dir, cname, f"{k:04d}.jpg"); os.makedirs(os.path.dirname(dst), exist_ok=True)
        open_rgb(src).save(dst, quality=95)
        full.append(dict(path=os.path.abspath(dst), label=lab[cname], class_name=cname, source=tag))
    full = pd.DataFrame(full)
    full["group"], Hf = hash_groups(full.path.tolist(), a.thresh)
    mixed = full.groupby("group").label.nunique()
    full["is_test"] = True
    report["full_images"] = len(full)
    report["full_per_class"] = full.class_name.value_counts().to_dict()
    report["full_groups"] = int(full.group.nunique())
    report["full_groups_with_both_labels"] = int((mixed > 1).sum())
    # duplicates that carry two different labels are ambiguous: drop them from the test set
    bad = mixed[mixed > 1].index
    if len(bad):
        print(f"dropping {full.group.isin(bad).sum()} PlantDoc photographs whose duplicates carry both labels")
        full = full[~full.group.isin(bad)]
    full.to_csv(os.path.join(a.out, "plantdoc_full.csv"), index=False)

    # ---------------------------------------------------------------- single-leaf crops from boxes
    tree = {}
    for root, _, files in os.walk(a.det_repo):
        for f in files:
            if f.lower().endswith(EXT):
                tree.setdefault(norm(f), os.path.join(root, f))
    crops, skipped, missing = [], 0, set()
    crop_dir = os.path.join(a.out, "plantdoc_crops")
    for csv_name in ("train_labels.csv", "test_labels.csv"):
        lab_df = pd.read_csv(os.path.join(a.det_repo, csv_name))
        lab_df = lab_df.rename(columns={"class": "cls"})
        lab_df = lab_df[lab_df["cls"].isin(PD_TO_KEY)]
        for fname, g in lab_df.groupby("filename"):
            src = tree.get(norm(fname))
            if src is None:
                missing.add(fname); continue
            img = open_rgb(src); W, H = img.size
            sx, sy = W / g.width.iloc[0], H / g.height.iloc[0]       # labels may refer to a resized copy
            for b, r in enumerate(g.itertuples()):
                x0, y0, x1, y1 = r.xmin * sx, r.ymin * sy, r.xmax * sx, r.ymax * sy
                if min(x1 - x0, y1 - y0) < a.min_box:
                    skipped += 1; continue
                px, py = a.pad * (x1 - x0), a.pad * (y1 - y0)
                box = (max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(x1 + px)), min(H, int(y1 + py)))
                cname = cmap[PD_TO_KEY[r.cls]]
                dst = os.path.join(crop_dir, cname, f"{len(crops):05d}.jpg"); os.makedirs(os.path.dirname(dst), exist_ok=True)
                img.crop(box).save(dst, quality=95)
                crops.append(dict(path=os.path.abspath(dst), label=lab[cname], class_name=cname,
                                  source=f"{csv_name.split('_')[0]}/{fname}", box_w=int(x1 - x0), box_h=int(y1 - y0)))
    crops = pd.DataFrame(crops)
    # group = source photograph, merged across near-duplicate source photographs
    src_paths = {s: tree[norm(s.split("/", 1)[1])] for s in crops.source.unique()}
    src_list = sorted(src_paths); sg, _ = hash_groups([src_paths[s] for s in src_list], a.thresh)
    crops["group"] = crops.source.map(dict(zip(src_list, sg)))
    crops["is_test"] = True
    report["crops"] = len(crops)
    report["crops_per_class"] = crops.class_name.value_counts().to_dict()
    report["crop_source_photographs"] = int(crops.source.nunique())
    report["crop_groups"] = int(crops.group.nunique())
    report["boxes_skipped_small"] = skipped
    report["label_rows_without_image"] = len(missing)
    crops.to_csv(os.path.join(a.out, "plantdoc_crops.csv"), index=False)

    # ---------------------------------------------------------------- overlap with PlantVillage (expected: none)
    Htr = np.array([phash64(open_rgb(p)) for p in tr.path], dtype=np.uint64)
    hits = 0
    for p in full.path:
        _, hv = variant_hashes(open_rgb(p), crops=())
        if (hamming(hv[:, None], Htr[None, :]) <= a.thresh).any():
            hits += 1
    report["plantdoc_photos_matching_a_plantvillage_image"] = hits
    pd.Series(report).to_json(os.path.join(a.out, "plantdoc_report.json"), indent=2)
    for k, v in report.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
