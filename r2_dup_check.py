"""Round 2, N2 - transform-invariant near-duplicate check (flips, rotations, small crops).

For every image, pHash is computed for the 8 dihedral transforms (identity, 2 flips, 3 rotations by
90 degrees, transpose, transverse) of the full image and of centre crops (90% and 80% by default).
Images i and j are matched when any variant of i lies within --thresh bits of the original hash of j,
or vice versa, AND the aligned images are structurally similar (SSIM >= --ssim_min, default 0.90, on 128 x 128 grey
images). The SSIM check removes different leaves whose hashes collide only because the variant search
compares each image under 24 transforms; borderline pairs are shown for visual inspection. This finds flipped, rotated and slightly cropped copies that the Round 1 grouping
(pHash of the original image only) could not detect.

Reports, for the existing split:
  * the Round 1 grouping counts written correctly (images in multi-image groups vs. groups);
  * new matches, split into: within the same group already, dev-test (leakage into the test set),
    across CV folds of the development set, same fold, and between classes;
  * candidate pairs up to --inspect_thresh bits, as a CSV and as contact sheets for visual inspection.

With --resplit, new matches (<= --thresh) are merged into the groups and the split is rebuilt with the
same procedure and seed as prepare_split.py (written to <out>/<name>_split_v2.csv). Use this only if
dev-test or cross-fold matches are found and confirmed by inspection.

Example:
  python r2_dup_check.py --split splits/black_split.csv --name black --out r2/dup_black
"""
import argparse, os, warnings
import numpy as np
import pandas as pd
from PIL import Image

from skimage.metrics import structural_similarity

from r2_utils import variant_hashes, hamming, UnionFind, DIHEDRAL, center_crop


def apply_variant(img, name):
    """Re-create the variant named e.g. 'crop0.90|flip_lr' or 'rot+15|identity' (see r2_utils.variant_hashes)."""
    base, dih = name.split("|")
    if base.startswith("crop"):
        img = center_crop(img, float(base[4:]))
    elif base.startswith("rot"):
        img = center_crop(img.rotate(int(base[3:]), resample=Image.BILINEAR), 0.8)
    op = DIHEDRAL[dih]
    return img if op is None else img.transpose(op)


def pair_ssim(path_src, variant, path_tgt, size=128):
    a = np.asarray(apply_variant(Image.open(path_src).convert("L"), variant).resize((size, size)), dtype=np.float32)
    b = np.asarray(Image.open(path_tgt).convert("L").resize((size, size)), dtype=np.float32)
    return float(structural_similarity(a, b, data_range=255))
from prepare_split import assign_splits


def grouping_counts(df):
    """Images in multi-image groups and number of such groups, overall and per class."""
    rows = []
    for name, d in [("Total", df)] + list(df.groupby("class_name")):
        sz = d.group.value_counts()
        multi = sz[sz > 1]
        rows.append(dict(subset=name, images=len(d), groups=int(d.group.nunique()),
                         images_absorbed=int(len(d) - d.group.nunique()),
                         multi_image_groups=int(len(multi)), images_in_multi_image_groups=int(multi.sum()),
                         pairs=int((multi == 2).sum()), triples=int((multi == 3).sum()),
                         larger=int((multi > 3).sum()), largest=int(sz.max())))
    return pd.DataFrame(rows)


def contact_sheet(pairs, out_png, max_pairs=40):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pairs = pairs.head(max_pairs)
    if not len(pairs):
        return
    n = len(pairs); cols = 4; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 1.6, rows * 1.9))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (_, r) in enumerate(pairs.iterrows()):
        i, j = divmod(k, cols)
        for s, (p, lab) in enumerate([(r.path_i, r.class_i), (r.path_j, r.class_j)]):
            ax = axes[i, 2 * j + s]
            ax.imshow(Image.open(p).convert("RGB").resize((128, 128)))
            ax.set_title(f"{lab[:14]}\n{r.split_i if s == 0 else r.split_j}", fontsize=5)
        axes[i, 2 * j].text(0, 140, f"d={r.distance} {r['transform']} SSIM={r.ssim:.2f}", fontsize=5, va="top")
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)


def main():
    warnings.filterwarnings("ignore", message="Tight layout")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="Round 1 split CSV (prepare_split.py output)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresh", type=int, default=2, help="same threshold as the Round 1 grouping")
    ap.add_argument("--inspect_thresh", type=int, default=6, help="pairs up to this distance are listed for inspection")
    ap.add_argument("--crops", type=float, nargs="*", default=[0.9, 0.8])
    ap.add_argument("--angles", type=int, nargs="*", default=[], help="optional small rotations, e.g. -15 15")
    ap.add_argument("--ssim_min", type=float, default=0.90,
                    help="a hash match counts as a confirmed copy only if the aligned images have SSIM >= this")
    ap.add_argument("--resplit", action="store_true")
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.split).reset_index(drop=True)
    n = len(df)

    gc = grouping_counts(df)
    gc.to_csv(os.path.join(a.out, "round1_grouping_counts.csv"), index=False)
    print("Round 1 grouping (report images-in-groups and groups separately):"); print(gc.to_string(index=False))

    # ---- hashes: original and all variants
    names, H0, HV = None, np.zeros(n, np.uint64), []
    for i, p in enumerate(df.path):
        img = Image.open(p).convert("RGB")
        names, hv = variant_hashes(img, a.crops, a.angles)
        H0[i] = hv[0]; HV.append(hv)
        if (i + 1) % 500 == 0:
            print(f"  hashed {i + 1}/{n} ({len(names)} variants each)")
    HV = np.stack(HV)                                           # n x V
    V = HV.shape[1]

    # ---- minimum distance over variants, both directions
    D = np.zeros((n, n), np.uint8); T = np.zeros((n, n), np.int16)
    for i in range(n):
        d = hamming(HV[i][:, None], H0[None, :])                # V x n: variant of i vs original of j
        T[i] = d.argmin(0); D[i] = d.min(0)
    swap = D.T < D                                              # use whichever direction is closer
    Dm = np.where(swap, D.T, D); Tm = np.where(swap, T.T, T)
    np.fill_diagonal(Dm, 255)

    iu, ju = np.nonzero(np.triu(Dm <= a.inspect_thresh, 1))
    cv_cols = sorted(c for c in df.columns if c.startswith("cv_r"))
    split_of = np.where(df.is_test, "test", "dev")
    rows = []
    for i, j in zip(iu, ju):
        orig_d = int(hamming(H0[i], H0[j]))
        src, tgt = (j, i) if swap[i, j] else (i, j)          # variant of src was compared with original of tgt
        ssim = pair_ssim(df.path[src], names[Tm[i, j]], df.path[tgt])
        same_group = df.group[i] == df.group[j]
        if split_of[i] != split_of[j]:
            where = "dev-test"
        elif split_of[i] == "test":
            where = "within test"
        elif any(df[c][i] != df[c][j] for c in cv_cols):
            where = "dev, across CV folds"
        else:
            where = "dev, same fold"
        rows.append(dict(i=i, j=j, path_i=df.path[i], path_j=df.path[j], class_i=df.class_name[i],
                         class_j=df.class_name[j], split_i=split_of[i], split_j=split_of[j],
                         distance=int(Dm[i, j]), transform=names[Tm[i, j]], transformed_image="i" if src == i else "j",
                         ssim=ssim, original_distance=orig_d,
                         same_round1_group=bool(same_group), where=where,
                         cross_class=df.class_name[i] != df.class_name[j],
                         hash_match=bool((Dm[i, j] <= a.thresh) and not same_group),
                         new_match=bool((Dm[i, j] <= a.thresh) and not same_group and ssim >= a.ssim_min)))
    pairs = pd.DataFrame(rows, columns=["i", "j", "path_i", "path_j", "class_i", "class_j", "split_i", "split_j",
                                        "distance", "transform", "transformed_image", "ssim", "original_distance",
                                        "same_round1_group", "where", "cross_class", "hash_match",
                                        "new_match"]).sort_values(["distance", "where"])
    pairs.to_csv(os.path.join(a.out, "candidate_pairs.csv"), index=False)

    new = pairs[pairs.new_match]
    summary = dict(images=n, variants_per_image=V, thresh=a.thresh,
                   pairs_within_thresh=int((pairs.distance <= a.thresh).sum()),
                   already_in_same_round1_group=int(((pairs.distance <= a.thresh) & pairs.same_round1_group).sum()),
                   new_hash_matches_before_ssim=int(pairs.hash_match.sum()), ssim_min=a.ssim_min,
                   new_matches=int(len(new)),
                   new_dev_test=int((new["where"] == "dev-test").sum()),
                   new_dev_across_cv_folds=int((new["where"] == "dev, across CV folds").sum()),
                   new_dev_same_fold=int((new["where"] == "dev, same fold").sum()),
                   new_within_test=int((new["where"] == "within test").sum()),
                   new_cross_class=int(new.cross_class.sum()),
                   test_images_with_a_dev_match=int(len(set(new[new["where"] == "dev-test"].apply(
                       lambda r: r.i if r.split_i == "test" else r.j, axis=1)))) if len(new) else 0,
                   new_by_transform=new["transform"].str.split("|").str[-1].value_counts().to_dict() if len(new) else {})
    pd.Series(summary).to_json(os.path.join(a.out, "summary.json"), indent=2)
    print("\nTransform-invariant check:"); [print(f"  {k}: {v}") for k, v in summary.items()]

    contact_sheet(new, os.path.join(a.out, "new_matches.png"))
    contact_sheet(pairs[(~pairs.new_match) & (~pairs.same_round1_group)].sort_values("ssim", ascending=False),
                  os.path.join(a.out, "near_misses.png"))
    print(f"inspect {a.out}/new_matches.png and near_misses.png (pairs up to {a.inspect_thresh} bits)")

    if a.resplit:
        uf = UnionFind(n)
        first = {}
        for i, g in enumerate(df.group):                         # keep Round 1 groups
            if g in first:
                uf.union(first[g], i)
            else:
                first[g] = i
        for _, r in new.iterrows():
            uf.union(int(r.i), int(r.j))
        df2 = df[["path", "label", "class_name"]].copy()
        df2["group"] = pd.factorize(uf.labels())[0]
        mixed = df2.groupby("group").label.nunique()
        if (mixed > 1).any():
            print(f"WARNING: {(mixed > 1).sum()} merged groups contain more than one class - inspect before use")
        df2 = assign_splits(df2, a.test_size, a.folds, a.repeats, a.seed)
        out_csv = os.path.join(a.out, f"{a.name}_split_v2.csv")
        df2.to_csv(out_csv, index=False)
        counts = df2.groupby("class_name").agg(images=("path", "size"), groups=("group", "nunique"))
        counts["development"] = df2[~df2.is_test].groupby("class_name").size()
        counts["held_out_test"] = df2[df2.is_test].groupby("class_name").size()
        counts.loc["Total"] = counts.sum()
        counts.to_csv(os.path.join(a.out, f"{a.name}_counts_v2.csv"))
        grouping_counts(df2).to_csv(os.path.join(a.out, "v2_grouping_counts.csv"), index=False)
        print(counts); print("new split:", out_csv)


if __name__ == "__main__":
    main()
