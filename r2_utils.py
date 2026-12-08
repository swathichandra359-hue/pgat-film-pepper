"""Round 2 helpers shared by the r2_*.py scripts: hashing, paired tests, bootstrap, model loading."""
import os, json
import numpy as np
import pandas as pd
import imagehash
from PIL import Image
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

OURS = ["proposed", "abl_backbone_only", "abl_no_film", "abl_no_graph", "abl_grid_only", "abl_knn_only"]
BASELINES = ["resnet50", "vgg16_bn", "densenet121", "inception_v3", "efficientnet_b0",
             "mobilenetv2_100", "mobilenetv3_large_100",
             "vit_small_patch16_224", "deit_small_patch16_224", "swin_tiny_patch4_window7_224"]
ALL_MODELS = OURS + BASELINES
PRETTY = {"proposed": "PGAT-FiLM (proposed)", "abl_backbone_only": "Backbone only (ResNet-50 + GAP)",
          "abl_no_film": "No FiLM (graph only)", "abl_no_graph": "No graph (FiLM only)",
          "abl_grid_only": "Grid edges only", "abl_knn_only": "k-NN edges only",
          "resnet50": "ResNet-50", "vgg16_bn": "VGG-16-BN", "densenet121": "DenseNet-121",
          "inception_v3": "Inception-v3", "efficientnet_b0": "EfficientNet-B0", "mobilenetv2_100": "MobileNetV2",
          "mobilenetv3_large_100": "MobileNetV3-L", "vit_small_patch16_224": "ViT-S/16",
          "deit_small_patch16_224": "DeiT-S", "swin_tiny_patch4_window7_224": "Swin-T"}

# ------------------------------------------------------------------ perceptual hashes as uint64
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash64(img):
    """64-bit pHash of a PIL image as a numpy uint64 (same hash as prepare_split.py, packed)."""
    bits = np.asarray(imagehash.phash(img).hash, dtype=bool).ravel()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def hamming(a, b):
    """Element-wise Hamming distance between broadcastable uint64 arrays."""
    x = np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64))
    shape = x.shape
    x = np.ascontiguousarray(np.atleast_1d(x))
    d = _POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)
    return d.reshape(shape) if shape else d[0]


DIHEDRAL = {"identity": None, "flip_lr": Image.FLIP_LEFT_RIGHT, "flip_tb": Image.FLIP_TOP_BOTTOM,
            "rot90": Image.ROTATE_90, "rot180": Image.ROTATE_180, "rot270": Image.ROTATE_270,
            "transpose": Image.TRANSPOSE, "transverse": Image.TRANSVERSE}


def center_crop(img, frac):
    w, h = img.size; cw, ch = int(round(w * frac)), int(round(h * frac))
    l, t = (w - cw) // 2, (h - ch) // 2
    return img.crop((l, t, l + cw, t + ch))


def variant_hashes(img, crops=(0.9, 0.8), angles=()):
    """Hashes of the 8 dihedral transforms of the image, of centre crops, and of small rotations."""
    names, hs = [], []
    bases = [("full", img)] + [(f"crop{c:.2f}", center_crop(img, c)) for c in crops]
    for a in angles:  # small rotation, then crop the central 80% to drop the filled corners
        bases.append((f"rot{a:+d}", center_crop(img.rotate(a, resample=Image.BILINEAR), 0.8)))
    for bname, b in bases:
        for dname, op in DIHEDRAL.items():
            names.append(f"{bname}|{dname}")
            hs.append(phash64(b if op is None else b.transpose(op)))
    return names, np.array(hs, dtype=np.uint64)


# ------------------------------------------------------------------ union-find
class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
            return True
        return False

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


# ------------------------------------------------------------------ paired tests and intervals
def exact_mcnemar(correct_a, correct_b):
    """Exact (binomial) McNemar test. Returns b (only A correct), c (only B correct), two-sided P."""
    a = np.asarray(correct_a, bool); b_ = np.asarray(correct_b, bool)
    b = int((a & ~b_).sum()); c = int((~a & b_).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, float(p)


def holm(pvals):
    p = np.asarray(pvals, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def cluster_bootstrap(y_true, y_pred, clusters, stat, n_boot=2000, seed=0):
    """95% percentile interval of stat(y_true, y_pred), resampling clusters (e.g. source photographs)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, clusters = map(np.asarray, (y_true, y_pred, clusters))
    uniq = np.unique(clusters); idx = {c: np.nonzero(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y_true[pick])) < 2:
            continue
        vals.append(stat(y_true[pick], y_pred[pick]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ trained models
def load_trained(results_dir, model_name, n_classes, device="cpu"):
    """Rebuild a final model saved by train_eval.py and load its weights. Returns (model, run_config)."""
    import torch
    from models import build_model
    run = json.load(open(os.path.join(results_dir, model_name, "run_config.json")))
    model = build_model(model_name, n_classes, pretrained=False, img_size=run["img_size"], **run["hp"])
    sd = torch.load(os.path.join(results_dir, model_name, "final_model.pt"), map_location="cpu")
    model.load_state_dict(sd); model.to(device).eval()
    return model, run


def train_glcm_stats(split_df, seed, glcm_cache):
    """GLCM mean/SD of exactly the images the final model was trained on (train_eval.py, --mode test)."""
    from train_eval import inner_split
    dev = split_df[~split_df.is_test].reset_index(drop=True)
    tr, _ = inner_split(dev, seed)
    G = np.stack([glcm_cache[p] for p in tr.path])
    return G.mean(0), G.std(0) + 1e-6


def class_order(split_df):
    return split_df.sort_values("label").class_name.unique().tolist()


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
