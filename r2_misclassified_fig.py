"""Round 2, N4 - figure of every misclassified held-out test image, across all models (and seeds).

Reads test_predictions.csv of every model in each --results directory, groups errors by image, and draws
one panel per misclassified image with its true class and, for each model that got it wrong, the
predicted class and probability. Writes misclassified_test.png/.pdf and misclassified_test.csv.

Example:
  python r2_misclassified_fig.py --results results/bell results/bell_s43 results/bell_s44 --out r2/miscls_bell
"""
import argparse, os, glob, textwrap
import numpy as np
import pandas as pd
from PIL import Image

from r2_utils import ALL_MODELS, PRETTY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for res in a.results:
        run = os.path.basename(os.path.normpath(res))
        for f in glob.glob(os.path.join(res, "*", "test_predictions.csv")):
            m = os.path.basename(os.path.dirname(f))
            d = pd.read_csv(f); classes = d.sort_values("label").class_name.unique().tolist()
            probcols = [c for c in d.columns if c.startswith("prob_")]
            bad = d[d.pred != d.label]
            for _, r in bad.iterrows():
                rows.append(dict(path=r.path, true=r.class_name, run=run, model=m,
                                 predicted=probcols[int(r.pred)][5:], p_pred=float(r[probcols[int(r.pred)]])))
    E = pd.DataFrame(rows, columns=["path", "true", "run", "model", "predicted", "p_pred"])
    E.to_csv(os.path.join(a.out, "misclassified_test.csv"), index=False)
    if not len(E):
        print("no misclassified test images"); return
    imgs = E.groupby(["path", "true"]).size().sort_values(ascending=False).reset_index(name="n_errors")
    print(f"{len(imgs)} distinct misclassified test images, {len(E)} errors in total")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = min(a.cols, len(imgs)); rows_ = int(np.ceil(len(imgs) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(2.6 * cols, 3.3 * rows_), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    multi = len(a.results) > 1
    for k, r in imgs.iterrows():
        ax = axes.ravel()[k]
        ax.imshow(Image.open(r.path).convert("RGB").resize((224, 224)))
        e = E[E.path == r.path]
        who = [f"{PRETTY.get(x.model, x.model)}{' [' + x.run + ']' if multi else ''}: {x.predicted} ({x.p_pred:.2f})"
               for x in e.itertuples()]
        title = f"({chr(97 + k) if k < 26 else k}) true: {r.true}\n" + "\n".join(textwrap.shorten(w, 46) for w in who[:6])
        if len(who) > 6:
            title += f"\n+{len(who) - 6} more"
        ax.set_title(title, fontsize=6, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"misclassified_test.{ext}"), dpi=300)
    print("saved", os.path.join(a.out, "misclassified_test.png"))


if __name__ == "__main__":
    main()
