"""Round 2, N1 - evaluate already-trained final models on an external (field) test set. No retraining.

For every model folder in each --results directory (one directory per seed, e.g. results/bell,
results/bell_s43, results/bell_s44) that contains final_model.pt, the model is rebuilt, its weights are
loaded, the GLCM features are standardised with the statistics of the images that model was trained on,
and the external images are classified with the evaluation transform used for the held-out test set.

Outputs in --out:
  external_per_run.csv       one row per (seed, model): all metrics, in-distribution test accuracy, drop
  external_summary.csv       mean +/- SD over seeds per model, with the drop in accuracy / balanced accuracy
  external_significance.csv  exact McNemar test, proposed vs every other model, per seed, Holm-adjusted
                             over the 15 comparisons (10 baselines + 5 ablations) of that seed
  predictions/<run>__<model>.csv
  external_table.md          ready-to-paste Markdown table

Example:
  python r2_eval_external.py --train_split splits/bell_split.csv --ext_split data_ext/plantdoc_full.csv \
      --results results/bell results/bell_s43 results/bell_s44 --out r2/plantdoc_full
"""
import argparse, os, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from common import build_transforms, load_or_compute_glcm, LeafDataset, compute_metrics
from models import uses_glcm
from train_eval import predict
from r2_utils import (ALL_MODELS, PRETTY, load_trained, train_glcm_stats, class_order, exact_mcnemar, holm,
                      cluster_bootstrap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_split", required=True)
    ap.add_argument("--ext_split", required=True)
    ap.add_argument("--results", nargs="+", required=True, help="one results directory per seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--ours", default="proposed")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = pd.read_csv(a.train_split); ext = pd.read_csv(a.ext_split).reset_index(drop=True)
    classes = class_order(tr); n_classes = len(classes)
    assert set(ext.class_name) <= set(classes), f"external classes {set(ext.class_name)} not in {classes}"
    for c in ext.class_name.unique():               # labels must use the training class indices
        assert (ext[ext.class_name == c].label == classes.index(c)).all()
    glcm_tr = load_or_compute_glcm(tr, os.path.splitext(a.train_split)[0] + "_glcm.npz")
    glcm_ext = load_or_compute_glcm(ext, os.path.splitext(a.ext_split)[0] + "_glcm.npz")
    glcm = {**glcm_tr, **glcm_ext}

    rows, correct = [], {}
    for res in a.results:
        run_name = os.path.basename(os.path.normpath(res))
        models = a.models or [m for m in ALL_MODELS if os.path.exists(os.path.join(res, m, "final_model.pt"))]
        for m in models:
            model, run = load_trained(res, m, n_classes, device)
            _, eval_tf = build_transforms(run["img_size"])
            if uses_glcm(m):
                mu, sd = train_glcm_stats(tr, run["seed"], glcm_tr)
                ds = LeafDataset(ext, eval_tf, glcm, mu, sd)
            else:
                ds = LeafDataset(ext, eval_tf)
            dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
            y, p = predict(model, dl, device)
            met, cm = compute_metrics(y, p, n_classes)
            pred = p.argmax(1)
            lo, hi = cluster_bootstrap(y, pred, ext.group, accuracy_score, a.n_boot)
            blo, bhi = cluster_bootstrap(y, pred, ext.group, balanced_accuracy_score, a.n_boot)
            idt = json.load(open(os.path.join(res, m, "test_metrics.json")))
            row = dict(run=run_name, seed=run["seed"], model=m, **met, acc_ci_low=lo, acc_ci_high=hi,
                       balacc_ci_low=blo, balacc_ci_high=bhi,
                       id_test_accuracy=idt["accuracy"], id_test_balanced_accuracy=idt["balanced_accuracy"],
                       drop_accuracy_pp=100 * (idt["accuracy"] - met["accuracy"]),
                       drop_balanced_accuracy_pp=100 * (idt["balanced_accuracy"] - met["balanced_accuracy"]))
            for i, ci in enumerate(classes):              # per-class recall on field images
                row[f"recall_{ci}"] = cm[i, i] / max(1, cm[i].sum())
            rows.append(row); correct[(run_name, m)] = pred == y
            out = ext[["path", "label", "class_name", "group"]].copy(); out["pred"] = pred
            for k, c in enumerate(classes):
                out[f"prob_{c}"] = p[:, k]
            out.to_csv(os.path.join(a.out, "predictions", f"{run_name}__{m}.csv"), index=False)
            print(f"{run_name:>14s} {m:30s} acc {100 * met['accuracy']:6.2f}  bal {100 * met['balanced_accuracy']:6.2f}"
                  f"  AUC {100 * met['roc_auc']:6.2f}  (in-distribution {100 * idt['accuracy']:.2f})")
            del model; torch.cuda.empty_cache() if device.type == "cuda" else None
    per = pd.DataFrame(rows); per.to_csv(os.path.join(a.out, "external_per_run.csv"), index=False)

    # ---- mean +/- SD over seeds
    keys = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "mcc", "drop_accuracy_pp",
            "drop_balanced_accuracy_pp"] + [f"recall_{c}" for c in classes]
    g = per.groupby("model")[keys]
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(per.groupby("model").size().rename("n_seeds"))
    order = [m for m in ALL_MODELS if m in summ.index]
    summ = summ.loc[order]; summ.to_csv(os.path.join(a.out, "external_summary.csv"))

    # ---- paired tests vs the proposed model, per seed, Holm over the 15 comparisons of that seed
    sig = []
    for run_name in per.run.unique():
        if (run_name, a.ours) not in correct:
            continue
        rr = []
        for m in order:
            if m == a.ours or (run_name, m) not in correct:
                continue
            b, c, p = exact_mcnemar(correct[(run_name, a.ours)], correct[(run_name, m)])
            rr.append(dict(run=run_name, comparison=f"{a.ours} vs {m}", b_only_ours_correct=b, c_only_other_correct=c,
                           p_mcnemar=p))
        if rr:
            ph = holm([r["p_mcnemar"] for r in rr])
            for r, q in zip(rr, ph):
                r["p_holm"] = q; r["holm_family_size"] = len(rr)
            sig += rr
    pd.DataFrame(sig).to_csv(os.path.join(a.out, "external_significance.csv"), index=False)

    # ---- Markdown table
    def ms(m, k, scale=100):
        mu, sd = summ.loc[m, f"{k}_mean"] * scale, summ.loc[m, f"{k}_sd"] * scale
        return f"{mu:.2f}" if np.isnan(sd) else f"{mu:.2f} ± {sd:.2f}"
    lines = [f"External test set: {os.path.basename(a.ext_split)} (n = {len(ext)}; " +
             ", ".join(f"{c} {int((ext.class_name == c).sum())}" for c in classes) + ")", "",
             "| Model | Accuracy | Balanced acc. | Macro-F1 | AUC | MCC | Drop in acc. (pp) | " +
             " | ".join(f"Recall {c}" for c in classes) + " |",
             "|" + "---|" * (7 + len(classes))]
    for m in order:
        lines.append(f"| {PRETTY.get(m, m)} | {ms(m, 'accuracy')} | {ms(m, 'balanced_accuracy')} | {ms(m, 'f1_macro')} | "
                     f"{ms(m, 'roc_auc')} | {ms(m, 'mcc')} | {ms(m, 'drop_accuracy_pp', 1)} | " +
                     " | ".join(ms(m, f"recall_{c}") for c in classes) + " |")
    lines += ["", f"Mean ± SD over {per.run.nunique()} seed(s). Drop = in-distribution test accuracy minus field accuracy."]
    if sig:
        s = pd.DataFrame(sig)
        lines += ["", f"Smallest Holm-adjusted McNemar P (proposed vs any model, any seed): {s.p_holm.min():.3f}; "
                  f"comparisons with P_holm < 0.05: {(s.p_holm < 0.05).sum()} of {len(s)}."]
    open(os.path.join(a.out, "external_table.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
