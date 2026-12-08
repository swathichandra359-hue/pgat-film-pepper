"""Round 2, N4 - per-class cross-validation errors from cv_predictions.csv (written by train_eval.py).

For each model: per-class error rate (1 - recall) as mean +/- SD over the 15 CV runs, the pooled
confusion matrix over all runs (each development image is predicted once per repeat, i.e. 3 times), the
error count for every ordered class pair, and the development images misclassified in at least
--min_repeats of the 3 repeats by at least --min_models models (candidates for label noise or hard cases).
If a Round 1 cv_metrics.csv is given with --round1, the re-run accuracies are compared with it.

Example:
  python r2_cv_perclass.py --results results/black_cvpred --out r2/cv_perclass_black --round1 results/black
"""
import argparse, os, glob
import numpy as np
import pandas as pd

from r2_utils import ALL_MODELS, PRETTY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round1", default=None, help="Round 1 results directory, to check that CV re-runs reproduce")
    ap.add_argument("--min_repeats", type=int, default=2)
    ap.add_argument("--min_models", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = {os.path.basename(os.path.dirname(f)): f for f in glob.glob(os.path.join(a.results, "*", "cv_predictions.csv"))}
    models = [m for m in ALL_MODELS if m in files] + sorted(set(files) - set(ALL_MODELS))
    assert models, f"no cv_predictions.csv under {a.results}"
    classes = None; per_class, pairs, pooled, wrong, repro = [], [], {}, [], []
    for m in models:
        d = pd.read_csv(files[m])
        if classes is None:
            classes = d.sort_values("label").class_name.unique().tolist()
        K = len(classes); d["run"] = d.repeat + "_f" + d.fold.astype(str)
        # per-run per-class error
        e = d.assign(err=d.pred != d.label).groupby(["run", "class_name"]).err.mean().unstack()
        per_class.append(dict(model=m, **{f"{c}_err_mean": 100 * e[c].mean() for c in classes},
                              **{f"{c}_err_sd": 100 * e[c].std(ddof=1) for c in classes},
                              overall_err_mean=100 * d.assign(err=d.pred != d.label).groupby("run").err.mean().mean()))
        cm = pd.crosstab(pd.Categorical(d.label, range(K)), pd.Categorical(d.pred, range(K)), dropna=False).values
        pooled[m] = cm
        row = dict(model=m)
        for i in range(K):
            for j in range(K):
                if i != j:
                    row[f"{classes[i]} -> {classes[j]}"] = int(cm[i, j])
        pairs.append(row)
        w = d[d.pred != d.label].groupby(["path", "class_name"]).agg(n_repeats_wrong=("repeat", "nunique"),
                                                                      predicted_as=("pred", lambda s: ",".join(classes[k] for k in sorted(set(s)))))
        w = w.reset_index(); w["model"] = m; wrong.append(w)
        if a.round1 and os.path.exists(os.path.join(a.round1, m, "cv_metrics.csv")):
            old = pd.read_csv(os.path.join(a.round1, m, "cv_metrics.csv"))
            new = d.groupby("run").apply(lambda g: (g.pred == g.label).mean())
            repro.append(dict(model=m, round1_mean_acc=100 * old.accuracy.mean(), rerun_mean_acc=100 * new.mean(),
                              round1_sd=100 * old.accuracy.std(ddof=1), rerun_sd=100 * new.std(ddof=1)))
    pc = pd.DataFrame(per_class); pc.to_csv(os.path.join(a.out, "cv_per_class_error.csv"), index=False)
    pr = pd.DataFrame(pairs); pr.to_csv(os.path.join(a.out, "cv_confusion_pairs.csv"), index=False)
    pd.DataFrame(sum((pooled[m].tolist() for m in models), []),
                 index=pd.MultiIndex.from_product([models, classes]), columns=classes).to_csv(os.path.join(a.out, "cv_pooled_confusion.csv"))
    W = pd.concat(wrong) if wrong else pd.DataFrame()
    if len(W):
        hard = W[W.n_repeats_wrong >= a.min_repeats].groupby(["path", "class_name"]).agg(
            n_models=("model", "nunique"), models=("model", lambda s: ",".join(s)), predicted_as=("predicted_as", "first"))
        hard = hard[hard.n_models >= a.min_models].sort_values("n_models", ascending=False).reset_index()
        hard.to_csv(os.path.join(a.out, "cv_hard_images.csv"), index=False)
    if repro:
        pd.DataFrame(repro).to_csv(os.path.join(a.out, "cv_reproducibility.csv"), index=False)

    lines = ["| Model | " + " | ".join(f"{c} error (%)" for c in classes) + " | Most frequent confusion |",
             "|" + "---|" * (len(classes) + 2)]
    for _, r in pc.iterrows():
        pp = pr[pr.model == r.model].drop(columns="model").iloc[0]
        top = pp.idxmax() if pp.max() > 0 else "none"
        lines.append(f"| {PRETTY.get(r.model, r.model)} | " +
                     " | ".join(f"{r[f'{c}_err_mean']:.2f} ± {r[f'{c}_err_sd']:.2f}" for c in classes) +
                     f" | {top} ({int(pp.max())}) |")
    tot = pr.drop(columns="model").sum()
    lines += ["", "Pooled over all models, errors per ordered class pair (true -> predicted): " +
              "; ".join(f"{k}: {int(v)}" for k, v in tot.sort_values(ascending=False).items())]
    if repro:
        rp = pd.DataFrame(repro); lines += ["", "Re-run vs Round 1 mean CV accuracy (max abs. difference): "
                                            f"{(rp.rerun_mean_acc - rp.round1_mean_acc).abs().max():.2f} pp"]
    open(os.path.join(a.out, "cv_per_class.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
