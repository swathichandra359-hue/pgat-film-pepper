"""Round 2, N3 - hyperparameter search beyond the Round 1 boundary, and equal-budget tuning of baselines.

--target proposed  : grid over feature neighbours k in {12, 16, 24, 48} and heads M in {1, 2}, with the other
                     settings fixed at the Round 1 choice (d = 256, L = 2, dropout = 0.3). k = 48 links every
                     node to every other node of the 7 x 7 grid. 8 configurations; (k = 12, M = 2) is the Round 1
                     choice and is re-scored as the reference.
--target <timm>    : 12 trials (the same budget as the Round 1 PGAT-FiLM search) over learning rate
                     {1e-4, 3e-4, 1e-3} x weight decay {1e-4, 1e-3, 1e-2, 5e-2}, e.g. resnet50 or
                     swin_tiny_patch4_window7_224.

Selection uses exactly the Round 1 protocol (tune.py): the same selection / training / early-stopping sets
of the development data, up to 15 epochs, highest balanced accuracy on the selection set (ties: macro-F1).
The held-out test set is never read. If several configurations tie, the reference (Round 1 / default)
configuration is kept; the selection-set log-loss is recorded for information only.

Outputs (in --out): tuning_<target>.csv, best_<target>.json (with "changed": true/false).

Example:
  python r2_tune_extended.py --split splits/bell_split.csv --out results/bell --target proposed
  python r2_tune_extended.py --split splits/bell_split.csv --out results/bell --target swin_tiny_patch4_window7_224
"""
import argparse, os, json, itertools
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss

from common import load_or_compute_glcm, compute_metrics, save_json
from models import uses_glcm
from train_eval import inner_split, train_one

ROUND1 = dict(d=256, heads=2, layers=2, k=12, dropout=0.3)
DEFAULT_OPT = dict(lr=3e-4, wd=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="proposed")
    ap.add_argument("--round1_params", default=None, help="best_params.json from Round 1 (default: d256 M2 L2 k12 p0.3)")
    ap.add_argument("--ks", type=int, nargs="*", default=[12, 16, 24, 48])
    ap.add_argument("--heads", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--max_trials", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.split); n_classes = df.label.nunique()
    dev = df[~df.is_test].reset_index(drop=True)
    tr_all, sel = inner_split(dev, a.seed + 1000)               # identical to tune.py
    tr, va = inner_split(tr_all, a.seed + 2000)
    a.model = "proposed" if a.target == "proposed" else a.target
    glcm = load_or_compute_glcm(df, os.path.splitext(a.split)[0] + "_glcm.npz") if uses_glcm(a.model) else None

    if a.target == "proposed":
        base = json.load(open(a.round1_params)) if a.round1_params else dict(ROUND1)
        configs = []
        for k, h in itertools.product(a.ks, a.heads):
            if base["d"] % h:
                continue
            configs.append(dict(hp={**base, "k": k, "heads": h}, opt=dict(DEFAULT_OPT)))
        ref = dict(hp=base, opt=dict(DEFAULT_OPT))
    else:
        configs = [dict(hp={}, opt=dict(lr=lr, wd=wd)) for lr in (1e-4, 3e-4, 1e-3) for wd in (1e-4, 1e-3, 1e-2, 5e-2)]
        ref = dict(hp={}, opt=dict(DEFAULT_OPT))
    configs = [ref] + [c for c in configs if c != ref]           # reference is always scored first
    configs = configs[: a.max_trials]

    rows = []
    for t, cfg in enumerate(configs):
        a.hp, a.lr, a.wd = cfg["hp"], cfg["opt"]["lr"], cfg["opt"]["wd"]
        print(f"[{a.target}] trial {t + 1}/{len(configs)}: hp={a.hp} lr={a.lr} wd={a.wd}")
        _, y, p, tt, hist = train_one(tr, va, sel, a, n_classes, glcm, a.seed, device)
        m, _ = compute_metrics(y, p, n_classes)
        rows.append({**{f"hp_{k}": v for k, v in a.hp.items()}, "lr": a.lr, "wd": a.wd,
                     "reference": cfg == ref, "selection_bal_acc": m["balanced_accuracy"], "selection_f1": m["f1_macro"],
                     "selection_logloss": log_loss(y, np.clip(p, 1e-7, 1), labels=list(range(n_classes))),
                     "epochs_run": len(hist), "train_time_s": tt})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"tuning_{a.target}.csv"), index=False)

    res = pd.DataFrame(rows)
    top = res[(res.selection_bal_acc == res.selection_bal_acc.max())]
    top = top[top.selection_f1 == top.selection_f1.max()]
    best_row = top[top.reference].iloc[0] if top.reference.any() else top.iloc[0]   # ties keep the reference
    best = dict(hp={k[3:]: (float(best_row[k]) if k == "hp_dropout" else int(best_row[k]))
                    for k in res.columns if k.startswith("hp_")},
                lr=float(best_row.lr), wd=float(best_row.wd), changed=not bool(best_row.reference),
                n_configs=len(res), n_tied_at_top=int(len(top)),
                n_train=len(tr), n_earlystop=len(va), n_selection=len(sel))
    save_json(best, os.path.join(a.out, f"best_{a.target}.json"))
    if a.target == "proposed" and best["changed"]:
        save_json(best["hp"], os.path.join(a.out, "best_params_extended.json"))
    print(res.to_string(index=False)); print("selected:", best)


if __name__ == "__main__":
    main()
