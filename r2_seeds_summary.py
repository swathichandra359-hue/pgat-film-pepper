"""Round 2, N3/N6 - held-out test results over several training seeds, and the condensed Table 4.

Reads test_metrics.json of every model in each --results directory (one per seed) and writes:
  test_seeds_per_run.csv   one row per (seed, model)
  test_seeds_summary.csv   mean +/- SD over seeds, and the error count of each seed (e.g. "0/1/0")
  test_seeds_mcnemar.csv   exact McNemar test vs the proposed model, per seed, Holm over 15 comparisons
  table4_condensed.md      Table 4 with all models at 100% on every metric and seed collapsed to one line

Example:
  python r2_seeds_summary.py --results results/bell results/bell_s43 results/bell_s44 --out r2/seeds_bell
"""
import argparse, os, json
import numpy as np
import pandas as pd

from r2_utils import ALL_MODELS, OURS, PRETTY, exact_mcnemar, holm

METRICS = ["accuracy", "balanced_accuracy", "precision_macro", "sensitivity_macro", "specificity_macro",
           "f1_macro", "roc_auc", "kappa", "mcc"]
SHORT = ["Acc.", "Bal. acc.", "Prec.", "Sens.", "Spec.", "F1", "AUC", "κ", "MCC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ours", default="proposed")
    ap.add_argument("--include_ablations", action="store_true", help="also list ablations in the condensed table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, preds = [], {}
    for res in a.results:
        run = os.path.basename(os.path.normpath(res))
        for m in ALL_MODELS:
            f = os.path.join(res, m, "test_metrics.json")
            if not os.path.exists(f):
                continue
            r = json.load(open(f)); cfg = json.load(open(os.path.join(res, m, "run_config.json")))
            p = pd.read_csv(os.path.join(res, m, "test_predictions.csv"))
            preds[(run, m)] = (p.pred == p.label).values
            rows.append(dict(run=run, seed=cfg["seed"], torch=cfg.get("torch"), model=m, errors=int((p.pred != p.label).sum()),
                             **{k: r[k] for k in METRICS}, n=r["n"]))
    per = pd.DataFrame(rows); per.to_csv(os.path.join(a.out, "test_seeds_per_run.csv"), index=False)
    order = [m for m in ALL_MODELS if m in set(per.model)]
    g = per.groupby("model")
    summ = g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std(ddof=1).add_suffix("_sd"))
    summ["errors_per_seed"] = g.apply(lambda d: "/".join(str(e) for e in d.sort_values("seed").errors))
    summ["n_seeds"] = g.size(); summ = summ.loc[order]
    summ.to_csv(os.path.join(a.out, "test_seeds_summary.csv"))

    sig = []
    for run in per.run.unique():
        if (run, a.ours) not in preds:
            continue
        rr = [dict(run=run, comparison=f"{a.ours} vs {m}", **dict(zip(("b", "c", "p"), exact_mcnemar(preds[(run, a.ours)], preds[(run, m)]))))
              for m in order if m != a.ours and (run, m) in preds]
        for r, q in zip(rr, holm([r["p"] for r in rr])):
            r["p_holm"] = q; r["family"] = len(rr)
        sig += rr
    pd.DataFrame(sig).to_csv(os.path.join(a.out, "test_seeds_mcnemar.csv"), index=False)

    # ---- condensed Table 4
    seeds = sorted(per.seed.unique())
    perfect = [m for m in order if (per[per.model == m][METRICS] >= 1 - 1e-9).all().all()]
    show = [m for m in order if m not in perfect and (a.include_ablations or m not in OURS[1:])]
    n = int(per.n.iloc[0])
    lines = [f"Held-out test set (n = {n}); mean ± SD over seeds {', '.join(map(str, seeds))}", "",
             "| Model | Errors per seed | " + " | ".join(SHORT) + " |", "|" + "---|" * (len(SHORT) + 2)]
    for m in show:
        cells = []
        for k in METRICS:
            mu, sd = 100 * summ.loc[m, f"{k}_mean"], 100 * summ.loc[m, f"{k}_sd"]
            cells.append(f"{mu:.2f}" if (np.isnan(sd) or sd == 0) else f"{mu:.2f} ± {sd:.2f}")
        lines.append(f"| {PRETTY.get(m, m)} | {summ.loc[m, 'errors_per_seed']} | " + " | ".join(cells) + " |")
    shown_perfect = [m for m in perfect if a.include_ablations or m not in OURS[1:]]
    if shown_perfect:
        lines.append(f"| {', '.join(PRETTY.get(m, m) for m in shown_perfect)} | 0 for every seed | "
                     f"all metrics 100.00 for every seed |" + " |" * (len(SHORT) - 1))
    if sig:
        s = pd.DataFrame(sig)
        lines += ["", f"Exact McNemar vs {a.ours}, Holm over {int(s.family.max())} comparisons per seed: "
                  f"smallest adjusted P = {s.p_holm.min():.3f}"]
    open(os.path.join(a.out, "table4_condensed.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
