"""Round 2 runner (reviewer items N1-N4) for one dataset. Safe to stop and restart: finished work is skipped.

Steps (run in this order; --steps accepts several):
  resplit   N2  merge confirmed copies (hash <= 6 bits under any flip/rotation/crop AND SSIM >= 0.90) into common
                groups, rebuild the split with the same procedure and seed, and install it as splits/<name>_split.csv
                (the Round 1 split is kept as splits/<name>_split_round1.csv); run together with round1, in ONE session
  round1        re-run the complete Round 1 protocol on the current split: tuning (12 trials), CV + test for all
                16 models (per-image CV predictions are now saved), tables, Grad-CAM
  dup       N2  transform-invariant near-duplicate check of the Round 1 split (CPU, minutes)
  seeds     N3  final models (all 16) trained on the development set with seeds 42, 43, 44 and evaluated
                once on the held-out test set; weights are kept for the external test
  tune      N3  PGAT-FiLM search beyond the boundary (k > 12, M = 1); equal-budget tuning of ResNet-50 and
                Swin-T; models whose selected configuration changed are re-trained (CV + 3 seeds)
  plantdoc  N1  (bell only) PlantDoc field images, whole photos and single-leaf crops, all trained models
  masked    N4  (bell only) leaf-only / background-only / corners-only controls, ResNet-50 and PGAT-FiLM, 3 seeds
  cvpred    N4  CV re-run that stores per-image predictions -> per-class CV errors
  figures   N4  misclassified test images; condensed Table 4; seed summary

Examples:
  python r2_run.py --name black --steps dup
  python r2_run.py --name bell  --steps seeds plantdoc --plantdoc_cls PlantDoc-Dataset --plantdoc_det PlantDoc-Object-Detection-Dataset
  python r2_run.py --name black --steps seeds tune cvpred figures --class_weight
"""
import argparse, os, subprocess, sys, json, shutil

from r2_utils import OURS, BASELINES

SEEDS = [42, 43, 44]


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"Step failed: {' '.join(cmd)}")


def res_dir(name, seed, tag=""):
    return os.path.join("results", f"{name}{tag}" + ("" if seed == 42 else f"_s{seed}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="bell or black")
    ap.add_argument("--steps", nargs="+", required=True)
    ap.add_argument("--split", default=None, help="default: splits/<name>_split.csv (the Round 1 split)")
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--models", nargs="*", default=None, help="restrict seeds/cvpred to these models")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--plantdoc_cls", default="PlantDoc-Dataset")
    ap.add_argument("--plantdoc_det", default="PlantDoc-Object-Detection-Dataset")
    ap.add_argument("--seg_root", default=None, help="segmented PlantVillage folder (masked step)")
    ap.add_argument("--cvpred_models", nargs="*", default=["proposed"] + BASELINES)
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 epoch, 1 CV fold, 2 trials")
    ap.add_argument("--no_pretrained", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    split = a.split or os.path.join("splits", f"{a.name}_split.csv")
    assert os.path.exists(split), f"{split} not found: copy the Round 1 split file into splits/ first"
    params = os.path.join("results", a.name, "best_params.json")
    extra = ["--workers", a.workers] + (["--class_weight"] if a.class_weight else []) + \
        (["--no_pretrained", "--img_size", "64"] if a.no_pretrained else [])
    quick = ["--epochs", "1"] if a.quick else []
    models = a.models or (OURS + BASELINES)
    os.makedirs("r2", exist_ok=True)

    def train(model, out, mode, seed, prm=None, sp=split, opt=()):
        if os.path.exists(os.path.join(out, model, "test_metrics.json" if mode != "cv" else "cv_summary.csv")):
            print(f"{out}/{model}: done, skipping"); return
        cmd = ["train_eval.py", "--split", sp, "--model", model, "--out", out, "--mode", mode,
               "--seed", str(seed)] + extra + quick + list(opt)
        if mode != "test" and a.quick:
            cmd += ["--max_folds", "1"]
        if model in OURS:
            cmd += ["--params", prm or params]
        run(cmd)

    if not os.path.exists(params) and "round1" not in a.steps and "resplit" not in a.steps and \
            any(s in a.steps for s in ("seeds", "tune", "masked", "cvpred")):
        os.makedirs(os.path.dirname(params), exist_ok=True)
        json.dump(dict(d=256, heads=2, layers=2, k=12, dropout=0.3), open(params, "w"))
        print(f"{params} not found - wrote the Round 1 selection (d 256, M 2, L 2, k 12, dropout 0.3)")

    if "resplit" in a.steps:
        out = f"r2/dup_{a.name}_v2"
        run(["r2_dup_check.py", "--split", split, "--name", a.name, "--out", out, "--thresh", "6",
             "--ssim_min", "0.90", "--resplit"])
        v2 = os.path.join(out, f"{a.name}_split_v2.csv")
        shutil.copy(split, os.path.join("splits", f"{a.name}_split_round1.csv"))
        shutil.copy(v2, split)
        shutil.copy(os.path.join(out, f"{a.name}_counts_v2.csv"), os.path.join("splits", f"{a.name}_counts.csv"))
        shutil.rmtree(os.path.join("results", a.name), ignore_errors=True)   # Round 1 copies no longer apply
        print(f"new split installed as {split}; Round 1 split kept as splits/{a.name}_split_round1.csv")

    if "round1" in a.steps:
        out = os.path.join("results", a.name)
        if not os.path.exists(os.path.join(out, "best_params.json")):
            run(["tune.py", "--split", split, "--out", out] + extra + (["--trials", "2", "--epochs", "1"] if a.quick else []))
        for m in models:
            train(m, out, "both", 42)
        run(["make_tables.py", "--results", out, "--split", split])
        run(["gradcam.py", "--split", split, "--results", out, "--n", "8"])

    if "dup" in a.steps:
        run(["r2_dup_check.py", "--split", split, "--name", a.name, "--out", f"r2/dup_{a.name}"])
        s = json.load(open(f"r2/dup_{a.name}/summary.json"))
        if s["new_dev_test"] or s["new_dev_across_cv_folds"]:
            print(f"\n*** {s['new_dev_test']} dev-test and {s['new_dev_across_cv_folds']} cross-fold matches found. Inspect "
                  f"r2/dup_{a.name}/new_matches.png; if they are real copies, run\n    python r2_dup_check.py --split {split} "
                  f"--name {a.name} --out r2/dup_{a.name} --resplit\nand re-run Round 1 (run_all.py) on the v2 split "
                  f"before any other Round 2 step. ***")
        else:
            print("\nNo new dev-test or cross-fold matches: the Round 1 split stands.")

    if "seeds" in a.steps:
        for s in a.seeds:
            for m in models:
                train(m, res_dir(a.name, s), "test", s)

    if "tune" in a.steps:
        tq = ["--max_trials", "2", "--epochs", "1"] if a.quick else []
        rp = ["--round1_params", params] if os.path.exists(params) else []
        for target in ["proposed", "resnet50", "swin_tiny_patch4_window7_224"]:
            out = os.path.join("results", a.name)
            if not os.path.exists(os.path.join(out, f"best_{target}.json")):
                run(["r2_tune_extended.py", "--split", split, "--out", out, "--target", target] + extra + tq +
                    (rp if target == "proposed" else []))
            best = json.load(open(os.path.join(out, f"best_{target}.json")))
            if not best["changed"]:
                print(f"{target}: Round 1 / default configuration retained"); continue
            print(f"{target}: new configuration selected {best} -> re-training (CV + seeds)")
            tag = "_retuned"
            prm = os.path.join(out, "best_params_extended.json") if target == "proposed" else None
            opt = [] if target == "proposed" else ["--lr", str(best["lr"]), "--wd", str(best["wd"])]
            train(target, res_dir(a.name, 42, tag), "cv", 42, prm, opt=opt)
            for s in a.seeds:
                train(target, res_dir(a.name, s, tag), "test", s, prm, opt=opt)

    if "plantdoc" in a.steps:
        assert a.name == "bell", "PlantDoc contains bell pepper only"
        if not os.path.exists("data_ext/plantdoc_full.csv"):
            run(["r2_prepare_plantdoc.py", "--cls_repo", a.plantdoc_cls, "--det_repo", a.plantdoc_det,
                 "--train_split", split, "--out", "data_ext"])
        dirs = [d for d in (res_dir(a.name, s) for s in a.seeds) if os.path.isdir(d)]
        for ext in ("plantdoc_full", "plantdoc_crops"):
            run(["r2_eval_external.py", "--train_split", split, "--ext_split", f"data_ext/{ext}.csv",
                 "--results"] + dirs + ["--out", f"r2/{ext}", "--workers", a.workers])

    if "masked" in a.steps:
        assert a.name == "bell", "the masked control is defined for the bell pepper data"
        if not os.path.exists(f"data_masked/{a.name}_leaf_only_split.csv"):
            run(["r2_make_masked.py", "--split", split, "--name", a.name, "--out", "data_masked"] +
                (["--seg_root", a.seg_root] if a.seg_root else []))
        for v, ms in (("leaf_only", ["resnet50", "proposed"]), ("background_only", ["resnet50"]),
                      ("corners_only", ["resnet50"])):
            for s in a.seeds:
                for m in ms:
                    train(m, res_dir(a.name, s, f"_{v}"), "test", s, sp=f"data_masked/{a.name}_{v}_split.csv")
        for v in ("leaf_only", "background_only", "corners_only"):
            run(["r2_seeds_summary.py", "--results"] + [res_dir(a.name, s, f"_{v}") for s in a.seeds] +
                ["--out", f"r2/masked_{a.name}/{v}", "--include_ablations"])

    if "cvpred" in a.steps:
        base = os.path.join("results", a.name)
        if all(os.path.exists(os.path.join(base, m, "cv_predictions.csv")) for m in a.cvpred_models):
            out = base                                   # round1 re-run already stored per-image CV predictions
        else:
            out = os.path.join("results", f"{a.name}_cvpred")
            for m in a.cvpred_models:
                train(m, out, "cv", 42)
        run(["r2_cv_perclass.py", "--results", out, "--out", f"r2/cv_perclass_{a.name}"] +
            ([] if out == base else ["--round1", base]))

    if "figures" in a.steps:
        dirs = [d for d in (res_dir(a.name, s) for s in a.seeds) if os.path.isdir(d)]
        run(["r2_misclassified_fig.py", "--results"] + dirs + ["--out", f"r2/miscls_{a.name}"])
        run(["r2_misclassified_fig.py", "--results", res_dir(a.name, 42), "--out", f"r2/miscls_{a.name}_seed42"])
        run(["r2_seeds_summary.py", "--results"] + dirs + ["--out", f"r2/seeds_{a.name}"])
    print("\nRound 2 steps finished:", a.steps)


if __name__ == "__main__":
    main()
