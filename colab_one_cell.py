# ===== Round 2 on Colab: everything in one cell =====
DATASET = "black"
STEPS   = ["resplit", "round1", "seeds", "tune", "cvpred", "figures"]

import os, sys, glob, shutil, zipfile, subprocess
from google.colab import files
IN = "/content/kin"; os.makedirs(IN, exist_ok=True)
WORK = "/kaggle/working"                      # the Round 1 split lists images under this folder
try:
    os.makedirs(WORK, exist_ok=True); open(f"{WORK}/.write_test", "w").write("ok")
except OSError:
    WORK = "/content/work"; os.makedirs(WORK, exist_ok=True)
print("working folder:", WORK)

# --- the two zips (already uploaded to /content; asks again only if missing)
zips = [f for f in os.listdir("/content") if f.endswith(".zip")]
if not (any("code" in z for z in zips) and any("round1" in z for z in zips)):
    zips = list(files.upload())
for z in zips:
    if "code" in z:
        zipfile.ZipFile(f"/content/{z}").extractall(f"{IN}/code")
    elif "round1" in z:
        zipfile.ZipFile(f"/content/{z}").extractall(f"{IN}/r1")
src = os.path.dirname(glob.glob(f"{IN}/code/**/r2_run.py", recursive=True)[0])
for f in os.listdir(src):
    if f.endswith((".py", ".txt", ".md")):
        shutil.copy(os.path.join(src, f), WORK)
os.chdir(WORK); print("code ready in", WORK)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imagehash", "timm", "fvcore", "tabulate", "kagglehub"], check=True)

# --- images (read straight from the Kaggle download; nothing is copied)
import kagglehub
IMG = (".jpg", ".jpeg", ".png", ".bmp")
def image_dirs(root):
    out = {}
    for d, _, fs in os.walk(root, followlinks=True):
        n = sum(f.lower().endswith(IMG) for f in fs)
        if n: out[d] = n
    return out
if DATASET == "black":
    root = kagglehub.dataset_download("udi17live/black-pepper-leaf-blight-and-yellow-mottle-virus")
    dirs = {d: n for d, n in image_dirs(root).items() if os.path.basename(d).lower().startswith("black_pepper")}
    class_dirs = {}
    for d in dirs:
        class_dirs.setdefault(os.path.basename(d).lower().strip(), []).append(d)
else:
    root = kagglehub.dataset_download("arjuntejaswi/plant-village")
    wanted = {"Pepper__bell___Bacterial_spot": "bacterial_spot", "Pepper__bell___healthy": "healthy"}
    class_dirs = {}
    for d in image_dirs(root):
        if os.path.basename(d) in wanted:
            class_dirs.setdefault(wanted[os.path.basename(d)], []).append(d)
for c, ds in class_dirs.items():
    print(f"  {c}: {sum(len([f for f in os.listdir(d) if f.lower().endswith(IMG)]) for d in ds)} images from {ds}")
DATA = f"{WORK}/data/{DATASET}"
shutil.rmtree(DATA, ignore_errors=True)
for c, ds in class_dirs.items():
    os.makedirs(f"{DATA}/{c}", exist_ok=True); k = 0
    for d in sorted(ds):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG):
                os.symlink(os.path.join(d, f), f"{DATA}/{c}/{k:05d}_{f}"); k += 1

# --- the Round 1 split (same test set); paths rewritten if the working folder differs
import pandas as pd
os.makedirs("splits", exist_ok=True)
sp = [p for p in glob.glob(f"{IN}/r1/**/splits/{DATASET}_split.csv", recursive=True)][0]
df = pd.read_csv(sp)
df["path"] = df.path.str.replace("/kaggle/working/", WORK + "/", regex=False)
df.to_csv(f"splits/{DATASET}_split.csv", index=False)
os.makedirs(f"results/{DATASET}", exist_ok=True)
for f in glob.glob(f"{IN}/r1/**/results/{DATASET}/best_params.json", recursive=True):
    shutil.copy(f, f"results/{DATASET}/best_params.json")
missing = [p for p in df.path if not os.path.exists(p)]
print(len(df), "images in split;", len(missing), "paths missing")
assert not missing, "split paths do not match the downloaded images - send a screenshot"

# --- extra data for some steps
extra = []
if "plantdoc" in STEPS:
    for repo in ("PlantDoc-Dataset", "PlantDoc-Object-Detection-Dataset"):
        if not os.path.isdir(repo):
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/pratikkayal/{repo}.git"], check=True)
if "masked" in STEPS:
    seg_root = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
    seg = [d for d, _, _ in os.walk(seg_root, followlinks=True) if os.path.basename(d) == "segmented"]
    if seg: extra = ["--seg_root", seg[0]]

# --- run (about 5-6 hours for black; keep this tab open)
cmd = [sys.executable, "r2_run.py", "--name", DATASET, "--steps"] + STEPS + ["--workers", "2", "--class_weight"] + extra
print(" ".join(cmd))
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if " ep " not in line and "Warning" not in line and "warnings.warn" not in line:
        print(line, end="")
p.wait(); print("exit code", p.returncode)

# --- package and download
out = f"{WORK}/round2_{DATASET}_{'_'.join(STEPS)}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ["r2", "splits"] + glob.glob(f"results/{DATASET}*") + ["data_ext", "data_masked"]:
        for r, _, fs in os.walk(top):
            for f in fs:
                if f.endswith((".pt", ".jpg", ".npz")) or (f.endswith(".png") and "data_masked/" in r and "mask_qc" not in f):
                    continue
                z.write(os.path.join(r, f))
print("results zip:", out, round(os.path.getsize(out) / 1e6, 1), "MB")
files.download(out)
