# PGAT-FiLM: pepper leaf disease classification under a leakage-controlled protocol

Code for the paper *Leakage-Controlled Evaluation of Pepper Leaf Disease Classification: A Texture-Conditioned
Patch-Graph Attention Network Compared with CNN and Transformer Baselines on Bell and Black Pepper Images*.

The bell pepper and black pepper datasets are analysed separately.

## Installation

```bash
python -m venv venv && source venv/bin/activate         # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

ImageNet-pretrained weights are downloaded automatically by `timm`.
The experiments in the paper were run on an NVIDIA Tesla T4 (Kaggle Notebooks); `kaggle_pepper.ipynb` reproduces them there.

## Data

```
data/bell_pepper/Pepper__bell___Bacterial_spot/*.JPG     (PlantVillage, Kaggle arjuntejaswi/plant-village)
data/bell_pepper/Pepper__bell___healthy/*.JPG
data/black_pepper/<class folder>/*.jpg                    (Kaggle udi17live/black-pepper-leaf-blight-and-yellow-mottle-virus)
```

All images of each class are used.

## Running

```bash
python check_setup.py data/bell_pepper data/black_pepper
python run_all.py --data data/bell_pepper --name bell
python run_all.py --data data/black_pepper --name black --class_weight
```

Results are written to `results/<name>/`; `tables.md` summarises all tables.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 1 | `prepare_split.py` | Groups near-duplicate images by perceptual hash (Hamming distance <= 2), holds out 15% of groups as a test set used once per model, and assigns the remaining groups to 5-fold x 3-repeat stratified group cross-validation. |
| 2 | `tune.py` | Random search (12 trials) over the graph settings of PGAT-FiLM using development data only. |
| 3 | `train_eval.py` | Trains one model: repeated cross-validation, then a final model evaluated on the held-out test set (metrics, confusion matrix, predictions, parameters, GFLOPs, training time, latency). |
| 4 | `make_tables.py` | Test, cross-validation, ablation, efficiency and significance tables (exact McNemar test; Nadeau-Bengio corrected resampled t-test; Holm correction) and confusion-matrix figures. |
| 5 | `gradcam.py` | Grad-CAM heat maps on test images. |

Models: `proposed` (PGAT-FiLM), ablations `abl_backbone_only`, `abl_no_film`, `abl_no_graph`, `abl_grid_only`,
`abl_knn_only`, and baselines `resnet50`, `vgg16_bn`, `densenet121`, `inception_v3`, `efficientnet_b0`,
`mobilenetv2_100`, `mobilenetv3_large_100`, `vit_small_patch16_224`, `deit_small_patch16_224`,
`swin_tiny_patch4_window7_224`.

## Licence

MIT

## Round 2 analyses (reviewer items N1–N4)

`kaggle_round2.ipynb` runs these on Kaggle; `r2_run.py --name <bell|black> --steps ...` runs them anywhere.
All of them reuse the Round 1 split file, so the held-out test set is unchanged.

| Step | Script | Purpose |
|---|---|---|
| `dup` | `r2_dup_check.py` | Near-duplicate check that is invariant to the 8 flips/rotations and to small centre crops. Hash matches are confirmed by SSIM ≥ 0.90 and shown for visual inspection. Optional re-split (`--resplit`). |
| `seeds` | `train_eval.py --mode test --seed 42/43/44` | Final models for all 16 models with three seeds. |
| `tune` | `r2_tune_extended.py` | PGAT-FiLM search beyond the Round 1 boundary (k ∈ {12, 16, 24, 48}, M ∈ {1, 2}), plus equal-budget (12-trial) learning-rate/weight-decay tuning of ResNet-50 and Swin-T. |
| `plantdoc` | `r2_prepare_plantdoc.py`, `r2_eval_external.py` | Bell pepper field images from PlantDoc (whole photographs and single-leaf crops). Already-trained models only, no retraining; clustered bootstrap CIs; exact McNemar with Holm correction. |
| `masked` | `r2_make_masked.py` | Leaf-only, background-only and corners-only controls on bell pepper. |
| `cvpred` | `train_eval.py` (now saves `cv_predictions.csv`), `r2_cv_perclass.py` | Per-class CV errors and the class pairs that get confused. |
| `figures` | `r2_misclassified_fig.py`, `r2_seeds_summary.py` | Every misclassified test image; test results over seeds; condensed Table 4. |

PlantDoc: Singh et al. (2020), CC BY 4.0, https://github.com/pratikkayal/PlantDoc-Dataset and
https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.

`r2_add_dois.py --docx <manuscript>.docx --out <manuscript>_dois.docx --mailto <your e-mail>` adds missing DOIs to the
reference list, but only after confirming each one against Crossref by title and year. Each added DOI is highlighted,
and a report lists every reference it could not match.

## Data files for the paper

`paper_data.zip` contains the split files (with near-duplicate groups and set assignments), the PlantDoc test lists and all per-image predictions used in the paper. See `README.md` inside the zip.
