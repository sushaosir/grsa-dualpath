# GRSA-DualPath: Admission-Gated Dual-Path Online Diagnosis for Extremely Imbalanced Unlabeled Streams

Reference implementation of **ClassMahal + GRSA + Dual-Path + ASC**, an online fault-diagnosis
framework for zero-online-label, extremely long-tailed data streams.

## Contents

| File | Role |
|---|---|
| `src/data_loader.py` | feature extraction, per-class pools, stream construction (order modes, offline budget, cross-condition holdout) |
| `src/clf_MPOSRVFL.py` | RVFL base, ClassMahal features, GRSA admission (4 strategies), Dual-Path fusion, ASC calibration |
| `src/main.py` | prequential evaluation driver (all RQ settings, ablations, baselines) |
| `src/make_order_streams.py` | builds random / block / staged arrival-order streams |
| `src/make_budget_seeds.py` | builds offline-budget datasets with independent sampling seeds |
| `src/normalize_xcond.py` | per-sample band normalization for cross-condition diagnostics |

## Datasets (public, not redistributed)

| Dataset | Link |
|---|---|
| CWRU bearing | https://engineering.case.edu/bearingdatacenter/download-data-file |
| JNU bearing | https://github.com/ClarkGableWang/JNU-Bearing-Dataset |
| SEU bearing | https://github.com/cathysiyu/Mechanical-datasets |
| PHM2009 gearbox | https://github.com/wzx1998johnny/PHM2009-Dataset/tree/main |

Place raw signals under `raw_dataset/<NAME>/<class_folder>/*.csv`, then generate the
protocol data:

```bash
python src/data_loader.py            # or call process_and_save_dataset(...) directly
```
How each dataset was processed (dimensions, splits, budgets): see [`dataset_card.md`](dataset_card.md).

## Quick start

```bash
pip install -r requirements.txt
python src/main.py
```

`main.py` exposes the experimental configuration at the top of the file
(`DATASET_NAME`, `n_round`, `n_ratios`, `clf_name_list_all`, `ENABLE_EXT_BASELINE`).

## Reproducibility notes

* Evaluation is **prequential** (test-then-train); online labels are never used.
* 30 random seeds per (dataset, ratio); paired Wilcoxon with Holm correction.
* Offline set: 15 samples/class; stream: 30 samples/class, window 4096, step 2048, fs 20 kHz.
* Classifier configuration: rho=0.2, mu_min=0.3, tau=2.0, alpha=0.2, batch=5, 50 anchors.
* Arrival-order and budget experiments use their own sampling seeds; their numbers are not
  interchangeable with the main tables (stated in the paper).

## License

MIT (see LICENSE).
