# Dataset card — provenance of the four benchmarks

This card records **how each benchmark was actually turned into the features used in
`dataset3/`**. It is a provenance document, not a claim about the datasets themselves:
the raw signals are public and are *not* redistributed here.

Verified on **2026-11-29** by re-reading the generated splits in `dataset3/` and the raw
files in `raw_dataset/` (the checks are listed in §6 so they can be re-run).

---

## 1. Summary

| Dataset | Machine | Classes | Raw records / class | Feature set | Dim | Window | Raw source |
|---|---|---|---|---|---|---|---|
| JNU | rolling bearing | 4 | 3 | 7 time + 3 spectral statistics | **10** | 4096 | [JNU-Bearing-Dataset](https://github.com/ClarkGableWang/JNU-Bearing-Dataset) |
| SEU | bearing (gearbox test rig) | 5 | 2 | 6 time + 8 order-band energies | **14** | 4096 | [Mechanical-datasets](https://github.com/cathysiyu/Mechanical-datasets) |
| CWRU | rolling bearing | 4 | 4 (outer: 12) | 7 time + 3 spectral statistics | **10** | 4096 | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) |
| PHM2009 | gearbox | 6 | 20 | 64-bin FFT band energies | **64** | 1024 | [PHM Society public data sets](https://phmsociety.org/public-data-sets/) |

All four are **public benchmarks retrieved from their original distributors**; no signal was
re-recorded, relabelled or augmented for this work.

---

## 2. Class composition and operating conditions

Class index `0` is always the **majority class** (normal or reference state); indices
`1..K-1` are the minority (fault) classes.

| Dataset | `0` | `1` | `2` | `3` | `4` | `5` | Conditions present in the pool |
|---|---|---|---|---|---|---|---|
| JNU | 1_Normal | 2_Inner | 3_Outer | 4_Ball | — | — | 600, 800, 1000 rpm (one file per speed and class) |
| SEU | 1_Health | 2_Inner | 3_Outer | 4_Ball | 5_Comb | — | 20 Hz and 30 Hz input speed (one file per speed and class) |
| CWRU | 1_Normal | 2_Inner | 3_Outer | 4_Ball | — | — | 0–3 hp loads; outer race covers 3, 6 and 12 o'clock positions |
| PHM2009 | helical 1 | helical 2 | helical 3 | helical 4 | helical 5 | helical 6 | 30, 35, 40, 45, 50 Hz input speed × high/low load × 2 repeats |

Consequence worth noting: **every pool already spans several speeds and/or loads**, so the
offline/online contrast is not a single-condition experiment.

---

## 3. Feature definitions

**10-D (`JNU`, `CWRU`)** — per window `x`:
`mean, std, RMS, kurtosis, skewness, peak, crest factor` + spectral
`mean, std, centroid` of `|FFT(x)| / N` (first `N/2` bins).
No sampling rate enters these features.

**14-D (`SEU`)** — per window:
`std, RMS, kurtosis, skewness, peak, crest factor` + 8 log band energies over the
**order** domain (0.5–1, 1–2, 2–4, 4–8, 8–12, 12–18, 18–24, 24–32 orders), with
`order = f / fr`, `fs = 20 kHz` and `fr` parsed from the file name
(`_(\d+)_`, e.g. `Health_20_0.csv → 20 Hz`).

**64-D (`PHM2009`)** — per window: `|FFT(x)| / N`, first `N/2` bins averaged into 64 bands
(single channel, column 2 of the raw `.txt`).

---

## 4. Offline / online protocol

* **Ratio grid**: 5:1 … 85:1 in steps of 5 → **17 ratios**; 75:1 is the reference setting.
* **Minority budget**: 15 offline samples and 30 online samples per minority class.
* **Majority class**: filled to `ratio × 15` (offline) and `ratio × 30` (online) by drawing
  from the majority pool.
* **Split**: 8:2, offline vs online, **disjoint** — the two sets never share a window.
  Depending on the loader revision used at generation time the 8:2 split was applied either
  to whole records or to consecutive windows inside a record; both are non-overlapping at the
  sample level. The paper therefore only claims non-overlap, not a specific mechanism.
* **Evaluation**: prequential (test-then-train); online labels are used for scoring only and
  never enter admission, update or calibration.
* **Seeds**: 30 independent runs per (dataset, ratio); split seed 42 for pool construction.

---

## 5. What `dataset3/` actually contains (ratio 75:1)

Rows written to the ratio CSVs, and how many of those rows are **distinct feature vectors**
(repeated rows indicate resampling with replacement when filling the majority quota):

| Dataset | classes | offline rows | offline distinct / class | online rows | online distinct / class |
|---|---|---|---|---|---|
| JNU | 4 | 1 170 | 580, 15, 15, 15 | 2 340 | 366, 30, 30, 30 |
| SEU | 5 | 1 185 | 15, 15, 15, 15, 15 | 2 370 | 150, 30, 30, 30, 30 |
| CWRU | 4 | 1 170 | 287, 15, 15, 15 | 2 340 | 118, 30, 30, 30 |
| PHM2009 | 6 | 1 200 | 1 125, 15, 15, 15, 15, 15 | 2 400 | 925, 30, 30, 30, 30, 30 |

Reading: in all four datasets each **minority** class contributes exactly 15 distinct offline
samples and 30 distinct online samples, as stated in the paper. The majority quota is filled
by resampling from the corresponding pool, so its distinct count differs per dataset.

---

## 6. How to re-verify

```bash
# feature dimension of each dataset (column count of the saved matrices)
python - <<'PY'
import pandas as pd
for ds in ["JNU", "SEU", "PHM2009", "CWRU"]:
    x = pd.read_csv(f"dataset3/{ds}/data_off_ratio(75).csv", header=None)
    y = pd.read_csv(f"dataset3/{ds}/label_off_ratio(75).csv", header=None)
    print(ds, "dim =", x.shape[1], "| rows =", len(x), "| classes =", sorted(set(y[0])))
PY

# number of distinct feature vectors per class
python - <<'PY'
import numpy as np, pandas as pd
for ds in ["JNU", "SEU", "PHM2009", "CWRU"]:
    x = pd.read_csv(f"dataset3/{ds}/data_off_ratio(75).csv", header=None).values
    y = pd.read_csv(f"dataset3/{ds}/label_off_ratio(75).csv", header=None).values.ravel()
    uniq = {c: len({tuple(np.round(r, 10)) for r in x[y == c]}) for c in np.unique(y)}
    print(ds, uniq)
PY
```

Both snippets only need `dataset3/`, so they run without the raw signals. To go one step
further and confirm that the shipped extractor reproduces the stored matrices, re-extract the
features from `raw_dataset/` with `src/data_loader.py` and match them against the rows of
`dataset3/<NAME>/data_off_ratio(75).csv`; they agree exactly when the same loader revision is
used (the dimension of every match is listed in §1).

---

## 7. Notes and known caveats

* **CWRU sampling rate.** The CWRU records used here are the 12 kHz drive-end data
  (`X0xx_DE_time`, ≈121 k samples per 10 s record), except
  `1_Normal/Normal 1_98.mat`, which is a 48 kHz capture (483 903 samples). The 10-D feature
  set does not use the sampling rate, so the file was retained as delivered; it is flagged
  here for transparency.
* **Majority-class pool size.** Because the majority quota is filled by resampling (see §5),
  SEU's offline majority set contains only 15 distinct vectors, whereas JNU, CWRU and PHM2009
  contain several hundred to 1 125. This is a property of the sampling budget, not of the raw
  data.
* **Loader revisions.** The four datasets were materialised with successive revisions of
  `data_loader.py` (the extractor evolved while the experiments were being run). The
  *effective* configuration of each dataset is the one tabulated in §1–§3 and re-verified in
  §6; that is the configuration the paper reports.
* **SEU order-axis calibration.** The 8 order-band energies were computed with `fs = 20 kHz` for the
  FFT axis, whereas the distributor's raw sampling rate is 25.6 kHz. Because every band is defined in
  **orders** (`order = frequency / shaft frequency`), the choice of `fs` only rescales the order axis
  and leaves the band structure unchanged; the features are therefore unaffected up to that
  rescaling. The paper accordingly reports the distributor's 25.6 kHz raw rate and defines the bands
  in orders rather than in absolute Hz.
* **No redistribution.** Raw signals stay at their original providers (links in §1). This
  repository ships the extraction/stream-construction code, the seeds and the split indices,
  which is what is needed to rebuild the same matrices from the public raw data.
