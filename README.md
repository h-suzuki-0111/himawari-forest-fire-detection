# Forest fire detection with Himawari-8/9 AHI

Python implementation of the method described in *Early Detection of Forest Fires Using Machine Learning with Multiple Time-Series Features Derived from Geostationary Meteorological Satellite Data*.

The detector uses an 11 × 11 pixel patch at the time of interest and up to three earlier observations of the same area. It compares the central 3 × 3 pixels with the surrounding 112 pixels and measures changes over time. A single LightGBM model is used for day and night.

This repository covers feature extraction, training with simulated gaps, prediction and evaluation. It takes co-registered, cloud- and water-masked AHI patches as input. The study data and fitted models are not included.

## Usage

Tested with Python 3.11.7. Install the dependencies first. To try the example without satellite data, run the Python snippet at the end before training.

```sh
python -m pip install -r requirements.txt
python train.py train.npz model.txt
python predict.py model.txt test.npz predictions.npz
```

The output contains a raw score (`score`) and a flag (`fire`) for each input row. A score at or above the threshold gives 1 (fire), and a lower score gives 0 (non-fire). The default threshold is 0. Use `--threshold` to change it. If the current observation is unavailable, the score is NaN and the flag is −1.

## Input

Use NumPy archives (`.npz`) with one row per location and observation time. The four time slots are **current, 10 min earlier, 60 min earlier, and 24 h earlier**, in that order. Flatten each patch in row-major order.

| Array | Shape | Contents |
| --- | --- | --- |
| `thermal` | (N, 4, 121, 3) | Brightness temperatures (K) in AHI bands 7, 14 and 15 |
| `optical` | (N, 4, 121, 7) | Reflectances in bands 1–6 as fractions, followed by the solar zenith angle in degrees |
| `available` | (N, 4) | Boolean flags for usable observations at each time |

Apply the cloud and water masks before extracting features. Use NaN for masked temperatures and reflectances. Keep the solar zenith angle at the central pixel. Mark a time slot as unavailable if the center and background cannot be compared. Retain the slot even when the entire image is missing.

Training requires two additional arrays of length N. Use a string array for `source` and integer fire identifiers for `event`. Assign the same identifier to all observations of a given fire. The identifier is ignored for `viirs` and `background`.

| `source` | Class | Observations used in the study |
| --- | --- | --- |
| `fire` | Fire | From notification until extinguishment, up to 8 h |
| `viirs` | Fire | VIIRS active fire detections with fire radiative power ≥ 5 MW |
| `before` | Non-fire | 48–24 h before notification |
| `after` | Non-fire | Up to 24 h after extinguishment |
| `background` | Non-fire | Samples from vegetated areas away from known fires |

Select these observations before training. Within each of the three event periods, each fire receives the same total weight. For rows with all four observations, a copy is masked according to the frequencies of missing time slots in the training set. The original and its copy receive 60% and 40% of the row's weight, respectively. If the training set has no gaps, no copies are made.

The 160 input names are available from `features.feature_names()`.

## Evaluating forest fire detections

Use the raw `score` from `predict.py` and a separate reference file with one entry per prediction, **in the same order**. To follow Section 2.3.1, pool held-out predictions from all leave-one-fire-out folds. The script evaluates supplied scores and does not fit the folds.

| Array in `reference.npz` | Meaning |
| --- | --- |
| `event` | Integer or string fire ID, shared by all observations of the same fire |
| `minutes` | Minutes relative to the reporting time, negative before the report |
| `active` | 1 from reporting through extinguishment, 0 otherwise |
| `eligible` (optional) | 0 to exclude a row, 1 to include it if it meets the time and score conditions |

Use one row per site and time. Keep at least one row for every fire, even if all its scores are NaN. The script pools finite scores from 48 to 24 hours before the report (non-fire) and from reporting through extinguishment, capped at 480 minutes (fire). Both intervals include their endpoints.

```sh
python evaluate.py predictions.npz reference.npz metrics.npz
```

The default thresholds match Table 3. Append `--thresholds -0.5 0 0.5` to choose a subset. A detection requires a raw score at or above the threshold. The output includes:

- `n` pooled observations and, per `threshold`, `tp`, `fp`, `tn`, `fn`, `accuracy`, `precision`, `recall` and `f1`. Undefined ratios are NaN.
- `first_minutes` (thresholds × sorted `event` IDs), with NaN for undetected fires. `within_30` and `within_60` count fires detected by each deadline. `e60` averages max(0, 1 − delay / 60) over **all fires**. A detection at 60 minutes counts toward `within_60` but scores zero for E60, as does a missed fire.
- `pr_threshold`, `pr_precision`, `pr_recall` and `ap`, computed over all distinct scores, grouping ties. The curve starts at (+∞, 1, 0). With no positive observations, the curve is empty and AP is NaN.

## Running the code without satellite data

This example creates 128 training samples, two test patches and their reference labels. Run the training, prediction and evaluation commands above in that order. At threshold 0, expect fire flags `[1, 0]`, F1 = 1 and E60 = 0.75. These synthetic results only check the workflow.

```python
import numpy as np

rng = np.random.default_rng(42)
n = 130
bt = rng.normal(290, 1, (n, 4, 121, 3)).astype("float32")
bt[::2, 0, 60, 0] += 15
opt = rng.uniform(0.05, 0.25, (n, 4, 121, 7)).astype("float32")
opt[..., 6] = 45
valid = np.ones((n, 4), dtype=bool)
valid[::3, 1] = False

np.savez("train.npz", thermal=bt[:128], optical=opt[:128], available=valid[:128],
         source=np.tile(["fire", "before"], 64), event=np.arange(128) // 2)
np.savez("test.npz", thermal=bt[128:], optical=opt[128:], available=valid[128:])
np.savez("reference.npz", event=[1, 1], minutes=[15, -1500], active=[1, 0])
```
