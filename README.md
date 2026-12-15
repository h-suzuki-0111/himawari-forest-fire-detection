# Forest fire detection with Himawari-8/9 AHI

Python implementation of the method described in *Early Detection of Forest Fires Using Machine Learning with Multiple Time-Series Features Derived from Geostationary Meteorological Satellite Data*.

The detector uses an 11 × 11 pixel patch at the time of interest and up to three earlier observations of the same area. It compares the central 3 × 3 pixels with the surrounding 112 pixels and measures changes over time. A single LightGBM model is used for day and night.

This repository covers feature extraction, training with simulated gaps, and prediction. It starts with co-registered, masked AHI patches. 

## Usage

Tested with Python 3.13.3.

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

## Running the code without satellite data

This example creates 128 synthetic training samples and two separate test patches for the commands above. The artificial temperature increase is only for checking the code.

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
```
