"""Apply a trained LightGBM fire detector to AHI patches."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import extract_features


def predict(model, x, threshold=0.0):
    """Return raw scores and flags (1 fire, 0 non-fire, -1 unavailable)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 160 or model.num_feature() != 160:
        raise ValueError("Expected the 160 AHI features")
    if not np.isfinite(threshold):
        raise ValueError("The threshold must be finite")

    # Column 0 is the current mean Band 7 temperature in the central 3 x 3.
    # Missing past observations alone do not prevent a prediction.
    valid = np.isfinite(x[:, 0])
    score = np.full(len(x), np.nan)
    fire = np.full(len(x), -1, dtype=np.int8)
    if valid.any():
        score[valid] = model.predict(x[valid], raw_score=True, num_threads=1)
        # A raw score of zero corresponds to a fire probability of 0.5.
        fire[valid] = score[valid] >= threshold
    return score, fire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="LightGBM model from train.py")
    parser.add_argument("patches", type=Path, help="Input patches (.npz)")
    parser.add_argument("output", type=Path, help="Predictions (.npz)")
    parser.add_argument("--threshold", type=float, default=0.0, help="Raw score threshold")
    args = parser.parse_args()

    model = lgb.Booster(model_str=args.model.read_text(encoding="utf-8"))
    with np.load(args.patches, allow_pickle=False) as data:
        x = extract_features(data["thermal"], data["optical"], data["available"])
    score, fire = predict(model, x, args.threshold)
    np.savez(args.output, score=score, fire=fire)


if __name__ == "__main__":
    main()
