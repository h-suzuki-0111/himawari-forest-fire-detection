"""Train the fire detector from labelled AHI patches."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import extract_features, feature_names


def labels_and_weights(source, event):
    """Give each fire the same total weight within each reporting period."""
    source = np.asarray(source)
    event = np.asarray(event)
    if source.ndim != 1 or event.shape != source.shape:
        raise ValueError("source and event must be vectors of the same length")
    if not np.isin(source, ["fire", "before", "after", "viirs", "background"]).all():
        raise ValueError("Unknown training source")

    y = np.isin(source, ["fire", "viirs"]).astype(np.int8)
    if np.unique(y).size != 2:
        raise ValueError("Training requires both fire and non-fire observations")

    w = np.ones(len(y))
    for period in ("fire", "before", "after"):
        rows = source == period
        if not rows.any():
            continue
        _, index, counts = np.unique(event[rows], return_inverse=True, return_counts=True)
        # Preserve the total weight of this period when balancing the fires.
        w[rows] = (1.0 / counts[index]) * (rows.sum() / len(counts))
    w *= len(w) / w.sum()
    return y, w


def history_columns():
    """A difference of two changes depends on both earlier images."""
    names = feature_names()
    groups = [("d10_", "diff_1_2_"),
              ("d60_", "diff_1_2_", "diff_2_3_"),
              ("d24h_", "diff_2_3_")]
    return [[i for i, name in enumerate(names) if name.startswith(prefix)]
            for prefix in groups]


def simulate_gaps(x, y, weight, available, seed=202619301):
    """Mask one copy of each complete observation using the observed gap frequencies."""
    # Bits 0, 1 and 2 indicate available images at 10 min, 60 min and 24 h.
    code = np.asarray(available[:, 1:], dtype=int) @ np.array([1, 2, 4])
    complete = np.flatnonzero(code == 7)
    counts = np.bincount(code, minlength=8)[:7]
    if not complete.size or not counts.sum():
        return x, y, weight

    # Allocate whole rows to the seven incomplete patterns, then shuffle.
    expected = len(complete) * counts / counts.sum()
    n = np.floor(expected).astype(int)
    # Assign the remaining copies to the largest fractional remainders.
    order = np.argsort(-(expected - n), kind="stable")
    n[order[:len(complete) - n.sum()]] += 1
    pattern = np.repeat(np.arange(7), n)
    np.random.default_rng(seed).shuffle(pattern)

    # A missing image also affects differences between lags.
    copies = x[complete]
    for bit, columns in enumerate(history_columns()):
        missing = (pattern & (1 << bit)) == 0
        copies[np.ix_(missing, columns)] = np.nan

    # Split each observation's weight between the two versions.
    w = weight.copy()
    w[complete] *= 0.6
    return (np.vstack((x, copies)), np.r_[y, y[complete]],
            np.r_[w, 0.4 * weight[complete]])


def train(x, source, event, available, *, gap_seed=202619301, model_seed=202640211):
    """Fit a binary LightGBM model. Input rows must be eligible for classification."""
    x = np.asarray(x, dtype=np.float32)
    available = np.asarray(available)
    y, weight = labels_and_weights(source, event)
    if x.shape != (len(y), 160) or available.shape != (len(y), 4):
        raise ValueError("Check the feature and availability dimensions")
    if not np.isin(available, [0, 1]).all() or not available[:, 0].all():
        raise ValueError("Check the availability flags, including the target time")
    if not np.isfinite(x[:, 0]).all():
        raise ValueError("Exclude invalid target observations before training")

    x, y, weight = simulate_gaps(x, y, weight, available, gap_seed)
    params = dict(objective="binary", metric="None", learning_rate=0.035,
                  num_leaves=31, min_data_in_leaf=20, lambda_l2=5, max_bin=127,
                  deterministic=True, force_col_wise=True, feature_pre_filter=False,
                  num_threads=1, seed=model_seed, verbosity=-1)
    data = lgb.Dataset(x, label=y, weight=weight)
    return lgb.train(params, data, num_boost_round=680)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="Training patches (.npz)")
    parser.add_argument("model", type=Path, help="Output LightGBM model (.txt)")
    args = parser.parse_args()
    with np.load(args.samples, allow_pickle=False) as data:
        available = data["available"]
        x = extract_features(data["thermal"], data["optical"], available)
        model = train(x, data["source"], data["event"], available)
    args.model.write_bytes(model.model_to_string().encode("utf-8"))


if __name__ == "__main__":
    main()
