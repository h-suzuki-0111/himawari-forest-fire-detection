"""Evaluate pooled forest fire scores and time to first detection (Section 2.3.1)."""

import argparse
from pathlib import Path

import numpy as np


THRESHOLDS = (-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2)


def _pr_curve(score, fire):
    """Sweep distinct scores from high to low, adding tied observations together."""
    if not fire.any():
        return dict(pr_threshold=np.empty(0), pr_recall=np.empty(0),
                    pr_precision=np.empty(0), ap=np.nan)
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    end = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = np.cumsum(fire[order])[end]
    recall = np.r_[0.0, tp / tp[-1]]
    precision = np.r_[1.0, tp / (end + 1)]
    ap = np.dot(np.diff(recall), precision[1:])
    return dict(pr_threshold=np.r_[np.inf, ranked[end]], pr_recall=recall,
                pr_precision=precision, ap=ap)


def _ratio(a, b):
    return a / b if b else np.nan


def evaluate(score, event, minutes, active, thresholds=THRESHOLDS, eligible=None):
    """Evaluate aligned rows. Keep even events with no classifiable observations."""
    score = np.asarray(score, dtype=float)
    minutes = np.asarray(minutes, dtype=float)
    event = np.asarray(event)
    active = np.asarray(active)
    eligible = np.ones(score.shape, bool) if eligible is None else np.asarray(eligible)
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype=float))
    if score.ndim != 1 or not score.size or any(
            v.shape != score.shape for v in (event, minutes, active, eligible)):
        raise ValueError("Expected nonempty, equal-length vectors")
    if event.dtype.kind not in "iuU" or (event.dtype.kind == "U" and (event == "").any()):
        raise ValueError("Use integer or nonempty string event IDs")
    if not np.isfinite(minutes).all() or np.isinf(score).any():
        raise ValueError("Use finite times and NaN for unavailable scores")
    if thresholds.ndim != 1 or not thresholds.size or not np.isfinite(thresholds).all():
        raise ValueError("Expected one or more finite thresholds")
    if not np.isin(active, [0, 1]).all() or not np.isin(eligible, [0, 1]).all():
        raise ValueError("active and eligible must be binary flags")
    active = active.astype(bool)
    if np.any(active & (minutes < 0)):
        raise ValueError("The fire period cannot start before the reporting time")

    # Determine the event denominator before excluding unavailable observations.
    ids, index = np.unique(event, return_inverse=True)
    before = (minutes >= -2880) & (minutes <= -1440)
    use = eligible.astype(bool) & np.isfinite(score) & (before | (active & (minutes <= 480)))
    s, y = score[use], active[use]
    times, groups = minutes[use], index[use]
    result = dict(event=ids, threshold=thresholds, n=len(s), **_pr_curve(s, y))
    rows, first = [], []
    for threshold in thresholds:
        hit = s >= threshold
        tp, fp = int((hit & y).sum()), int((hit & ~y).sum())
        fn, tn = int((~hit & y).sum()), int((~hit & ~y).sum())
        delay = np.full(len(ids), np.inf)
        detected = hit & y
        np.minimum.at(delay, groups[detected], times[detected])
        rows.append(dict(tp=tp, fp=fp, fn=fn, tn=tn,
                         accuracy=_ratio(tp + tn, len(s)),
                         precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
                         f1=_ratio(2 * tp, 2 * tp + fp + fn),
                         within_30=(delay <= 30).sum(), within_60=(delay <= 60).sum(),
                         e60=np.maximum(60 - delay, 0).sum() / (60 * len(ids))))
        first.append(np.where(np.isfinite(delay), delay, np.nan))
    for key in rows[0]:
        result[key] = np.array([row[key] for row in rows])
    result["first_minutes"] = np.stack(first)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Scores from predict.py (.npz)")
    parser.add_argument("reference", type=Path, help="Aligned event, minutes and active arrays (.npz)")
    parser.add_argument("output", type=Path, help="Metrics, delays and PR curve (.npz)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS,
                        help="Raw score thresholds (default: Table 3)")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.resolve() in (
            args.predictions.resolve(), args.reference.resolve()):
        parser.error("Choose a separate .npz output file")
    with np.load(args.predictions, allow_pickle=False) as pred, np.load(
            args.reference, allow_pickle=False) as ref:
        r = evaluate(pred["score"], ref["event"], ref["minutes"], ref["active"],
                     args.thresholds, ref.get("eligible"))
    np.savez(args.output, **r)
    print(f"Observations: {r['n']}  Events: {len(r['event'])}  AP: {r['ap']:.3f}")
    print("Threshold  Accuracy  Precision  Recall     F1  <=30 min  <=60 min    E60")
    for i, delta in enumerate(r["threshold"]):
        print(f"{delta:9g}  {r['accuracy'][i]:8.3f}  {r['precision'][i]:9.3f}"
              f"  {r['recall'][i]:6.3f}  {r['f1'][i]:5.3f}  {r['within_30'][i]:8d}"
              f"  {r['within_60'][i]:8d}  {r['e60'][i]:5.3f}")


if __name__ == "__main__":
    main()
