"""Spatial and temporal features for Himawari AHI patches."""

import numpy as np


# Pixel indices for an 11 x 11 patch in row-major order.
_y, _x = np.indices((11, 11)).reshape(2, -1) - 5
_dist = np.maximum(abs(_y), abs(_x))
# Search the central 3 x 3 pixels to allow for small offsets in the fire location.
CENTER = np.flatnonzero(_dist <= 1)
BACKGROUND = np.flatnonzero(_dist > 1)
NEIGHBORS = np.flatnonzero(_dist == 1) - 60
OUTER = np.flatnonzero(_dist == 2) - 60
TIMES = ("current", "d10", "d60", "d24h")
BANDS = ("T7", "T14", "T15", "D714", "D1415")


def _quantile(ordered, count, fraction):
    """Linear interpolation within each row, ignoring trailing NaNs."""
    pos = fraction * np.maximum(count - 1, 0)
    lo = pos.astype(int)
    hi = np.minimum(lo + 1, ordered.shape[1] - 1)
    i = np.arange(len(count))
    left = ordered[i, lo]
    right = ordered[i, np.minimum(hi, np.maximum(count - 1, 0))]
    return left + (right - left) * (pos - lo)


def _moments(values, minimum):
    n = np.isfinite(values).sum(axis=1)
    x = np.nan_to_num(values, nan=0.0).astype(np.float64)
    mean = x.sum(axis=1) / np.maximum(n, 1)
    var = (x * x).sum(axis=1) / np.maximum(n, 1) - mean**2
    mean[n < minimum] = np.nan
    var[n < minimum] = np.nan
    return mean, np.sqrt(np.maximum(var, 0))


def _stats(field, minimum):
    core = field[:, CENTER]
    ref = field[:, BACKGROUND]
    mean, sd = _moments(core, minimum)
    _, ref_sd = _moments(ref, 20)

    # Keep the two highest values since a small hot spot may barely affect the mean.
    core = np.sort(np.where(np.isfinite(core), core, -np.inf), axis=1)
    peak, second = core[:, -1].copy(), core[:, -2].copy()
    peak[np.isnan(mean)] = np.nan
    second[~np.isfinite(second)] = np.nan

    n = np.isfinite(ref).sum(axis=1)
    ref.sort(axis=1)
    median = _quantile(ref, n, 0.5)
    p95 = _quantile(ref, n, 0.95)
    # Leave background statistics undefined if fewer than 20 valid pixels remain.
    median[n < 20] = np.nan
    p95[n < 20] = np.nan
    return dict(centerMean=mean, centerMax=peak, referenceMedian=median,
                meanMinusMedian=mean - median, maxMinusMedian=peak - median,
                centerSD=sd, referenceSD=ref_sd, maxMinusP95=peak - p95,
                meanMinusP95=mean - p95, secondMinusMedian=second - median)


def _local_contrast(field):
    """Compare each central pixel with the surrounding 3 x 3 and 5 x 5 rings."""
    best = np.full(len(field), np.nan)
    best_patch = np.full(len(field), np.nan)
    # Each candidate has its own 3 x 3 neighborhood and a one-pixel outer ring.
    for i in CENTER:
        x = field[:, i]
        near = field[:, i + NEIGHBORS]
        outer = field[:, i + OUTER]
        k = np.isfinite(near).sum(axis=1)
        h = np.isfinite(outer).sum(axis=1)
        total = np.nansum(near, axis=1, dtype=np.float64)
        peak = x - total / np.maximum(k, 1)
        ring = np.nansum(outer, axis=1, dtype=np.float64) / np.maximum(h, 1)
        patch = (total + x) / (k + 1) - ring
        best = np.fmax(best, np.where(k >= 3, peak, np.nan))
        best_patch = np.fmax(best_patch, np.where((k >= 3) & (h >= 6), patch, np.nan))

    ref = field[:, BACKGROUND]
    n = np.isfinite(ref).sum(axis=1)
    p90 = _quantile(np.sort(ref, axis=1), n, 0.90)
    mean, _ = _moments(field[:, CENTER], 1)
    return dict(maxCoreAboveNeighbors=np.where(n >= 20, best, np.nan),
                maxRef3x3Diff=np.where(n >= 20, best_patch, np.nan),
                meanCoreAboveP90=np.where(n >= 20, mean - p90, np.nan))


def _residual(y, x):
    """Fit y = a*x + b to the background and evaluate it in the center."""
    mask = np.isfinite(x) & np.isfinite(y)
    valid = mask[:, BACKGROUND]
    n = valid.sum(axis=1)
    u = np.where(valid, x[:, BACKGROUND], 0).astype(np.float64)
    v = np.where(valid, y[:, BACKGROUND], 0).astype(np.float64)
    sx, sy = u.sum(axis=1), v.sum(axis=1)
    size = np.maximum(n, 1)
    xx = (u * u).sum(axis=1) - sx * sx / size
    xy = (u * v).sum(axis=1) - sx * sy / size
    # If x is nearly constant, use the background mean of y as the prediction.
    a = np.divide(xy, xx, out=np.zeros_like(xy), where=xx > 1e-8)
    b = (sy - a * sx) / size
    b[n < 20] = np.nan
    residual = y - a[:, None] * x - b[:, None]

    core = residual[:, CENTER]
    mean, _ = _moments(core, 1)
    peak = np.fmax.reduce(core, axis=1)
    ref = residual[:, BACKGROUND].astype(np.float32)
    return dict(mean=mean, max=peak, aboveP95=peak - _quantile(np.sort(ref, axis=1), n, 0.95))

# The order here is also the order used by the classifier.
_BASIC = ("centerMean", "centerMax", "referenceMedian", "meanMinusMedian", "maxMinusMedian")
_EXTRA = ("referenceSD", "maxMinusP95", "meanMinusP95")
_OPTICAL = ("centerMean", "centerMax", "meanMinusMedian", "maxMinusMedian")


def _columns(thermal, optical, available):
    columns = {}
    stats = {}

    def add(prefix, values, keys):
        for key in keys:
            columns[prefix + "_" + key] = values[key]

    # A temporal feature summarizes a pixelwise change. The two patches
    # need not have the same set of clear pixels.
    valid = np.isfinite(thermal).all(axis=3) & available[:, :, None]
    bt = np.where(valid[:, :, :, None], thermal, np.nan)
    t7, t14, t15 = np.moveaxis(bt, 3, 0)
    fields = (t7, t14, t15, t7 - t14, t14 - t15)
    for t, lag in enumerate(TIMES):
        for band, images in zip(BANDS, fields):
            field = images[:, 0] if t == 0 else images[:, 0] - images[:, t]
            # For changes, require three central pixels valid at both times.
            st = _stats(field, 1 if t == 0 else 3)
            stats[t, band] = st
            if t and band == "D714":
                continue
            keys = _BASIC
            if band == "T7":
                keys = _BASIC + (("centerSD",) if t == 0 else ()) + _EXTRA
            elif band == "D714":
                keys = _BASIC + _EXTRA
            elif band == "T15" and t == 1:
                keys = _BASIC[:2]
            add(lag + "_" + band, st, keys)

    for j in range(6):
        add(f"current_R{j + 1}", _stats(optical[:, 0, :, j], 1), _OPTICAL)
    columns["current_SZA_angle"] = optical[:, 0, 60, 6]

    d = fields[3]
    for t, lag in enumerate(TIMES):
        diff = d[:, 0] if t == 0 else d[:, 0] - d[:, t]
        if t != 1:
            local = _local_contrast(diff)
            keys = ("maxCoreAboveNeighbors", "maxRef3x3Diff", "meanCoreAboveP90")
            add(lag + "_D714", local, keys[:1] if t == 3 else keys)
        if t in (0, 2):
            a = t7[:, 0] if t == 0 else t7[:, 0] - t7[:, t]
            b = t14[:, 0] if t == 0 else t14[:, 0] - t14[:, t]
            for name, y, x in (("T7onT14", a, b), ("D714onT14", diff, b),
                               ("D714onR6", diff, optical[:, 0, :, 5])):
                add(lag + "_" + name, _residual(y, x), ("mean", "aboveP95"))
        if t:
            keys = ("mean", "max", "aboveP95") if t == 2 else ("max",)
            add(lag + "_currentT7onPastT7", _residual(t7[:, 0], t7[:, t]), keys)

    for band in ("D714", "T7"):
        st = stats[0, band]
        sd = st["referenceSD"].astype(np.float32)
        for name, key in (("average", "meanMinusMedian"), ("peak", "maxMinusMedian"),
                          ("second", "secondMinusMedian")):
            if name == "second" and band == "T7":
                continue
            # Z is undefined when the background has no spread.
            z = np.full_like(sd, np.nan)
            np.divide(st[key].astype(np.float32), sd, where=sd > 0, out=z)
            columns[f"current_{band}_Z_{name}"] = z

    for t, u in ((1, 2), (2, 3)):
        for band in ("D714", "T7"):
            for key in ("centerMean", "maxMinusMedian"):
                a = stats[t, band][key].astype(np.float32)
                b = stats[u, band][key].astype(np.float32)
                columns[f"diff_{t}_{u}_{band}_{key}"] = a - b
    return columns


def feature_names():
    """Return the column order without processing any observations."""
    return tuple(_columns(np.empty((0, 4, 121, 3), np.float32),
                          np.empty((0, 4, 121, 7), np.float32),
                          np.empty((0, 4), bool)))


def extract_features(thermal, optical, available):
    """Extract 160 columns from co-registered, cloud- and water-masked patches.

    The four slots are the target time, 10 min, 60 min and 24 h earlier.
    Unavailable target observations give an all-NaN row.
    """
    thermal = np.asarray(thermal, dtype=np.float32)
    optical = np.asarray(optical, dtype=np.float32)
    available = np.asarray(available)
    n = len(thermal)
    if thermal.shape != (n, 4, 121, 3) or optical.shape != (n, 4, 121, 7):
        raise ValueError("Expected thermal (N,4,121,3) and optical (N,4,121,7)")
    if available.shape != (n, 4) or not np.isin(available, [0, 1]).all():
        raise ValueError("available must be an N x 4 array of flags")
    if np.isinf(thermal).any() or np.isinf(optical).any():
        raise ValueError("Use NaN for missing pixels")
    available = available.astype(bool)
    result = np.empty((n, 160), dtype=np.float32)
    for start in range(0, n, 1024):
        block = slice(start, start + 1024)
        fields = _columns(thermal[block], optical[block], available[block])
        result[block] = np.column_stack(list(fields.values()))
    result[~available[:, 0] | ~np.isfinite(result[:, 0])] = np.nan
    return result
