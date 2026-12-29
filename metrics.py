"""Harrell C for higher-is-worse scores; paired resampling at the subject level."""
import numpy as np


class NoPairs(ValueError):
    """Concordance is undefined for this entire paired draw."""


def auc48(time, event, scores):
    """Illustrative cumulative/dynamic AUC at 48 months with marginal IPCW."""
    t, d, x = map(np.asarray, (time, event, scores))
    if x.ndim == 1:
        x = x[:, None]
    if (t.ndim != 1 or d.shape != t.shape or x.ndim != 2 or len(t) != len(x)
            or not np.isfinite(t).all() or (t < 0).any()
            or not np.isin(d, [0, 1]).all() or not np.isfinite(x).all()):
        raise ValueError("Invalid survival inputs.")
    cases, controls = (t <= 48) & (d == 1), t > 48
    if not cases.any() or not controls.any():
        raise NoPairs("AUC needs both cases and controls.")
    # Estimate censoring survival just before each case time. Early censors
    # contribute to this estimate, not to the control set.
    g = np.ones(cases.sum())
    for u in np.unique(t[(t <= 48) & (d == 0)]):
        g[t[cases] > u] *= 1 - ((t == u) & (d == 0)).sum() / (t >= u).sum()
    a, b = x[cases, None, :], x[None, controls, :]
    return np.average(((a > b) + 0.5 * (a == b)).mean(axis=1), axis=0, weights=1 / g)


def concordance(time, event, scores):
    """Use comparable unordered pairs, counting tied predictions as one half."""
    t, d, x = np.asarray(time), np.asarray(event), np.asarray(scores, float)
    if x.ndim == 1:
        x = x[:, None]
    if (t.ndim != 1 or t.shape != d.shape or x.ndim != 2 or len(t) != len(x)
            or not np.isfinite(t).all() or (t < 0).any()
            or not np.isin(d, [0, 1]).all() or not np.isfinite(x).all()):
        raise ValueError("Invalid survival inputs.")
    # An event is comparable with a censoring observation at the same time.
    a, b = np.where((d[:, None] == 1) & ((t[:, None] < t) |
                                         ((t[:, None] == t) & (d == 0))))
    if not len(a):
        raise NoPairs("No comparable pairs.")
    return ((x[a] > x[b]) + 0.5 * (x[a] == x[b])).mean(axis=0)


def paired_summary(time, event, folds, draws=2000, seed=42, external=False):
    """15 held-out sets internally, one locked set externally. First column is the reference."""
    t, d = np.asarray(time), np.asarray(event)
    if len(folds) != (1 if external else 15):
        raise ValueError("Incorrect number of evaluation sets.")

    def estimate(counts):
        values = []
        for idx, scores in folds:
            # One subject draw shared by every model and repeat. Never drop a fold.
            pos = np.repeat(np.arange(len(idx)), counts[idx])
            rows = idx[pos]
            values.append(concordance(t[rows], d[rows], scores[pos]))
        return np.mean(values, axis=0)

    point = estimate(np.ones(len(t), dtype=int))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        rows = rng.integers(len(t), size=len(t))
        try:
            boot.append(estimate(np.bincount(rows, minlength=len(t))))
        except NoPairs:
            continue
    if not boot:
        raise ValueError("No valid paired draws.")
    boot = np.stack(boot)
    delta = point[1:] - point[0]
    diff = boot[:, 1:] - boot[:, :1]
    result = dict(c=point, ci=np.quantile(boot, [0.025, 0.975], axis=0),
                  delta=delta, delta_ci=np.quantile(diff, [0.025, 0.975], axis=0),
                  valid=len(boot))
    if external:
        extreme = np.abs(diff - delta) >= np.abs(delta)
        result["p"] = (1 + extreme.sum(axis=0)) / (1 + len(boot))
    return result
