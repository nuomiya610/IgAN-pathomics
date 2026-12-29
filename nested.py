"""One bag per subject and encoder. No identifiers, filenames or output tables."""
from itertools import product

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from metrics import concordance

GRID = tuple(product((0.3, 0.4, 0.5), (128, 256)))


def take(bags, rows):
    return [bags[i] for i in rows]


def inner_search(bank, t, d, train, seed, fit_mil, grid):
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed)
    splits = list(splitter.split(train, d[train]))
    winners = {}
    for name, bags in bank.items():
        for cfg in grid:
            oof, quality = np.full(len(train), np.nan), []
            for j, (a, b) in enumerate(splits):
                fit, val = train[a], train[b]
                predict = fit_mil(take(bags, fit), t[fit], d[fit], cfg, seed + j)
                oof[b] = predict(take(bags, val))
                quality.append(concordance(t[val], d[val], oof[b])[0])
            if not np.isfinite(oof).all():
                raise ValueError("Incomplete inner predictions.")
            score = float(np.mean(quality))
            if name not in winners or score > winners[name][0]:
                winners[name] = (score, cfg, oof)
    return winners


def internal(bank, clinical, t, d, fit_mil, fit_cox, grid=GRID, seed=42):
    """Keep each outer test set separate for the equal-weight mean of Harrell C."""
    if not bank or any(len(x) != len(t) for x in [clinical, d, *bank.values()]):
        raise ValueError("Unaligned inputs.")
    if np.min(np.bincount(d, minlength=2)) < 5:
        raise ValueError("Insufficient observations per stratum.")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    folds, seen = [], np.zeros((3, len(t)), dtype=bool)
    bench, selected = {k: [] for k in bank}, dict.fromkeys(bank, 0)
    for i, (train, test) in enumerate(cv.split(clinical, d)):
        repeat, key = i // 5, seed + 10 * i
        if np.intersect1d(train, test).size or seen[repeat, test].any():
            raise RuntimeError("Invalid outer partition.")
        choices = inner_search(bank, t, d, train, key, fit_mil, grid)
        winner = max(choices, key=lambda k: choices[k][0])
        selected[winner] += 1
        meta = np.column_stack([clinical[train], choices[winner][2]])
        combine = fit_cox(meta, t[train], d[train], penalizer=0.03)
        held = {}
        for name, bags in bank.items():
            predict = fit_mil(take(bags, train), t[train], d[train], choices[name][1], key + 3)
            held[name] = predict(take(bags, test))
        x = np.column_stack([clinical[test], held[winner]])
        folds.append((test, np.column_stack([x, combine(x)])))
        seen[repeat, test] = True
        # Only now use test outcomes, for descriptive encoder benchmarking.
        for name, s in held.items():
            bench[name].append(concordance(t[test], d[test], s)[0])
    if not seen.all():
        raise RuntimeError("Incomplete held-out predictions.")
    return folds, {k: float(np.mean(v)) for k, v in bench.items()}, selected


def lock(bags, clinical, time, event, config, fit_mil, fit_cox, seed=42):
    """Separate full-development fit. No external data are accepted at this step."""
    image = fit_mil(bags, time, event, config, seed)
    combine = fit_cox(np.column_stack([clinical, image(bags)]), time, event)

    def predict(new_bags, new_clinical):
        x = np.column_stack([new_clinical, image(new_bags)])
        return np.column_stack([x, combine(x)])
    return predict
