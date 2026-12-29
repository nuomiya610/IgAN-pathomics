"""Run with python -B demo.py. No input or output files; synthetic arrays only."""
import argparse

import numpy as np

from metrics import auc48, paired_summary
from nested import GRID, internal, lock

SEED = 42


def synthetic(rng, n, names):
    # Arbitrary toy distributions, not estimated from a clinical dataset.
    clinical, signal = rng.normal(size=(2, n))
    bank = {name: rng.normal(size=(n, 4, 8)) + signal[:, None, None] for name in names}
    time = (rng.permutation(n).astype(float) + 1) * 3
    event = rng.permutation(np.arange(n) % 2)
    return bank, clinical, time, event


def check_bag_split(bags, time, event, config, seed):
    """Test double only: each generated bag has unique in-memory object identity."""
    # Arrays are converted to lists once so identity is stable across subsets.
    def score(xs):
        if xs is not bags and any(b is x for x in xs for b in bags):
            raise RuntimeError("Overlapping training and prediction sets.")
        return np.array([b.mean() for b in xs])
    return score


def check_columns(x, time, event, *, penalizer=0.03):
    """Test double, not a fitted clinical model."""
    assert x.shape == (len(time), 2) and len(event) == len(time) and penalizer == 0.03
    return lambda values: values.sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="exercise PyTorch and lifelines")
    args = parser.parse_args()
    if args.train:
        import torch
        from models import fit_cox, fit_mil
        torch.set_num_threads(1)
        # Short smoke run, not the manuscript training schedule.
        train = lambda *a: fit_mil(*a, epochs=2)
        combine, grid = fit_cox, ((0.4, 128), (0.5, 256))
    else:
        train, combine, grid = check_bag_split, check_columns, GRID

    rng = np.random.default_rng(SEED)
    dev, clinical, time, event = synthetic(rng, 60, ("toy_a", "toy_b"))
    dev = {k: list(v) for k, v in dev.items()}
    folds, bench, counts = internal(dev, clinical, time, event, train, combine, grid)
    assert sum(counts.values()) == 15 and len(bench) == 2
    assert all(np.allclose(x[:, 0], clinical[i]) for i, x in folds)
    inside = paired_summary(time, event, folds, draws=50)
    # The external example uses a pre-specified feature source and configuration.
    locked = lock(dev["toy_a"], clinical, time, event, grid[0], train, combine)
    other, c, t, d = synthetic(rng, 30, ("toy_a",))
    new_bags = list(other["toy_a"])
    x = locked(new_bags, c)
    stats = paired_summary(t, d, [(np.arange(len(t)), x)], external=True)
    assert np.isfinite(auc48(t, d, x)).all()
    assert np.allclose(x, locked(new_bags, c))
    print("Synthetic only | 15 outer splits | 3 inner folds | 3 held-out scores per row")
    if args.train:
        print("Synthetic internal mean C (clinical, image, combined):", inside["c"].round(3))
        print("Training check passed. Synthetic external C (clinical, image, combined):",
              stats["c"].round(3))
    else:
        print("Split and bootstrap checks passed (test doubles; no training).")


if __name__ == "__main__":
    main()
