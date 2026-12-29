"""Minimal training adapters. All inputs are in-memory arrays; only predictors leave fit()."""

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
from torch import nn


class GatedMIL(nn.Module):
    def __init__(self, dim, width, dropout):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dim, width), nn.ReLU(), nn.Dropout(dropout))
        self.v, self.u = nn.Linear(width, 64), nn.Linear(width, 64)
        self.attention = nn.Linear(64, 1)
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, 1))

    def forward(self, bag):
        h = self.project(bag)
        gates = self.v(h).tanh() * self.u(h).sigmoid()
        weights = self.attention(gates).softmax(dim=0)
        return self.head((weights * h).sum(dim=0)).squeeze(), weights


def breslow(risk, time, event):
    # For tied times use the same complete risk set, including same-time censors.
    observed = event.bool()
    at_risk = time[None, :] >= time[observed, None]
    denom = torch.logsumexp(risk.expand_as(at_risk).masked_fill(~at_risk, -torch.inf), 1)
    return (denom - risk[observed]).mean()


def fit_mil(bags, time, event, config, seed, epochs=20):
    """Full-batch illustration for small feature bags, with a training-only score scale."""
    torch.manual_seed(int(seed))
    dropout, width = config
    model = GatedMIL(bags[0].shape[1], width, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3)

    def scores(xs):
        return torch.stack([model(torch.as_tensor(x, dtype=torch.float32))[0] for x in xs])

    if not np.any(event):
        raise ValueError("No observed events in training partition.")
    for _ in range(epochs):
        opt.zero_grad()
        loss = breslow(scores(bags), torch.as_tensor(time), torch.as_tensor(event))
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        train = scores(bags).numpy()
        center, scale = train.mean(), train.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training score scale.")

    @torch.no_grad()
    def predict(xs):
        return (scores(xs).numpy() - center) / scale
    return predict


def fit_cox(x, time, event, *, penalizer=0.03):
    """Two columns: unmodified IIgAN-PT linear predictor and pathomics score."""
    scaler = StandardScaler().fit(x)

    def design(values):
        return pd.DataFrame(scaler.transform(values), columns=["clinical", "image"])

    train = design(x).assign(time=time, event=event)
    model = CoxPHFitter(penalizer=penalizer).fit(train, duration_col="time", event_col="event")

    def predict(values):
        return model.predict_log_partial_hazard(design(values)).to_numpy()
    return predict
