"""NeuMiss + MLP (Le Morvan et al., NeurIPS 2020 and 2021), adapted to classification.

The block is the published one with shared weights: h <- mask(W h) + mask(x - mu), repeated ``depth`` times. New here are the
softmax output with cross-entropy, the masked copies of the training rows, early stopping on held-out rows (with all their
copies), the average over several starts and, outside this file, the temperature.
"""
import copy

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from protocol import held_out


class NeuMissMLP(nn.Module):
    def __init__(self, p, K, depth, layers, width):
        super().__init__()
        self.depth, self.mu, self.W = depth, nn.Parameter(torch.empty(p)), nn.Linear(p, p, bias=False)
        nn.init.normal_(self.mu)
        nn.init.xavier_uniform_(self.W.weight, gain=0.5)
        parts, d = [], p
        for _ in range(layers):
            parts += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.mlp = nn.Sequential(*parts, nn.Linear(d, K))

    def forward(self, x):
        known = ~torch.isnan(x)
        first = torch.nan_to_num(x) - known * self.mu
        h = first
        for _ in range(self.depth):
            h = known * self.W(h) + first
        return self.mlp(h)


class NeuMiss:
    def __init__(self, K, copies, depth, layers, width, lr, decay, starts=1, epochs=200, patience=20, batch=128):
        self.K, self.copies, self.net = K, copies, dict(depth=depth, layers=layers, width=width)
        self.lr, self.decay, self.starts, self.epochs, self.patience, self.batch = lr, decay, starts, epochs, patience, batch

    def _scale(self, X, fit=False):
        """Numbers to normal scores, learned on the known values; 0/1 columns are centered and scaled."""
        if fit:
            self.two = np.array([len(np.unique(c[~np.isnan(c)])) <= 2 for c in X.T])
            self.mean, self.sd = np.nan_to_num(np.nanmean(X, 0)), np.nan_to_num(np.nanstd(X, 0)) + 1e-6
            q = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal", random_state=0)
            self.q = q.fit(X[:, ~self.two]) if (~self.two).any() else None
        Z = (X - self.mean) / self.sd
        if self.q is not None:
            Z[:, ~self.two] = np.clip(self.q.transform(X[:, ~self.two]), -4, 4)
        return torch.tensor(Z, dtype=torch.float32)

    def fit(self, X, y):
        with np.errstate(all="ignore"):
            Z = self._scale(X, True)
        t, self.models = torch.tensor(y, dtype=torch.long), []
        for s in range(self.starts):
            val = torch.tensor(held_out(y, self.copies, s))
            use = val.clone()
            if self.copies > 1:
                use[: len(y) // self.copies] = False  # early stopping looks at the masked copies only
            Zt, yt, Zv, yv, g = Z[~val], t[~val], Z[use], t[use], torch.Generator().manual_seed(s)
            torch.manual_seed(s)
            net = NeuMissMLP(Z.shape[1], self.K, **self.net)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.decay)
            plan = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=self.patience // 3)
            best, state, wait = np.inf, None, 0
            for _ in range(self.epochs):
                net.train()
                for i in torch.randperm(len(yt), generator=g).split(self.batch):
                    opt.zero_grad()
                    nn.functional.cross_entropy(net(Zt[i]), yt[i]).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(nn.functional.cross_entropy(net(Zv), yv))
                plan.step(v)
                if v < best - 1e-5:
                    best, state, wait = v, copy.deepcopy(net.state_dict()), 0
                else:
                    wait += 1
                if wait >= self.patience or not np.isfinite(v):
                    break
            if state is not None:
                net.load_state_dict(state)
            self.models.append(net.eval())
        return self

    def predict_proba(self, X):
        with np.errstate(all="ignore"), torch.no_grad():
            Z = self._scale(X)
            return torch.stack([torch.softmax(m(Z), 1) for m in self.models]).mean(0).double().numpy()
