"""Prediction models: persistence, Ridge, ElasticNet, RF, LightGBM, residual decomposition, optional transfer.

All estimators accept a 2D target array with columns ordered as
[structural target, acoustic target]. Targets are next-observation levels.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _as2d(y):
    y = np.asarray(y, dtype=float)
    return y.reshape(-1, 1) if y.ndim == 1 else y


def grouped_folds(groups, n_splits: int, seed: int):
    """Deterministic cell-grouped folds. Yields (train_idx, test_idx). A cell is never split."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    n_splits = min(n_splits, len(uniq))
    if n_splits < 2:
        raise ValueError("Need at least two groups for grouped CV")
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    assign = {g: i % n_splits for i, g in enumerate(order)}
    fold = np.array([assign[g] for g in groups])
    for k in range(n_splits):
        yield np.where(fold != k)[0], np.where(fold == k)[0]


class Persistence(BaseEstimator, RegressorMixin):
    """Prediction equals the current level. current_idx lists the feature columns holding current targets."""

    def __init__(self, current_idx=None):
        self.current_idx = current_idx

    def fit(self, X, y, groups=None):
        if not self.current_idx:
            raise ValueError("Persistence needs current_idx")
        return self

    def predict(self, X):
        out = np.asarray(X, dtype=float)[:, list(self.current_idx)]
        return out[:, 0] if out.shape[1] == 1 else out


def _lightgbm(**params):
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("lightgbm is required for the LightGBM model") from exc
    return MultiOutputRegressor(lgb.LGBMRegressor(verbose=-1, random_state=0, **params))


def make_model(name: str, params: dict | None = None, **context):
    """Factory. context may carry current_idx, struct_idx, spec_idx."""
    p = dict(params or {})
    if name == "persistence":
        return Persistence(current_idx=context.get("current_idx"))
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "elastic_net":
        return make_pipeline(StandardScaler(), ElasticNet(max_iter=20000, **p))
    if name == "random_forest":
        return RandomForestRegressor(random_state=0, n_jobs=1, **p)
    if name == "lightgbm":
        return _lightgbm(**p)
    if name == "residual_decomposition":
        return ResidualDecomposition(struct_idx=context["struct_idx"], spec_idx=context["spec_idx"], **p)
    raise ValueError(f"Unknown model: {name}")


class ResidualDecomposition(BaseEstimator, RegressorMixin):
    """Spectral-structural residual decomposition (predictive, not causal).

    Each target is split into a within-domain base prediction and a cross-domain
    residual correction:
      structural target = base_S(structural features) + h_S(spectral features, base_A)
      acoustic target   = base_A(spectral features)   + h_A(structural features, base_S)
    Base predictions that feed the residual models are out-of-fold over cells,
    so the residual models never see in-sample fits. Only features are used at
    prediction time, never targets.
    """

    def __init__(self, struct_idx=None, spec_idx=None, base_alpha=1.0,
                 coupling_alpha=0.01, coupling_l1_ratio=0.5, n_splits=5, seed=0,
                 use_coupling=True):
        self.struct_idx = struct_idx
        self.spec_idx = spec_idx
        self.base_alpha = base_alpha
        self.coupling_alpha = coupling_alpha
        self.coupling_l1_ratio = coupling_l1_ratio
        self.n_splits = n_splits
        self.seed = seed
        self.use_coupling = use_coupling

    def _base(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=self.base_alpha))

    def _coupler(self):
        return make_pipeline(StandardScaler(), ElasticNet(alpha=self.coupling_alpha,
                                                          l1_ratio=self.coupling_l1_ratio, max_iter=20000))

    def _split(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, list(self.struct_idx)], X[:, list(self.spec_idx)]

    def fit(self, X, y, groups=None):
        Y = _as2d(y)
        if Y.shape[1] != 2:
            raise ValueError("ResidualDecomposition needs two targets: [structural, acoustic]")
        if groups is None:
            raise ValueError("groups (cell ids) are required for out-of-fold base predictions")
        Xs, Xa = self._split(X)
        groups = np.asarray(groups)
        oof = np.zeros_like(Y)
        oof_fold = np.full(len(Y), -1)
        self.oof_base_train_idx_ = []
        for k, (tr, te) in enumerate(grouped_folds(groups, self.n_splits, self.seed)):
            assert not (set(groups[tr]) & set(groups[te])), "cross-fitting folds must be section-disjoint"
            oof[te, 0] = self._base().fit(Xs[tr], Y[tr, 0]).predict(Xs[te])
            oof[te, 1] = self._base().fit(Xa[tr], Y[tr, 1]).predict(Xa[te])
            oof_fold[te] = k
            self.oof_base_train_idx_.append(tr)
        self.oof_ = oof
        self.oof_fold_ = oof_fold
        self.base_s_ = self._base().fit(Xs, Y[:, 0])
        self.base_a_ = self._base().fit(Xa, Y[:, 1])
        if self.use_coupling:
            self.h_s_ = self._coupler().fit(np.column_stack([Xa, oof[:, 1]]), Y[:, 0] - oof[:, 0])
            self.h_a_ = self._coupler().fit(np.column_stack([Xs, oof[:, 0]]), Y[:, 1] - oof[:, 1])
        return self

    def predict_parts(self, X):
        """Stage 1 base predictions (bs, ba) and Stage 2 corrections (rs, ra), each of shape (n,)."""
        Xs, Xa = self._split(X)
        bs, ba = self.base_s_.predict(Xs), self.base_a_.predict(Xa)
        if not self.use_coupling:
            return {"bs": bs, "ba": ba, "rs": np.zeros_like(bs), "ra": np.zeros_like(ba)}
        rs = self.h_s_.predict(np.column_stack([Xa, ba]))
        ra = self.h_a_.predict(np.column_stack([Xs, bs]))
        return {"bs": bs, "ba": ba, "rs": rs, "ra": ra}

    def predict(self, X):
        q = self.predict_parts(X)
        return np.column_stack([q["bs"] + q["rs"], q["ba"] + q["ra"]])


class ResidualTransfer(BaseEstimator, RegressorMixin):
    """Optional transfer: a fitted source-domain model plus a ridge residual learned on the target domain."""

    def __init__(self, source_model=None, alpha=1.0):
        self.source_model = source_model
        self.alpha = alpha

    def fit(self, X, y, groups=None):
        if self.source_model is None:
            raise ValueError("source_model must be a fitted estimator")
        Y = _as2d(y)
        base = _as2d(self.source_model.predict(X))
        self.resid_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, Y - base)
        return self

    def predict(self, X):
        return _as2d(self.source_model.predict(X)) + _as2d(self.resid_.predict(X))


__all__ = ["Persistence", "ResidualDecomposition", "ResidualTransfer", "grouped_folds", "make_model", "clone"]
