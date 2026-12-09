"""Separate tree covariates and structured inputs; no external dataset needed."""

import numpy as np
from kdboost import KDBoostRegressor, RBFKernel

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 3))
S = rng.uniform(size=(100, 2))
y = np.sin(X[:, 0]) + 0.5 * S[:, 0] + rng.normal(scale=0.2, size=100)
train, test = np.arange(80), np.arange(80, 100)
model = KDBoostRegressor(kernel=RBFKernel(), n_estimators=6, random_state=42)
model.fit(X[train], y[train], structured=S[train])
mean, std = model.predict(X[test], structured=S[test], return_std=True)
contributions = model.reference_contributions(X[test], structured=S[test])
components = model.predict_components(X[test], structured=S[test])
np.testing.assert_allclose(contributions.sum(axis=1), components["gp_correction"])
print(f"R-squared: {model.score(X[test], y[test], structured=S[test]):.3f}")
print("First prediction and standard deviation:", mean[0], std[0])
