"""Mix supplied representations without adding their columns to the trees."""

import numpy as np
from kdboost import KDBoostRegressor, KernelComponent, MixtureKernel, RBFKernel, TanimotoKernel

rng = np.random.default_rng(42)
X = rng.normal(size=(60, 3))
fingerprint = rng.integers(0, 2, size=(60, 16))
embedding = rng.normal(size=(60, 6))
S = np.column_stack([fingerprint, embedding])
y = X[:, 0] + fingerprint[:, 0] + 0.1 * embedding[:, 0]
kernel = MixtureKernel(
    [
        KernelComponent("fingerprint", TanimotoKernel(), slice(0, 16)),
        KernelComponent("embedding", RBFKernel(), slice(16, 22)),
    ]
)
model = KDBoostRegressor(kernel=kernel, n_estimators=3, fit_kernel=True)
model.fit(X[:45], y[:45], structured=S[:45])
print("Predictions:", model.predict(X[45:48], structured=S[45:48]))
print("Component scales:", model.kernel_.component_variances(model.kernel_parameters_))
