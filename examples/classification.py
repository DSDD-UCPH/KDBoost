"""Binary prediction with a separately supplied representation."""

import numpy as np
from kdboost import KDBoostClassifier

rng = np.random.default_rng(42)
X = rng.normal(size=(60, 2))
S = rng.uniform(size=(60, 2))
y = np.where(X[:, 0] + S[:, 0] > 0, "positive", "negative")
model = KDBoostClassifier(n_estimators=3, min_samples_leaf=4, random_state=42)
model.fit(X[:45], y[:45], structured=S[:45])
print("Class order:", model.classes_)
print("First probabilities:", model.predict_proba(X[45:], structured=S[45:])[0])
