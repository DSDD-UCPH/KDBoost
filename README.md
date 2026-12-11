# KDBoost: Probabilistic Boosting with Domain Kernels

[![PyPI](https://img.shields.io/pypi/v/kdboost.svg)](https://pypi.org/project/kdboost/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.12893-b31b1b.svg)](https://arxiv.org/abs/2612.12893)
[![Tests](https://github.com/DSDD-UCPH/KDBoost/actions/workflows/tests.yml/badge.svg)](https://github.com/DSDD-UCPH/KDBoost/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Kernel-Distributional Boosting (KDBoost)** jointly learns covariate-dependent predictive distributions (via distributional tree boosting) and domain-kernel Gaussian processes under a shared likelihood, coupling boosted-tree updates across observations through the correlated Fisher information.

<p align="center">
  <img src="https://raw.githubusercontent.com/DSDD-UCPH/KDBoost/main/docs/figures/fig1_overview.png" alt="Overview of KDBoost" width="100%">
</p>

## Why KDBoost?

In many scientific domains, observations carry both **measured covariates** $`\mathbf{x}`$ (tabular descriptors, physical parameters, socioeconomic variables) and **domain representations** $`\mathbf{s}`$ (spatial coordinates, molecular fingerprints and embeddings, gravitational waveforms, or neural spike trains).

- **Joint likelihood and correlated Fisher updates:** Boosted trees learn the covariate-dependent mean $`F_\mu(\mathbf{x})`$ and observation log-variance $`F_\eta(\mathbf{x})`$, while domain kernels define a Gaussian-process covariance $`\mathbf{K}_\theta(\mathbf{s}, \mathbf{s})`$. Both components are estimated jointly, and tree leaves are refitted under the correlated Fisher information so similarity between observations shapes every boosting update.
- **Epistemic and aleatoric uncertainty decomposition:** Predictive variance separates cleanly into covariate-dependent observation noise $`\exp[F_\eta(\mathbf{x}_\ast)]`$ (aleatoric) and conditional GP similarity uncertainty $`k_{\ast\ast} - \mathbf{k}_\ast^{\mathsf T}\boldsymbol{\Sigma}^{-1}\mathbf{k}_\ast`$ (epistemic), supporting shift robustness and uncertainty-guided active learning.
- **Reference-observation attribution:** Every GP correction decomposes additively into signed contributions from individual training observations (and, for additive kernels, across domain representations).
- **Flexible response models:** Scalar Gaussian regression, multi-representation additive kernels, multivariate Gaussian regression, and binary or native-softmax Fisher–Laplace classification.

<p align="center">
  <img src="https://raw.githubusercontent.com/DSDD-UCPH/KDBoost/main/docs/figures/fig2_synthetic.png" alt="Synthetic ablation isolating tree and kernel contributions" width="100%">
</p>

---

## Installation

Python 3.10 or newer:

```bash
pip install kdboost
# Or install from source with optional plotting and test dependencies:
python -m pip install '.[paper,test]'
```

For development:

```bash
python -m pip install -e '.[dev,paper]'
```

---

## Quick Start (Python)

### 1. Distributional regression with a domain kernel

```python
from kdboost import KDBoostRegressor, RBFKernel

model = KDBoostRegressor(
    kernel=RBFKernel(),
    n_estimators=40,
    max_depth=3,
    fit_kernel=True,
    warm_start_kernel=True,
    random_state=0,
)
model.fit(X_train, y_train, structured=S_train)

# Predictive mean and marginal standard deviation
mean, std = model.predict(X_test, structured=S_test, return_std=True)

# Full joint predictive covariance or scipy Normal distributions
joint_mean, joint_cov = model.predict_joint(X_test, structured=S_test)
dist = model.predict_distribution(X_test, structured=S_test)
```

`X` holds the measured covariates passed to the boosted trees; `S` (`structured`) holds the row-aligned domain representation passed to the kernel (not given to the trees). If `structured` is omitted, the kernel uses `X`.

### 2. Epistemic vs. aleatoric uncertainty & reference attribution

```python
# Separate conditional GP epistemic uncertainty from covariate-dependent aleatoric noise
unc = model.predict_uncertainty(X_test, structured=S_test)
epistemic_std = unc["epistemic_std"]  # ideal for active learning acquisition
aleatoric_std = unc["aleatoric_std"]  # aleatoric noise

# Decompose predictions into covariate mean + signed training-observation contributions
components = model.predict_components(X_test, structured=S_test)
contrib = model.reference_contributions(X_test, structured=S_test)
# contrib[i, j] is training row j's signed conditional contribution to test row i;
# contrib.sum(axis=1) equals components["gp_correction"].
```

### 3. Multiple domain representations (additive kernels)

Combine fingerprints, learned embeddings, or other domain representations with `AdditiveKernel` or `MixtureKernel` (`TanimotoKernel`, `RBFKernel`, `MaternKernel`, `CosineKernel`, or custom `Kernel` subclasses):

```python
from kdboost import AdditiveKernel, KernelComponent, KDBoostRegressor, RBFKernel, TanimotoKernel

# Suppose S concatenates 2048-bit fingerprints (cols 0:2048) and embeddings (cols 2048:)
kernel = AdditiveKernel(
    [
        KernelComponent("fingerprint", TanimotoKernel(), slice(0, 2048)),
        KernelComponent("embedding", RBFKernel(), slice(2048, None)),
    ]
)

model = KDBoostRegressor(kernel=kernel, n_estimators=60, fit_kernel=True, warm_start_kernel=True)
model.fit(X_train, y_train, structured=S_train)
```

### 4. Binary and multiclass classification

```python
from kdboost import KDBoostClassifier, RBFKernel

clf = KDBoostClassifier(
    kernel=RBFKernel(),
    n_estimators=24,
    multiclass_strategy="softmax",  # "softmax" (native coupled) or "ovr" (one-vs-rest)
    random_state=0,
)
clf.fit(X_train, labels_train, structured=S_train)
probs = clf.predict_proba(X_test, structured=S_test)
preds = clf.predict(X_test, structured=S_test)
```

Runnable scripts are available in [`examples/regression.py`](examples/regression.py), [`examples/classification.py`](examples/classification.py), [`examples/multiple_representations.py`](examples/multiple_representations.py), [`examples/molecular_smiles.py`](examples/molecular_smiles.py), [`examples/spatial_regression.py`](examples/spatial_regression.py), and [`examples/active_learning_bo.py`](examples/active_learning_bo.py). Full API documentation is in [`docs/API.md`](docs/API.md).

---

## Bindings for R and Julia

Thin, zero-compilation bindings are provided in [`bindings/`](bindings/) so you can call the exact same KDBoost engine natively from R or Julia.

### R (`reticulate`)

See [`bindings/r/README.md`](bindings/r/README.md) and [`bindings/r/kdboost.R`](bindings/r/kdboost.R):

```r
source("bindings/r/kdboost.R")

model <- kdboost_regressor(kernel = kdboost_rbf_kernel(), n_estimators = 40L, fit_kernel = TRUE)
kdboost_fit(model, X_train, y_train, structured = S_train)

pred <- kdboost_predict(model, X_test, structured = S_test, return_std = TRUE)
unc  <- kdboost_uncertainty(model, X_test, structured = S_test)
attr <- kdboost_contributions(model, X_test, structured = S_test)
```

### Julia (`PythonCall`)

See [`bindings/julia/README.md`](bindings/julia/README.md) and [`bindings/julia/KDBoost.jl`](bindings/julia/KDBoost.jl):

```julia
include("bindings/julia/KDBoost.jl")
using .KDBoost

model = KDBoostRegressor(kernel = RBFKernel(), n_estimators = 40, fit_kernel = true)
fit!(model, X_train, y_train; structured = S_train)

mean, std = predict(model, X_test; structured = S_test, return_std = true)
unc = predict_uncertainty(model, X_test; structured = S_test)
contrib = reference_contributions(model, X_test; structured = S_test)
```

---

## Benchmarks Across Scientific Domains

### Spatial distribution shift (European NUTS-2 GDP)
<p align="center">
  <img src="https://raw.githubusercontent.com/DSDD-UCPH/KDBoost/main/docs/figures/fig3_gdp.png" alt="European GDP under spatial distribution shifts" width="100%">
</p>

### Multi-representation molecular prediction (Macrocycle permeability)
<p align="center">
  <img src="https://raw.githubusercontent.com/DSDD-UCPH/KDBoost/main/docs/figures/fig4_macrocycles.png" alt="Macrocycle permeability multi-representation prediction and attribution" width="100%">
</p>

### Multivariate regression & classification (Gravitational waves and retinal spike trains)
<p align="center">
  <img src="https://raw.githubusercontent.com/DSDD-UCPH/KDBoost/main/docs/figures/fig5_gw_neural.png" alt="Gravitational waves and neural spike-train classification" width="100%">
</p>

---

## Reproducing Paper Figures & Tests

- [`paper/README.md`](paper/README.md) documents the rendering commands and included figure-value inputs under `paper/results/`.
- Raw benchmark datasets and pretrained models are not redistributed; see [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md).
- Run the test suite and release audit locally:

```bash
python -m pytest tests -q
python tools/audit_release.py
```

## Citation

If you use KDBoost in your work, please cite:

```bibtex
@article{verhellen2026kdboost,
  title         = {KDBoost: Probabilistic Boosting with Domain Kernels for Interpretable Scientific Prediction},
  author        = {Verhellen, Jonas and De Deyn, Timothy and Vermillet, Arnault-Quentin and Kooistra, Albert J.},
  year          = {2026},
  eprint        = {2612.12893},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.12893}
}
```

Citation metadata is also provided in [`CITATION.cff`](CITATION.cff).

## License

Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
