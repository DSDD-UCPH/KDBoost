# Interface and scientific conventions

## Public estimators

`KDBoostRegressor` fits scalar Gaussian regression. Its constructor exposes the commonly used tree, Fisher-geometry and kernel-fitting controls. Parameters are stored unchanged for cloning. Learned attributes end in `_`:

- `n_features_in_`, `n_structured_features_in_`: validated column counts.
- `kernel_`, `kernel_parameters_`: fitted covariance construction.
- `history_`: optimization history.
- `estimator_`: the underlying research estimator, with all diagnostics.

`initial_log_variance` initializes GP covariance amplitude. It is not an observation-noise setting. `initial_log_lengthscale` initializes kernels with a lengthscale. `initial_kernel_parameters` provides the complete parameter vector for other kernel families. The Gaussian observation log variance is fitted by the original engine.

`fit_kernel=True` enables covariance-parameter fitting; it does not choose a kernel family. Scalar `split_search='hybrid'` compares ordinary and covariance-aware proposals. The default `'proposal'` retains the research estimator default. `scale_geometry='profiled'` enables the existing profiled Fisher geometry. These options do not introduce new algorithms.

`KDBoostClassifier` maps arbitrary valid class labels to the existing binary/OVR engines. Probabilities integrate the approximate latent posterior; plugin probabilities are different and remain available from `estimator_`. Kernel parameters are fixed for classification. It does not implement an automatically coupled softmax likelihood.

Every separately supplied representation must have the same row order as the covariates. Supply it again at prediction. Missing, nonfinite or mismatched inputs raise an error. No sparse array support is claimed. Built-in kernels expect numeric two-dimensional representations. Custom kernels implement `kdboost.kernels.Kernel`.

## Multiple representations

Use `KernelComponent(name, kernel, columns)` to select columns of a supplied joint representation. `AdditiveKernel` combines component covariances; `MixtureKernel` uses a total scale and simplex weights. See `examples/multiple_representations.py`. Combining columns in `structured` does not concatenate them into tree inputs.

Weights describe a fitted covariance mixture; they are not explained variance. Correlated representations can exchange weight. Kernel choice and representations remain scientific input decisions.

## Multivariate and advanced interfaces

The tested research modules are retained for reproduction. Their lower-level APIs deliberately expose Gram matrices and covariance controls rather than hiding them in the convenience estimators:

```python
from kdboost import RegularizedMultiOutputGaussianBoostRegressor

model = RegularizedMultiOutputGaussianBoostRegressor(**configuration)
model.fit(X_train, Y_train, K_train, B_initial, R_initial)
mean, covariance = model.predict(X_test, K_test_train, K_test_test)
```

Use training-only choices for `configuration`, representations and preprocessing. `K_train` is a unit-diagonal observation Gram matrix. Cross/test matrices must refer to the same fitted kernel. `B` and `R` are output covariance matrices. The covariance returned here is observation-major: each observation's outputs are contiguous. This advanced estimator does not claim scikit-learn cloning support.

Alternative likelihood, softmax and low-rank modules are research interfaces, not automatically selected by the public estimators. Their existence does not imply that they were used for every paper figure.

## Uncertainty and contributions

Scalar `predict_joint` returns observation covariance, including heteroscedastic noise. `predict_distribution` is marginal: multiplying its marginal densities does not reconstruct the correlated joint density. Marginal CRPS and joint NLPD measure different aspects of prediction.

Reference contributions decompose the conditional GP mean with fitted parameters and coefficients held fixed. Their sum is the correction to the fitted covariate mean, not the difference to a separately trained covariate-only model. Large opposite-signed terms can cancel. For classification, plotted contributions are in latent log-odds units; their sum is not a probability change.

Default convenience settings are for usability. Saved paper figure values came from the research configurations and original evaluation protocols; adapting the interface does not rerun or replace those results.
