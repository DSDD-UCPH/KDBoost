"""Scikit-learn-style interfaces to the unchanged research implementations."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .binary_classification import FisherLaplaceBinaryClassifier
from .correlated_fisher_spatial import CorrelatedNaturalGradientRegressor
from .kernels import Kernel, RBFKernel
from .multiclass_classification import OneVsRestFisherLaplaceClassifier
from .native_softmax import NativeSoftmaxKDBoostClassifier


class _StructuredInputs:
    """Validate row-aligned representations separately from tree covariates."""

    def _fit_inputs(self, X, y, structured):
        X, y = check_X_y(X, y, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.uses_separate_structure_ = structured is not None
        S = X if structured is None else check_array(structured, dtype=float)
        if len(S) != len(X):
            raise ValueError("structured and X must have the same number of rows")
        self.n_structured_features_in_ = S.shape[1]
        return X, y, S.copy()

    def _predict_inputs(self, X, structured):
        check_is_fitted(self, "estimator_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of columns as during fit")
        if structured is None and self.uses_separate_structure_:
            raise ValueError("Pass structured=... as during fit")
        S = X if structured is None else check_array(structured, dtype=float)
        if len(S) != len(X) or S.shape[1] != self.n_structured_features_in_:
            raise ValueError("structured must have one row per X and the fitted width")
        return X, S


class KDBoostRegressor(RegressorMixin, _StructuredInputs, BaseEstimator):
    """Gaussian distributional trees plus a structured GP correction.

    Parameters follow scikit-learn conventions: they are unchanged until fit,
    can be inspected with ``get_params`` and set with ``set_params``. ``kernel``
    is a :class:`kdboost.kernels.Kernel`; the default is RBF. Separate scientific
    representations are passed as ``structured`` to fit and prediction methods.
    If omitted at fit, the tree covariates also supply the representation.

    ``predict`` returns means. ``return_std=True`` additionally returns marginal
    observation standard deviations, including GP and observation uncertainty.
    ``predict_joint`` returns the full observation covariance. The dense fitting
    engine and its tree/kernel optimization are unchanged.

    Extra research controls are available through the original estimator in
    ``kdboost.correlated_fisher_spatial`` rather than hidden **kwargs here.
    """

    def __init__(
        self,
        *,
        kernel: Kernel | None = None,
        n_estimators=12,
        max_depth=2,
        min_samples_leaf=10,
        learning_rate=0.2,
        reg_lambda=1e-3,
        split_search="proposal",
        scale_geometry="fixed",
        geometry="full",
        mean_fisher_shrinkage=None,
        scale_fisher_shrinkage=None,
        fit_kernel=False,
        kernel_update_interval=3,
        warm_start_kernel=False,
        analytic_kernel_grad=True,
        weighted_proposals=False,
        max_features=None,
        subsample=1.0,
        initial_log_variance=0.0,
        initial_log_lengthscale=0.0,
        initial_kernel_parameters=None,
        random_state=0,
    ):
        self.kernel = kernel
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.split_search = split_search
        self.scale_geometry = scale_geometry
        self.geometry = geometry
        self.mean_fisher_shrinkage = mean_fisher_shrinkage
        self.scale_fisher_shrinkage = scale_fisher_shrinkage
        self.fit_kernel = fit_kernel
        self.kernel_update_interval = kernel_update_interval
        self.warm_start_kernel = warm_start_kernel
        self.analytic_kernel_grad = analytic_kernel_grad
        self.weighted_proposals = weighted_proposals
        self.max_features = max_features
        self.subsample = subsample
        self.initial_log_variance = initial_log_variance
        self.initial_log_lengthscale = initial_log_lengthscale
        self.initial_kernel_parameters = initial_kernel_parameters
        self.random_state = random_state

    def fit(self, X, y, *, structured=None):
        """Fit to scalar responses; representation rows must align with X."""
        X, y, S = self._fit_inputs(X, y, structured)
        estimator = CorrelatedNaturalGradientRegressor(
            kernel=self.kernel,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            reg_lambda=self.reg_lambda,
            split_search=self.split_search,
            scale_geometry=self.scale_geometry,
            geometry=self.geometry,
            mean_fisher_shrinkage=self.mean_fisher_shrinkage,
            scale_fisher_shrinkage=self.scale_fisher_shrinkage,
            fit_kernel=self.fit_kernel,
            kernel_update_interval=self.kernel_update_interval,
            warm_start_kernel=self.warm_start_kernel,
            analytic_kernel_grad=self.analytic_kernel_grad,
            weighted_proposals=self.weighted_proposals,
            max_features=self.max_features,
            subsample=self.subsample,
            random_state=self.random_state,
        ).fit(
            X,
            S,
            y,
            init_log_gp_variance=self.initial_log_variance,
            init_log_lengthscale=self.initial_log_lengthscale,
            init_kernel_parameters=self.initial_kernel_parameters,
        )
        self.estimator_ = estimator
        self.kernel_ = estimator.kernel
        self.kernel_parameters_ = estimator.kernel_parameters_.copy()
        self.history_ = estimator.history_
        return self

    def predict(self, X, *, structured=None, return_std=False):
        """Predict observation means and optionally marginal standard deviations."""
        X, S = self._predict_inputs(X, structured)
        mean, variance = self.estimator_.predict(X, S)
        if return_std:
            return mean, np.sqrt(np.maximum(variance, 0.0))
        return mean

    def predict_joint(self, X, *, structured=None):
        """Return mean (n,) and observation covariance (n, n)."""
        X, S = self._predict_inputs(X, structured)
        return self.estimator_.predict_joint(X, S)

    def score(self, X, y, sample_weight=None, *, structured=None):
        """Return R-squared, allowing separately supplied representations."""
        return r2_score(y, self.predict(X, structured=structured), sample_weight=sample_weight)

    def predict_distribution(self, X, *, structured=None):
        """Return scipy's marginal Normal distributions (not a joint density)."""
        mean, std = self.predict(X, structured=structured, return_std=True)
        return norm(loc=mean, scale=std)

    def reference_contributions(self, X, *, structured=None):
        """Signed additive GP mean contributions, in response units.

        Columns follow training-row order. These conditional fitted terms sum
        to the GP correction; they are neither causal effects nor refit/leave-
        one-out influences and can cancel strongly.
        """
        _, S = self._predict_inputs(X, structured)
        cross = self.estimator_._kernel_matrix(S, self.estimator_.spatial_train_)
        return cross * self.estimator_.train_state_.alpha[None, :]

    def predict_components(self, X, *, structured=None):
        """Return the fitted covariate mean, GP correction and total mean."""
        X, S = self._predict_inputs(X, structured)
        covariate_mean, _ = self.estimator_.tabular_parameters(X)
        cross = self.estimator_._kernel_matrix(S, self.estimator_.spatial_train_)
        correction = cross @ self.estimator_.train_state_.alpha
        return {
            "covariate_mean": covariate_mean,
            "gp_correction": correction,
            "mean": covariate_mean + correction,
        }

    def predict_uncertainty(self, X, *, structured=None):
        """Decompose predictive variance into observation-level (aleatoric) and GP (epistemic) parts."""
        X, S = self._predict_inputs(X, structured)
        _, total_var = self.estimator_.predict(X, S)
        total_var = np.maximum(total_var, 0.0)
        _, eta = self.estimator_.tabular_parameters(X)
        aleatoric_var = np.maximum(np.exp(eta), 0.0)
        epistemic_var = np.maximum(total_var - aleatoric_var, 0.0)
        return {
            "total_var": total_var,
            "epistemic_var": epistemic_var,
            "aleatoric_var": aleatoric_var,
            "total_std": np.sqrt(total_var),
            "epistemic_std": np.sqrt(epistemic_var),
            "aleatoric_std": np.sqrt(aleatoric_var),
        }


class KDBoostClassifier(ClassifierMixin, _StructuredInputs, BaseEstimator):
    """Fisher-Laplace KDBoost classifier with posterior-integrated probabilities.

    Binary labels use a Bernoulli Fisher-Laplace model. For three or more
    classes, ``multiclass_strategy='ovr'`` (default) fits normalized one-vs-rest
    Bernoulli models, whereas ``multiclass_strategy='softmax'`` fits the native
    coupled multiclass softmax Fisher-Laplace model with Monte Carlo predictive
    variance marginalization. Kernel parameters are fixed at the supplied
    initialization.
    """

    def __init__(
        self,
        *,
        kernel: Kernel | None = None,
        n_estimators=12,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=8,
        reg_lambda=1e-3,
        split_search="proposal",
        multiclass_strategy="ovr",
        initial_log_variance=0.0,
        initial_log_lengthscale=0.0,
        initial_kernel_parameters=None,
        random_state=0,
    ):
        self.kernel = kernel
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.reg_lambda = reg_lambda
        self.split_search = split_search
        self.multiclass_strategy = multiclass_strategy
        self.initial_log_variance = initial_log_variance
        self.initial_log_lengthscale = initial_log_lengthscale
        self.initial_kernel_parameters = initial_kernel_parameters
        self.random_state = random_state

    def fit(self, X, y, *, structured=None):
        """Fit class labels, with a fixed kernel on the supplied representation."""
        check_classification_targets(y)
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("y must be a one-dimensional array of class labels")
        classes, encoded = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Classification requires at least two classes")
        if self.multiclass_strategy not in {"ovr", "softmax"}:
            raise ValueError("multiclass_strategy must be 'ovr' or 'softmax'")
        X, _, S = self._fit_inputs(X, encoded, structured)
        kernel = self.kernel if self.kernel is not None else RBFKernel()
        parameters = (
            kernel.initial_parameters(self.initial_log_variance, self.initial_log_lengthscale)
            if self.initial_kernel_parameters is None
            else kernel.validate_parameters(self.initial_kernel_parameters)
        )
        gram = kernel.matrix(S, S, parameters)
        if len(classes) == 2:
            estimator = FisherLaplaceBinaryClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                split_search=self.split_search,
                random_state=self.random_state,
            ).fit(X, encoded, gram)
        elif self.multiclass_strategy == "softmax":
            estimator = NativeSoftmaxKDBoostClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                per_class_trees=True,
                random_state=self.random_state,
            ).fit(X, encoded, gram)
        else:
            estimator = OneVsRestFisherLaplaceClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                split_search=self.split_search,
                random_state=self.random_state,
            ).fit(X, encoded, gram)
        self.classes_ = classes
        self.structured_train_ = S
        self.kernel_ = kernel
        self.kernel_parameters_ = np.array(parameters, copy=True)
        self.estimator_ = estimator
        return self

    def predict_proba(self, X, *, structured=None):
        """Return probabilities with columns ordered as classes_."""
        X, S = self._predict_inputs(X, structured)
        cross = self.kernel_.matrix(S, self.structured_train_, self.kernel_parameters_)
        test = self.kernel_.matrix(S, S, self.kernel_parameters_)
        return self.estimator_.predict_proba(X, cross, test)

    def predict(self, X, *, structured=None):
        """Return the label with maximum predictive probability."""
        probabilities = self.predict_proba(X, structured=structured)
        indices = (
            (probabilities[:, 1] >= 0.5).astype(int)
            if len(self.classes_) == 2
            else np.argmax(probabilities, axis=1)
        )
        return self.classes_[indices]

    def score(self, X, y, sample_weight=None, *, structured=None):
        """Return accuracy, allowing separately supplied representations."""
        return accuracy_score(
            y, self.predict(X, structured=structured), sample_weight=sample_weight
        )
