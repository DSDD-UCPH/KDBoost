# KDBoost for R

Lightweight R bindings to `kdboost` powered by [`reticulate`](https://rstudio.github.io/reticulate/).

## Setup

```r
install.packages("reticulate")
# Point reticulate to a Python environment where kdboost is installed:
# reticulate::use_condaenv("your-env", required = TRUE)
# Or install directly:
# reticulate::py_install(".")

source("bindings/r/kdboost.R")
```

## Regression with uncertainty decomposition and reference attribution

```r
set.seed(0)
X_train <- matrix(rnorm(80 * 4), nrow = 80, ncol = 4)
S_train <- matrix(rnorm(80 * 2), nrow = 80, ncol = 2)
y_train <- sin(X_train[, 1]) + 0.5 * cos(S_train[, 1]) + rnorm(80, sd = 0.2)

X_test <- matrix(rnorm(20 * 4), nrow = 20, ncol = 4)
S_test <- matrix(rnorm(20 * 2), nrow = 20, ncol = 2)

model <- kdboost_regressor(
  kernel = kdboost_rbf_kernel(),
  n_estimators = 30L,
  fit_kernel = TRUE,
  warm_start_kernel = TRUE
)
kdboost_fit(model, X_train, y_train, structured = S_train)

pred <- kdboost_predict(model, X_test, structured = S_test, return_std = TRUE)
unc <- kdboost_uncertainty(model, X_test, structured = S_test)
contrib <- kdboost_contributions(model, X_test, structured = S_test)
```

## Classification

```r
clf <- kdboost_classifier(
  kernel = kdboost_rbf_kernel(),
  n_estimators = 20L,
  multiclass_strategy = "softmax"
)
kdboost_fit(clf, X_train, labels_train, structured = S_train)
probs <- kdboost_predict_proba(clf, X_test, structured = S_test)
```
