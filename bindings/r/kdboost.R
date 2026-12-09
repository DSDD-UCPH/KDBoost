# KDBoost R bindings via reticulate.
#
# Prerequisites:
#   install.packages("reticulate")
#   # Install the Python package into the active reticulate Python environment:
#   # reticulate::py_install("git+https://github.com/DSDD-UCPH/KDBoost.git")
#
# Usage:
#   source("bindings/r/kdboost.R")
#   model <- kdboost_regressor(kernel = kdboost_rbf_kernel(), fit_kernel = TRUE)
#   kdboost_fit(model, X_train, y_train, structured = S_train)
#   pred <- kdboost_predict(model, X_test, structured = S_test, return_std = TRUE)

.kdboost_py <- function() {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("The 'reticulate' package is required. Install it with install.packages('reticulate').")
  }
  reticulate::import("kdboost", delay_load = FALSE)
}

.as_float_matrix <- function(x) {
  m <- as.matrix(x)
  storage.mode(m) <- "double"
  m
}

.as_float_vector <- function(y) {
  as.numeric(y)
}

# --- Kernel constructors ---

kdboost_rbf_kernel <- function() {
  .kdboost_py()$RBFKernel()
}

kdboost_matern_kernel <- function(nu = 1.5) {
  .kdboost_py()$MaternKernel(nu = as.numeric(nu))
}

kdboost_tanimoto_kernel <- function() {
  .kdboost_py()$TanimotoKernel()
}

kdboost_cosine_kernel <- function() {
  .kdboost_py()$CosineKernel()
}

# --- Estimators ---

kdboost_regressor <- function(
  kernel = NULL,
  n_estimators = 40L,
  max_depth = 3L,
  min_samples_leaf = 8L,
  learning_rate = 0.1,
  reg_lambda = 1e-3,
  fit_kernel = TRUE,
  kernel_update_interval = 4L,
  warm_start_kernel = TRUE,
  mean_fisher_shrinkage = NULL,
  scale_fisher_shrinkage = NULL,
  random_state = 0L
) {
  kb <- .kdboost_py()
  kb$KDBoostRegressor(
    kernel = kernel,
    n_estimators = as.integer(n_estimators),
    max_depth = as.integer(max_depth),
    min_samples_leaf = as.integer(min_samples_leaf),
    learning_rate = as.numeric(learning_rate),
    reg_lambda = as.numeric(reg_lambda),
    fit_kernel = isTRUE(fit_kernel),
    kernel_update_interval = as.integer(kernel_update_interval),
    warm_start_kernel = isTRUE(warm_start_kernel),
    mean_fisher_shrinkage = if (is.null(mean_fisher_shrinkage)) NULL else as.numeric(mean_fisher_shrinkage),
    scale_fisher_shrinkage = if (is.null(scale_fisher_shrinkage)) NULL else as.numeric(scale_fisher_shrinkage),
    random_state = as.integer(random_state)
  )
}

kdboost_classifier <- function(
  kernel = NULL,
  n_estimators = 24L,
  learning_rate = 0.05,
  max_depth = 2L,
  min_samples_leaf = 8L,
  reg_lambda = 1e-3,
  multiclass_strategy = "softmax",
  random_state = 0L
) {
  kb <- .kdboost_py()
  kb$KDBoostClassifier(
    kernel = kernel,
    n_estimators = as.integer(n_estimators),
    learning_rate = as.numeric(learning_rate),
    max_depth = as.integer(max_depth),
    min_samples_leaf = as.integer(min_samples_leaf),
    reg_lambda = as.numeric(reg_lambda),
    multiclass_strategy = as.character(multiclass_strategy),
    random_state = as.integer(random_state)
  )
}

# --- Fitting and prediction ---

kdboost_fit <- function(model, X, y, structured = NULL) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  y_vec <- if (is.integer(y) || is.factor(y) || is.character(y)) as.vector(y) else .as_float_vector(y)
  model$fit(X_mat, y_vec, structured = S_mat)
  invisible(model)
}

kdboost_predict <- function(model, X, structured = NULL, return_std = FALSE) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  if (isTRUE(return_std)) {
    res <- model$predict(X_mat, structured = S_mat, return_std = TRUE)
    return(list(mean = as.numeric(res[[1]]), std = as.numeric(res[[2]])))
  }
  as.numeric(model$predict(X_mat, structured = S_mat))
}

kdboost_predict_proba <- function(model, X, structured = NULL) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  probs <- as.matrix(model$predict_proba(X_mat, structured = S_mat))
  colnames(probs) <- as.character(model$classes_)
  probs
}

kdboost_uncertainty <- function(model, X, structured = NULL) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  res <- model$predict_uncertainty(X_mat, structured = S_mat)
  data.frame(
    total_std = as.numeric(res$total_std),
    epistemic_std = as.numeric(res$epistemic_std),
    aleatoric_std = as.numeric(res$aleatoric_std),
    total_var = as.numeric(res$total_var),
    epistemic_var = as.numeric(res$epistemic_var),
    aleatoric_var = as.numeric(res$aleatoric_var)
  )
}

kdboost_components <- function(model, X, structured = NULL) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  res <- model$predict_components(X_mat, structured = S_mat)
  data.frame(
    covariate_mean = as.numeric(res$covariate_mean),
    gp_correction = as.numeric(res$gp_correction),
    mean = as.numeric(res$mean)
  )
}

kdboost_contributions <- function(model, X, structured = NULL) {
  X_mat <- .as_float_matrix(X)
  S_mat <- if (is.null(structured)) NULL else .as_float_matrix(structured)
  as.matrix(model$reference_contributions(X_mat, structured = S_mat))
}
