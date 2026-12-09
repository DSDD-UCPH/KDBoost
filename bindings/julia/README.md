# KDBoost for Julia

Lightweight Julia bindings to `kdboost` powered by [`PythonCall.jl`](https://github.com/JuliaPy/PythonCall.jl).

## Setup

```julia
using Pkg
Pkg.add("PythonCall")

# If using an existing Python environment with kdboost installed:
# ENV["JULIA_PYTHONCALL_EXE"] = "/path/to/python"

include("bindings/julia/KDBoost.jl")
using .KDBoost
```

## Regression with uncertainty decomposition and reference attribution

```julia
X_train = randn(80, 4)
S_train = randn(80, 2)
y_train = sin.(X_train[:, 1]) .+ 0.5 .* cos.(S_train[:, 1]) .+ 0.2 .* randn(80)

X_test = randn(20, 4)
S_test = randn(20, 2)

model = KDBoostRegressor(
    kernel = RBFKernel(),
    n_estimators = 30,
    fit_kernel = true,
    warm_start_kernel = true,
)
fit!(model, X_train, y_train; structured = S_train)

mean, std = predict(model, X_test; structured = S_test, return_std = true)
unc = predict_uncertainty(model, X_test; structured = S_test)
contrib = reference_contributions(model, X_test; structured = S_test)
```

## Classification

```julia
clf = KDBoostClassifier(
    kernel = RBFKernel(),
    n_estimators = 20,
    multiclass_strategy = "softmax",
)
fit!(clf, X_train, labels_train; structured = S_train)
probs = predict_proba(clf, X_test; structured = S_test)
```
