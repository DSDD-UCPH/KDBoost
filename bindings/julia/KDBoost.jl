"""
    KDBoost

Lightweight Julia bindings to the Python `kdboost` package via `PythonCall`.

# Setup
```julia
using Pkg
Pkg.add("PythonCall")
include("bindings/julia/KDBoost.jl")
using .KDBoost
```
"""
module KDBoost

using PythonCall

export KDBoostRegressor,
    KDBoostClassifier,
    RBFKernel,
    MaternKernel,
    TanimotoKernel,
    CosineKernel,
    fit!,
    predict,
    predict_proba,
    predict_uncertainty,
    predict_components,
    reference_contributions

const _kb = Ref{Py}()
const _np = Ref{Py}()

function _py_kdboost()
    if !isassigned(_kb)
        _kb[] = pyimport("kdboost")
        _np[] = pyimport("numpy")
    end
    return _kb[]
end

_to_py_matrix(A::AbstractMatrix) = _np[].asarray(Matrix{Float64}(A))
_to_py_vector(v::AbstractVector{<:Real}) = _np[].asarray(Vector{Float64}(v))
_to_py_labels(v::AbstractVector) = _np[].asarray(collect(v))
_opt_matrix(S) = isnothing(S) ? pybuiltins.None : _to_py_matrix(S)

# --- Kernel constructors ---

RBFKernel() = _py_kdboost().RBFKernel()
MaternKernel(; nu::Real = 1.5) = _py_kdboost().MaternKernel(nu = Float64(nu))
TanimotoKernel() = _py_kdboost().TanimotoKernel()
CosineKernel() = _py_kdboost().CosineKernel()

# --- Estimators ---

struct KDBoostRegressor
    py::Py
end

function KDBoostRegressor(;
    kernel = nothing,
    n_estimators::Integer = 40,
    max_depth::Integer = 3,
    min_samples_leaf::Integer = 8,
    learning_rate::Real = 0.1,
    reg_lambda::Real = 1e-3,
    fit_kernel::Bool = true,
    kernel_update_interval::Integer = 4,
    warm_start_kernel::Bool = true,
    mean_fisher_shrinkage = nothing,
    scale_fisher_shrinkage = nothing,
    random_state::Integer = 0,
)
    kb = _py_kdboost()
    py_model = kb.KDBoostRegressor(
        kernel = isnothing(kernel) ? pybuiltins.None : kernel,
        n_estimators = Int(n_estimators),
        max_depth = Int(max_depth),
        min_samples_leaf = Int(min_samples_leaf),
        learning_rate = Float64(learning_rate),
        reg_lambda = Float64(reg_lambda),
        fit_kernel = fit_kernel,
        kernel_update_interval = Int(kernel_update_interval),
        warm_start_kernel = warm_start_kernel,
        mean_fisher_shrinkage = isnothing(mean_fisher_shrinkage) ? pybuiltins.None : Float64(mean_fisher_shrinkage),
        scale_fisher_shrinkage = isnothing(scale_fisher_shrinkage) ? pybuiltins.None : Float64(scale_fisher_shrinkage),
        random_state = Int(random_state),
    )
    return KDBoostRegressor(py_model)
end

struct KDBoostClassifier
    py::Py
end

function KDBoostClassifier(;
    kernel = nothing,
    n_estimators::Integer = 24,
    learning_rate::Real = 0.05,
    max_depth::Integer = 2,
    min_samples_leaf::Integer = 8,
    reg_lambda::Real = 1e-3,
    multiclass_strategy::AbstractString = "softmax",
    random_state::Integer = 0,
)
    kb = _py_kdboost()
    py_model = kb.KDBoostClassifier(
        kernel = isnothing(kernel) ? pybuiltins.None : kernel,
        n_estimators = Int(n_estimators),
        learning_rate = Float64(learning_rate),
        max_depth = Int(max_depth),
        min_samples_leaf = Int(min_samples_leaf),
        reg_lambda = Float64(reg_lambda),
        multiclass_strategy = String(multiclass_strategy),
        random_state = Int(random_state),
    )
    return KDBoostClassifier(py_model)
end

# --- Fit and Predict ---

function fit!(
    model::KDBoostRegressor,
    X::AbstractMatrix,
    y::AbstractVector{<:Real};
    structured = nothing,
)
    _py_kdboost()
    model.py.fit(_to_py_matrix(X), _to_py_vector(y), structured = _opt_matrix(structured))
    return model
end

function fit!(
    model::KDBoostClassifier,
    X::AbstractMatrix,
    y::AbstractVector;
    structured = nothing,
)
    _py_kdboost()
    model.py.fit(_to_py_matrix(X), _to_py_labels(y), structured = _opt_matrix(structured))
    return model
end

function predict(
    model::KDBoostRegressor,
    X::AbstractMatrix;
    structured = nothing,
    return_std::Bool = false,
)
    _py_kdboost()
    if return_std
        res = model.py.predict(_to_py_matrix(X), structured = _opt_matrix(structured), return_std = true)
        return (
            pyconvert(Vector{Float64}, res[0]),
            pyconvert(Vector{Float64}, res[1]),
        )
    end
    return pyconvert(Vector{Float64}, model.py.predict(_to_py_matrix(X), structured = _opt_matrix(structured)))
end

function predict(model::KDBoostClassifier, X::AbstractMatrix; structured = nothing)
    _py_kdboost()
    return pyconvert(Vector, model.py.predict(_to_py_matrix(X), structured = _opt_matrix(structured)))
end

function predict_proba(model::KDBoostClassifier, X::AbstractMatrix; structured = nothing)
    _py_kdboost()
    return pyconvert(Matrix{Float64}, model.py.predict_proba(_to_py_matrix(X), structured = _opt_matrix(structured)))
end

function predict_uncertainty(model::KDBoostRegressor, X::AbstractMatrix; structured = nothing)
    _py_kdboost()
    res = model.py.predict_uncertainty(_to_py_matrix(X), structured = _opt_matrix(structured))
    return (
        total_std = pyconvert(Vector{Float64}, res["total_std"]),
        epistemic_std = pyconvert(Vector{Float64}, res["epistemic_std"]),
        aleatoric_std = pyconvert(Vector{Float64}, res["aleatoric_std"]),
        total_var = pyconvert(Vector{Float64}, res["total_var"]),
        epistemic_var = pyconvert(Vector{Float64}, res["epistemic_var"]),
        aleatoric_var = pyconvert(Vector{Float64}, res["aleatoric_var"]),
    )
end

function predict_components(model::KDBoostRegressor, X::AbstractMatrix; structured = nothing)
    _py_kdboost()
    res = model.py.predict_components(_to_py_matrix(X), structured = _opt_matrix(structured))
    return (
        covariate_mean = pyconvert(Vector{Float64}, res["covariate_mean"]),
        gp_correction = pyconvert(Vector{Float64}, res["gp_correction"]),
        mean = pyconvert(Vector{Float64}, res["mean"]),
    )
end

function reference_contributions(model::KDBoostRegressor, X::AbstractMatrix; structured = nothing)
    _py_kdboost()
    return pyconvert(
        Matrix{Float64},
        model.py.reference_contributions(_to_py_matrix(X), structured = _opt_matrix(structured)),
    )
end

end # module KDBoost
