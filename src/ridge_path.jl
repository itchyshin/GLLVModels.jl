# ridge-path sensitivity sweep (twin: gllvmTMB::ridge_path).

"""
    GllvmRidgePath

EXPERIMENTAL: result of [`ridge_path`](@ref); one row per (`tau`, trait) pair with
loading-stability diagnostics. Column vectors mirror R's `gllvmTMB_ridge_path`
data frame (`tau`, `trait`, `max_loading`, `communality`, `logLik_at_map`,
`convergence`, `fit_error`).
"""
struct GllvmRidgePath
    tau::Vector{Float64}
    trait::Vector{String}
    max_loading::Vector{Union{Missing, Float64}}
    communality::Vector{Union{Missing, Float64}}
    logLik_at_map::Vector{Union{Missing, Float64}}
    convergence::Vector{Union{Missing, Int}}
    fit_error::Vector{Union{Missing, String}}
end

function Base.show(io::IO, path::GllvmRidgePath)
    print(io, "GllvmRidgePath(", length(path.tau), " rows, ",
          length(unique(path.trait)), " traits)")
end

function _validate_ridge_tau(tau::AbstractVector{<:Real})
    isempty(tau) && throw(ArgumentError(
        "tau must be one or more positive numbers (Inf is allowed)"))
    any(isnan, tau) && throw(ArgumentError("tau must not contain NaN"))
    # `Inf > 0` is true, so `t > 0` already admits +Inf. The old `|| isinf(t)`
    # clause also admitted `-Inf` (`isinf(-Inf)`), which gllvmTMB rejects
    # (`any(tau <= 0)`). `-Inf` then took the plain-ML branch (`isinf`).
    all(t -> t > 0, tau) || throw(ArgumentError(
        "tau must be positive (use Inf for plain ML without ridge)"))
    return sort(collect(Float64, tau))
end

function _ridge_trait_names(y::AbstractMatrix, trait_names)
    p = size(y, 1)
    if trait_names === nothing
        return ["t$i" for i in 1:p]
    end
    length(trait_names) == p ||
        throw(ArgumentError("trait_names length ($(length(trait_names))) must equal p ($p)"))
    return collect(string.(trait_names))
end

"""Largest `|Λ[t,k]|` per trait row (unit-tier loadings only)."""
function _max_loading_by_trait(Λ::AbstractMatrix)
    p = size(Λ, 1)
    [maximum(abs, @view Λ[t, :]) for t in 1:p]
end

"""
    ridge_path(y; K, tau=..., trait_names=nothing, fit_kw...) -> GllvmRidgePath

EXPERIMENTAL: sweep the Gaussian GLLVM loading ridge (`loading_ridge`, R's `tau`) over
`tau` and report per-trait `max|loading|` and unit-tier communality at each
grid point. Every `tau` is a **cold** refit with default initial values (no
warm-start from the previous grid point), matching `gllvmTMB::ridge_path()`.

`tau = Inf` requests plain ML (`loading_ridge = Inf`). `logLik_at_map` is the
unpenalised marginal log-likelihood at the penalised (MAP) point.

Only the closed-form Gaussian J1 route (`fit_gaussian_gllvm` with default
`aghq=false`, no `mask`, `offset`, `lambda_constraint`, `X` or `X_lv`, no
phylogenetic block, `K_W = 0`, `has_diag = false`) is supported. A finite
`tau` on any other route throws `ArgumentError`: the profiled-σ penalty is
not gllvmTMB's MAP.
"""
function ridge_path(y::AbstractMatrix; K::Integer,
        tau::AbstractVector{<:Real} = [0.5, 1, 2, 4, 8, Inf],
        trait_names = nothing, fit_kw...)
    τ_sorted = _validate_ridge_tau(tau)
    traits = _ridge_trait_names(y, trait_names)
    p = size(y, 1)
    nrows = length(τ_sorted) * p
    out_tau = Vector{Float64}(undef, nrows)
    out_trait = Vector{String}(undef, nrows)
    out_ml = Vector{Union{Missing, Float64}}(undef, nrows)
    out_comm = Vector{Union{Missing, Float64}}(undef, nrows)
    out_ll = Vector{Union{Missing, Float64}}(undef, nrows)
    out_conv = Vector{Union{Missing, Int}}(undef, nrows)
    out_err = Vector{Union{Missing, String}}(undef, nrows)
    row = 0
    for τ_i in τ_sorted
        ridge = isinf(τ_i) ? Inf : τ_i
        try
            # The Gaussian fitter accepts K = 0 (#1146), but there is no loading to penalise.
            K == 0 && throw(ArgumentError(
                "K must lie in 1:p (got K = 0, p = $p): ridge_path needs a latent factor"))
            # `convergence` is the optimiser's code, as in R, so a Heywood case is not flagged here;
            # the `communality` column shows it.
            fit = fit_gaussian_gllvm(y; K = K, loading_ridge = ridge, _flag_limits = false,
                                     fit_kw...)
            Λ = fit.pars.Λ
            mload = _max_loading_by_trait(Λ)
            comm = try
                extract_communality(fit; level = :unit)
            catch e
                e isa InterruptException && rethrow()
                fill(missing, p)
            end
            conv_code = fit.converged ? 0 : 1
            ll = fit.logLik
            for t in 1:p
                row += 1
                out_tau[row] = τ_i
                out_trait[row] = traits[t]
                out_ml[row] = mload[t]
                out_comm[row] = comm[t]
                out_ll[row] = ll
                out_conv[row] = conv_code
                out_err[row] = missing
            end
        catch err
            err isa InterruptException && rethrow()
            # A finite ridge on a non-J1 route is a caller error, not a failed grid point.
            err isa ArgumentError && occursin("finite loading_ridge", err.msg) && rethrow()
            msg = sprint(showerror, err)
            for t in 1:p
                row += 1
                out_tau[row] = τ_i
                out_trait[row] = traits[t]
                out_ml[row] = missing
                out_comm[row] = missing
                out_ll[row] = missing
                out_conv[row] = missing
                out_err[row] = msg
            end
        end
    end
    return GllvmRidgePath(out_tau, out_trait, out_ml, out_comm, out_ll, out_conv, out_err)
end