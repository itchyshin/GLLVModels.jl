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
    grid = collect(Float64, tau)
    all(i -> grid[i] > 0 && (isfinite(grid[i]) || isinf(tau[i])), eachindex(grid)) ||
        throw(ArgumentError("finite tau must remain positive and finite in Float64"))
    return sort!(grid)
end

function _ridge_trait_names(y::AbstractMatrix, trait_names)
    p = size(y, 1)
    p > 0 || throw(ArgumentError("no traits were found in y"))
    if trait_names === nothing
        return ["t$i" for i in 1:p]
    end
    trait_names isa Union{AbstractString,Symbol} &&
        throw(ArgumentError("trait_names must be a collection of names, not one name"))
    given = collect(trait_names)   # a generator or other collection of names is fine
    length(given) == p ||
        throw(ArgumentError("trait_names length ($(length(given))) must equal p ($p)"))
    return vec(string.(given))   # repeated names are accepted; see `_ridge_names_repeat`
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
    haskey(fit_kw, :loading_ridge) &&
        throw(ArgumentError("set the loading ridge through tau only"))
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

# Port of gllvmTMB R/ridge-path.R (.ridge_path_verdict and print.gllvmTMB_ridge_path).
import Printf

function _ridge_thresholds(elasticity_thresh, boundary_rel_thresh)
    for (name, x) in (("elasticity_thresh", elasticity_thresh),
                      ("boundary_rel_thresh", boundary_rel_thresh))
        x isa Real && !(x isa Bool) && isfinite(x) && x > 0 ||
            throw(ArgumentError("$name must be a finite positive scalar"))
    end
end

# Rows are matched to traits by name. Two traits with one name show up as two
# different loadings under the same name at the same tau.
function _ridge_names_repeat(path)
    seen = Dict{Any,Any}()
    any(eachindex(path.trait)) do i
        v = path.max_loading[i]
        !isequal(get!(seen, (path.trait[i], path.tau[i]), v), v)
    end
end

function _ridge_path_verdict(tau, max_loading; convergence = nothing,
        elasticity_thresh = 0.10, boundary_rel_thresh = 0.10)
    _ridge_thresholds(elasticity_thresh, boundary_rel_thresh)
    length(max_loading) == length(tau) ||
        throw(ArgumentError("max_loading must have one value per tau"))
    isnothing(convergence) || length(convergence) == length(tau) ||
        throw(ArgumentError("convergence must have one value per tau"))

    finite = Int[]
    boundary = nothing
    inf_unconverged = false
    for i in eachindex(tau)
        t, v = tau[i], max_loading[i]
        (ismissing(t) || ismissing(v) || isnan(t) || isnan(v)) && continue
        # R #1590 applies the convergence filter only to the unpenalised refit.
        if isfinite(t)
            push!(finite, i)
        elseif !isnothing(convergence) && !isequal(convergence[i], 0)
            inf_unconverged = true
        elseif isnothing(boundary)
            boundary = i
        end
    end
    insufficient = (; verdict = "insufficient", mode = "none", inf_unconverged)
    isempty(finite) && return insufficient
    sort!(finite; by = i -> tau[i])
    if isnothing(boundary)
        length(finite) >= 2 || return insufficient
        i, j = finite[end-1], finite[end]
    else
        i, j = last(finite), boundary
    end
    tau1, tau2 = Float64(tau[i]), Float64(tau[j])
    v1, v2 = Float64(max_loading[i]), Float64(max_loading[j])
    if isnothing(boundary)
        tau1 > 0 || return insufficient
        span = log(tau2) - log(tau1)
        isfinite(span) && span > 0 || return insufficient
        statistic = (log(max(v2, eps())) - log(max(v1, eps()))) / span
        mode, threshold = "elasticity", elasticity_thresh
    else
        statistic = (v2 - v1) / max(abs(v1), eps())
        mode, threshold = "boundary", boundary_rel_thresh
    end
    verdict = isfinite(statistic) && statistic > threshold ? "penalty-determined" : "interior"
    return (; verdict, mode, tau1, tau2, v1, v2, statistic, inf_unconverged)
end

"""
    GLLVModels.ridge_path_verdict(path::GllvmRidgePath;
        elasticity_thresh=0.10, boundary_rel_thresh=0.10)

Return one named tuple per trait in first appearance order. A converged
unpenalised refit gives the signed relative change from the largest finite
scale. Otherwise use the log-log slope at the last two finite scales.
As in gllvmTMB, finite rows with available loadings are retained regardless
of convergence code. Only a finite statistic strictly above its threshold
is classified as penalty-determined. Insufficient rows omit the statistic
and endpoints.
"""
function ridge_path_verdict(path::GllvmRidgePath;
        elasticity_thresh = 0.10, boundary_rel_thresh = 0.10)
    _ridge_thresholds(elasticity_thresh, boundary_rel_thresh)
    _ridge_names_repeat(path) && throw(ArgumentError(
        "trait names repeat, so the rows of a trait cannot be told apart; give distinct trait_names"))
    groups = Dict{String,Vector{Int}}()
    for (i, trait) in enumerate(path.trait)
        push!(get!(Vector{Int}, groups, trait), i)
    end
    return map(unique(path.trait)) do trait
        rows = groups[trait]
        result = _ridge_path_verdict(path.tau[rows], path.max_loading[rows];
            convergence = path.convergence[rows], elasticity_thresh, boundary_rel_thresh)
        (; trait, result...)
    end
end

_ridge_cell(x) = string(x)
_ridge_cell(::Missing) = "NA"
_ridge_cell(x::AbstractFloat) = Printf.@sprintf("%.7g", x)

function Base.show(io::IO, ::MIME"text/plain", path::GllvmRidgePath)
    println(io, "gllvmTMB ridge-path sensitivity table")
    columns = map(fieldnames(GllvmRidgePath)) do name
        cells = [string(name); _ridge_cell.(getfield(path, name))]
        lpad.(cells, maximum(textwidth, cells))
    end
    for row in zip(columns...)
        println(io, join(row, " "))
    end
    if _ridge_names_repeat(path)
        print(io, "\nNo per-trait classification: trait names repeat.")
        return
    end
    print(io, "\nPer-trait classification (see ?ridge_path for the boundary/elasticity rule):")
    for v in ridge_path_verdict(path)
        print(io, "\n  ", v.trait, ": ")
        if v.verdict == "insufficient"
            print(io, "insufficient finite-tau evidence to classify.")
        else
            print(io, v.verdict == "penalty-determined" ?
                "penalty-determined (moves toward boundary)" :
                "interior (stabilises as penalty weakens)")
            print(io, " [tau ", _ridge_cell(v.tau1), " -> ", _ridge_cell(v.tau2))
            Printf.@printf(io, ": max|loading| %.3f -> %.3f, ", v.v1, v.v2)
            if v.mode == "boundary"
                Printf.@printf(io, "relative change to Inf %.1f%%]", 100 * v.statistic)
            else
                Printf.@printf(io, "log-log elasticity %.3f]", v.statistic)
            end
        end
        v.inf_unconverged && print(io, " The tau = Inf refit did not converge.")
    end
end
