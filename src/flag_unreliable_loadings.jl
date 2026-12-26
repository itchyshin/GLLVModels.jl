# flag_unreliable_loadings: the Julia twin of gllvmTMB's flag_unreliable_loadings()
# (R/loading-ci.R at P1). Given per-entry raw Wald intervals on a confirmatory Λ,
# flag the entries whose interval does not exclude a "negligible" band around zero.
#
# The pinned rows and columns are dropped from the observed information before it is
# inverted, which is R's `sd_report$cov.fixed` (the pinned entries are mapped off in R,
# not parameters). `loading_ci` and `confint` use the same free-parameter covariance
# (#794), so their raw Wald SEs agree with the ones computed here.

"""
    flag_unreliable_loadings(fit::GllvmFit, y; null_region = (-0.1, 0.1),
                             level = :unit, method = :wald, conf_level = 0.95,
                             loading_scale = nothing) -> Vector{NamedTuple}
    flag_unreliable_loadings(rows::AbstractVector; null_region = (-0.1, 0.1),
                             loading_scale = nothing)
        -> Vector{NamedTuple}

Flag loadings whose confidence interval overlaps a band of negligible values, the
Julia counterpart of gllvmTMB's `flag_unreliable_loadings()`. An interval
`[lower, upper]` overlaps `null_region = (a, b)` when `upper >= a` and `lower <= b`;
such an entry is flagged `unreliable = true`, meaning the data do not show that the
trait responds non-trivially to that axis. Pinned entries get `unreliable = missing`,
because no inference is made about them.

The first method takes a confirmatory Gaussian fit, made with
`fit_gaussian_gllvm(y; K, lambda_constraint = M)`, and the response matrix `y` that
was passed to that call. Like R, it refuses a fit without pins, since a single entry
of an unpinned `Λ` is identified only up to rotation. The intervals are symmetric
Wald intervals on the raw loading scale (R's default `method = "wald"`,
`loading_scale = "raw"`) at `conf_level`, from the observed information of the free
parameters: pinned loadings are not parameters, so their rows and columns are
removed before the information is inverted, as in R's `sd_report\$cov.fixed`. A
pinned entry has `se = 0` and `lower = upper = estimate`. If the reduced
information is not positive definite, `se`, `lower` and `upper` are `NaN` in every
row, the pinned rows included, `pd_hessian = false`, and every `unreliable` is
`missing` (R's `loading_ci()` returns `NA` for every row). Only
`level = :unit`, the shared tier, is available, because `lambda_constraint` fits
have no other loading tier. The alias `:B` selects the same tier. Both symbols
and strings work for `level`, `method` and `loading_scale`. Supply finite responses
and a confidence level strictly between zero and one.

`pinned` marks the user's numeric entries of `M` and the structural zeros above the
diagonal of the first `K` rows (`k > i`). R marks only the user's entries, so a
structural zero the user left as `NA` is pinned here but reported by R as an unpinned
zero-width interval; stating that zero in `M`, as R's `confirmatory_lambda()` does,
gives the same rows on both sides.

The second method takes rows that already carry `estimate`, `lower`, `upper` and
`pinned` fields (for example the rows of [`loading_ci`](@ref)) and adds the flag
columns to each, which is R's data-frame input. A `missing` or `NaN` bound gives `unreliable = missing`.

When rows carry `loading_scale`, their non-missing labels must identify one scale
(`:raw` or `:standardized`) and match any explicit request. Rows without this field
remain valid. The function never rescales intervals. Choose two finite, increasing
bounds for `null_region` on the scale of the intervals.

Each returned row has `trait`, `axis`, `estimate`, `se`, `lower`, `upper`,
`conf_level`, `pinned`, `pd_hessian`, `unreliable`, `null_region_lo` and
`null_region_hi` (the second method keeps the input fields and adds the last three).
Rows run over traits first, then axes, as in R.

```julia
M = fill(NaN, 6, 2); M[1, 2] = 0.0; M[2, 1] = 0.0
fit = fit_gaussian_gllvm(y; K = 2, lambda_constraint = M)   # y centred by trait
flag_unreliable_loadings(fit, y)
flag_unreliable_loadings(fit, y; null_region = (-0.5, 0.5))
```
"""
function flag_unreliable_loadings(fit::GllvmFit, y::AbstractMatrix;
                                  null_region = (-0.1, 0.1),
                                  level::Union{Symbol, AbstractString} = :unit,
                                  method::Union{Symbol, AbstractString} = :wald,
                                  loading_scale::Union{Nothing, Symbol, AbstractString} = nothing,
                                  conf_level::Real = 0.95)
    a, b = _flag_null_region(null_region)
    String(level) in ("unit", "B") || throw(ArgumentError(
        "flag_unreliable_loadings: level must be :unit or :B; got $level"))
    String(method) == "wald" || throw(ArgumentError(
        "flag_unreliable_loadings: only method = :wald is supported; got $method"))
    loading_scale === nothing || String(loading_scale) == "raw" || throw(ArgumentError(
        "flag_unreliable_loadings: fits support only loading_scale = :raw; got $loading_scale"))
    !(conf_level isa Bool) && isfinite(conf_level) && 0 < conf_level < 1 ||
        throw(ArgumentError("conf_level must be finite and lie in (0, 1); got $conf_level"))
    M = hasproperty(fit.pars, :lambda_constraint) ? fit.pars.lambda_constraint : nothing
    (M === nothing || all(isnan, M)) && throw(ArgumentError(
        "flag_unreliable_loadings: per-entry Wald intervals on Λ are defined only for a " *
        "confirmatory fit; refit with fit_gaussian_gllvm(y; K, lambda_constraint = M). " *
        "Without pins Λ is identified only up to rotation."))
    p, K = fit.model.p, fit.model.K
    size(y, 1) == p || throw(DimensionMismatch("y must have p = $p rows; got $(size(y, 1))"))
    all(isfinite, y) || throw(ArgumentError("flag_unreliable_loadings: y must be finite"))
    Λ = fit.pars.Λ
    pinned = _lambda_constraint_is_pinned(M, p, K)

    # Observed information of the free parameters: drop the pinned loadings.
    θ̂ = fit.pars.θ_packed
    pin_idx = _lambda_constraint_pinned_theta_indices(fit)
    free = setdiff(1:length(θ̂), pin_idx)
    nll = _confint_reconstruct_nll(fit, y, nothing, nothing)
    V = nothing
    try
        H = ForwardDiff.hessian(nll, θ̂)[free, free]
        if all(isfinite, H)
            C = cholesky(Symmetric((H .+ H') ./ 2); check = false)
            issuccess(C) && (V = inv(C))
        end
    catch _e
        _e isa InterruptException && rethrow()
        V = nothing
    end
    pd = V !== nothing
    pos = Dict(j => r for (r, j) in enumerate(free))
    z = quantile(Normal(), 0.5 + conf_level / 2)

    rows = Vector{NamedTuple}(undef, p * K)
    r = 0
    for k in 1:K, i in 1:p
        r += 1
        est = Λ[i, k]
        # A pinned entry is exact, but like R's loading_ci() it gets se 0 only when the
        # free information is positive definite; otherwise every row is NaN (#794).
        se = if pinned[i, k]
            pd ? 0.0 : NaN
        elseif pd
            v = V[pos[_lambda_b_theta_index(fit, i, k)], pos[_lambda_b_theta_index(fit, i, k)]]
            v > 0 ? sqrt(v) : NaN
        else
            NaN
        end
        lo, hi = isfinite(se) ? (est - z * se, est + z * se) : (NaN, NaN)
        rows[r] = (; trait = i, axis = k, estimate = est, se = se, lower = lo, upper = hi,
                   conf_level = Float64(conf_level), pinned = pinned[i, k], pd_hessian = pd,
                   unreliable = _flag_overlap(lo, hi, pinned[i, k], a, b),
                   null_region_lo = a, null_region_hi = b)
    end
    return rows
end

function flag_unreliable_loadings(rows::AbstractVector;
                                  null_region = (-0.1, 0.1),
                                  loading_scale::Union{Nothing, Symbol, AbstractString} = nothing)
    a, b = _flag_null_region(null_region)
    requested = loading_scale === nothing ? nothing : _flag_scale(loading_scale)
    observed = nothing
    has_scale = false
    out = Vector{NamedTuple}(undef, length(rows))
    for (j, row) in enumerate(rows)
        all(hasproperty(row, f) for f in (:estimate, :lower, :upper, :pinned)) ||
            throw(ArgumentError(
                "flag_unreliable_loadings: each row needs the fields estimate, lower, upper " *
                "and pinned (the rows of loading_ci)"))
        if hasproperty(row, :loading_scale)
            has_scale = true
            if !ismissing(row.loading_scale)
                scale = _flag_scale(row.loading_scale)
                observed === nothing || observed == scale ||
                    throw(ArgumentError("rows must have one consistent loading_scale"))
                observed = scale
            end
        end
        flag = _flag_overlap(row.lower, row.upper, row.pinned, a, b)
        out[j] = merge(NamedTuple(row), (; unreliable = flag, null_region_lo = a, null_region_hi = b))
    end
    if has_scale
        observed === nothing && throw(ArgumentError("all loading_scale values are missing"))
        requested === nothing || requested == observed || throw(ArgumentError(
            "requested loading_scale = $requested does not match the intervals ($observed)"))
    end
    return out
end

function _flag_scale(value)
    value isa Union{Symbol, AbstractString} && String(value) in ("raw", "standardized") ||
        throw(ArgumentError("loading_scale must be :raw or :standardized; got $value"))
    return String(value)
end

function _flag_null_region(null_region)
    applicable(length, null_region) && length(null_region) == 2 &&
        all(x -> x isa Real && !(x isa Bool), null_region) ||
        throw(ArgumentError("null_region must contain two real, non-Boolean numbers"))
    a, b = Float64(null_region[1]), Float64(null_region[2])
    isfinite(a) && isfinite(b) && a < b || throw(ArgumentError(
        "null_region must have two numbers with null_region[1] < null_region[2]; got $null_region"))
    return a, b
end

# R: overlaps <- upper >= a & lower <= b; NA for pinned entries and for NA bounds
# (a `missing` or `NaN` bound gives a `missing` flag).
_flag_bound_unknown(x) = x === missing || isnan(x)
_flag_overlap(lo, hi, pinned::Bool, a, b) =
    pinned || _flag_bound_unknown(lo) || _flag_bound_unknown(hi) ? missing : (hi >= a && lo <= b)
