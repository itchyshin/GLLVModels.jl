# Response-domain validation shared by the Laplace fitters (#730).
#
# Without it an out-of-support cell makes the objective -Inf and the fitter returns a
# fit with `loglik = -Inf, converged = false`; a non-integer or NaN count fails late with
# an `InexactError` that does not mention the data. Only observed cells are checked, so
# `missing` entries and `mask = false` cells (the documented NA route) are untouched.

# Does the response `y` lie in the support named by `kind`?
# True when every entry of `Y` is a finite integer count (Integral eltype or
# Float64 0.0 / 1.0 style promotion after fit).
function _matrix_integer_responses(Y::AbstractMatrix)
    eltype(Y) <: Integer && return true
    @inbounds for t in axes(Y, 1), i in axes(Y, 2)
        v = Y[t, i]
        v isa Real && isfinite(v) && v >= 0 && isinteger(v) || return false
    end
    return true
end

function _require_integer_responses(Y::AbstractMatrix, caller::AbstractString)
    _matrix_integer_responses(Y) && return nothing
    throw(ArgumentError("$caller requires integer-valued responses " *
        "(AbstractMatrix{<:Integer} or a real matrix whose entries are whole numbers); " *
        "got eltype $(eltype(Y)) with a non-integral entry."))
end

# A whole number can still be too large for `Int` (1e20, say). The likelihood and the residuals
# convert counts with `Int(y)`, which would stop with an `InexactError` that does not name the
# cell. `mask` marks the observed cells (`nothing` = all); `missing` cells are skipped.
function _require_int_range(Y::AbstractMatrix, caller::AbstractString; mask = nothing)
    @inbounds for i in axes(Y, 2), t in axes(Y, 1)
        (mask === nothing || mask[t, i]) || continue
        v = Y[t, i]
        v isa Real && isfinite(v) && v > typemax(Int) || continue
        throw(ArgumentError("$caller: Y[$t, $i] = $v is too large to be a count; the largest " *
            "value accepted is typemax(Int) = $(typemax(Int)). Check the data for a wrong unit " *
            "or a missing-value code."))
    end
    return nothing
end

function _in_support(kind::Symbol, y, Nti)
    y isa Real && isfinite(y) || return false
    kind === :beta     && return 0 < y < 1
    kind === :positive && return y > 0
    kind === :finite   && return true
    kind === :nonneg_real && return y >= 0
    kind === :unit_closed && return 0 <= y <= 1
    (y >= 0 && y == round(y)) || return false      # :count and :binomial
    return kind === :binomial ? y <= Nti : true
end

function _support_text(kind::Symbol)
    kind === :beta     && return "Beta support, the open interval (0, 1)"
    kind === :positive && return "positive support, y > 0"
    kind === :finite   && return "real support, a finite number"
    kind === :nonneg_real && return "non-negative real support, y >= 0"
    kind === :unit_closed && return "closed unit interval [0, 1]"
    kind === :binomial && return "Binomial support, an integer 0 <= y <= N"
    return "Poisson support, a non-negative integer"
end

# _check_response_support(kind, Y, mask; caller, N = nothing)
#
# Throw an `ArgumentError` naming `caller`, the first offending cell, the number of
# offending cells and the allowed support when an observed cell of `Y` is outside the
# support for `kind` (`:count`, `:binomial` with trials `N`, `:beta`, `:positive`,
# `:nonneg_real`, `:unit_closed` or `:finite`).
# Non-finite cells count as offending; mask them or use `missing` for unobserved cells.
# `mask = nothing` means every non-`missing` cell is observed. `hint` is added to the message.
function _check_response_support(kind::Symbol, Y::AbstractMatrix, mask;
        caller::AbstractString, N = nothing, row0::Integer = 0, hint::AbstractString = "")
    p, n = size(Y)
    bad = 0
    first_bad = (0, 0)
    @inbounds for i in 1:n, t in 1:p
        (mask === nothing || mask[t, i]) || continue
        y = Y[t, i]
        ismissing(y) && continue
        if !_in_support(kind, y, N === nothing ? 1 : N[t, i])
            bad += 1
            bad == 1 && (first_bad = (t, i))
        end
    end
    bad == 0 && return nothing
    t, i = first_bad
    extra = kind === :binomial ? " with N[$(t + row0), $i] = $(N === nothing ? 1 : N[t, i])" : ""
    throw(ArgumentError("$caller: Y[$(t + row0), $i] = $(Y[t, i]) is outside the " *
        _support_text(kind) * extra * " ($bad observed cell(s) in total). " *
        "Fix the data, or mark unobserved cells `missing` / `mask = false`; " *
        "NaN and Inf are not valid responses." * hint))
end

# _check_binomial_trials(N, Y, mask; caller, row0 = 0)
#
# Binomial trial counts must be finite whole numbers at the observed cells. A NaN or negative
# count was already caught (as a response outside `0 <= y <= N`), but a fractional count
# (5.5) or `Inf` passed that test: the objective was then -Inf at every parameter value, so
# the fitter returned `loglik = -Inf, converged = false` with no message. Only observed cells
# are checked, as for the response; a mis-shaped `N` is left to the fitter's own shape check.
function _check_binomial_trials(N, Y::AbstractMatrix, mask; caller::AbstractString,
        row0::Integer = 0)
    (N isa AbstractMatrix && size(N) == size(Y)) || return nothing
    p, n = size(Y)
    bad = 0
    first_bad = (0, 0)
    for i in 1:n, t in 1:p
        (mask === nothing || mask[t, i]) || continue
        ismissing(Y[t, i]) && continue
        v = N[t, i]
        (v isa Real && isfinite(v) && v >= 0 && v == round(v)) && continue
        bad += 1
        bad == 1 && (first_bad = (t, i))
    end
    bad == 0 && return nothing
    t, i = first_bad
    throw(ArgumentError("$caller: N[$(t + row0), $i] = $(N[t, i]) is not a Binomial trial " *
        "count, which must be a finite whole number >= 0 ($bad observed cell(s) in total). " *
        "Fix the trial counts, or mark the cell unobserved (`missing` / `mask = false`)."))
end

# Support kind for the families the model-structure fitters share (`_cov_default_link`
# lists them); `nothing` for a family this table does not know, which is left unchecked.
function _family_support_kind(family)
    (family isa Poisson || family isa NegativeBinomial || family isa NB1) && return :count
    family isa Binomial && return :binomial
    family isa Beta && return :beta
    (family isa Gamma || family isa Exponential || family isa GenGamma) && return :positive
    return nothing
end

# `_family_support_kind` plus `Normal` (any finite real), for the fitters whose family set
# includes a Gaussian response (SPDE latent, coevolution, mixed-family).
_family_support_kind_normal(family) =
    family isa Normal ? :finite : _family_support_kind(family)

# `_check_response_support` for a fitter that takes `family`; `N` is the trials matrix
# (or `nothing`, meaning one trial) and is used for `Binomial` only.
function _check_family_response_support(family, Y::AbstractMatrix, mask;
        caller::AbstractString, N = nothing)
    kind = _family_support_kind(family)
    kind === nothing && return nothing
    _check_response_support(kind, Y, mask; caller = caller, N = N)
    kind === :binomial && _check_binomial_trials(N, Y, mask; caller = caller)
    return nothing
end

# Same as `_check_family_response_support` but a `Normal` family is also checked (finite).
function _check_family_response_support_normal(family, Y::AbstractMatrix, mask;
        caller::AbstractString, N = nothing)
    kind = _family_support_kind_normal(family)
    kind === nothing && return nothing
    _check_response_support(kind, Y, mask; caller = caller, N = N)
    kind === :binomial && _check_binomial_trials(N, Y, mask; caller = caller)
    return nothing
end

# Mixed-family fitter: one family per row of `Y`, checked row by row so the message names
# the true trait row. `N` is the p x n trials matrix (or `nothing`).
function _check_mixed_response_support(families, Y::AbstractMatrix, N;
        caller::AbstractString)
    for t in axes(Y, 1)
        kind = _family_support_kind_normal(families[t])
        kind === nothing && continue
        _check_response_support(kind, view(Y, t:t, :), nothing; caller = caller,
                                N = N === nothing ? nothing : view(N, t:t, :), row0 = t - 1)
        kind === :binomial && N isa AbstractMatrix && size(N) == size(Y) &&
            _check_binomial_trials(view(N, t:t, :), view(Y, t:t, :), nothing;
                                   caller = caller, row0 = t - 1)
    end
    return nothing
end

# Like `_sanitize_missing`, but also replaces the cells that `mask` marks unobserved, so a
# `NaN` (or any out-of-support) value in a masked-out cell never reaches an
# `Integer.(...)` conversion, the warm start or the objective. The result always has a
# concrete element type: `Int` data with a `Float64` placeholder, or a `Matrix{Any}`
# holding `missing` (e.g. from `readdlm`), are narrowed to the promoted value type, as the
# objectives cannot work on an abstract element type.
function _sanitize_unobserved(Y::AbstractMatrix, mask, placeholder)
    mask === nothing && return _sanitize_missing(Y, placeholder)
    out = [(mask[t, i] && !ismissing(Y[t, i])) ? Y[t, i] : placeholder
           for t in axes(Y, 1), i in axes(Y, 2)]
    isconcretetype(eltype(out)) && return out
    return convert(Matrix{mapreduce(typeof, promote_type, out; init = typeof(placeholder))}, out)
end

# _check_finite_covariates(X, caller; obs = nothing, unit = :cell, name = "X")
#
# Covariates must be finite where they are used. A NaN (or `missing`, or Inf) in `X` used
# to give an objective of NaN or -Inf, so the fitter returned `loglik = -Inf` and
# `converged = false` with no message. This throws an `ArgumentError` naming `caller`, the
# array, the first offending entry and the number of offending entries.
#
# `obs` is the observation mask (`nothing` = every cell observed). With `unit = :cell` the
# array is `p x n x q` and only the entries at observed cells are checked, so a covariate
# value hidden by `mask = false` / `missing` stays allowed. With `unit = :site` the array
# is `n x q` and a row is checked when its site has an observed cell; with `unit = :trait`
# it is `p x r` and a row is checked when its trait has one. A mask whose size does not
# match the array (3 x 29 against a 5 x 24 response, say) is a `DimensionMismatch`, raised
# before the scan reads it; the scan is bounds-checked as well.
function _check_finite_covariates(X::AbstractArray, caller::AbstractString;
        obs = nothing, unit::Symbol = :cell, name::AbstractString = "X")
    if obs !== nothing
        want = unit === :cell ? (size(X, 1), size(X, 2)) :
               unit === :site ? (nothing, size(X, 1)) : (size(X, 1), nothing)
        ok = ndims(obs) == 2 && (unit === :cell ? size(obs) == want :
             unit === :site ? size(obs, 2) == want[2] : size(obs, 1) == want[1])
        ok || throw(DimensionMismatch(
            "$caller: mask is $(size(obs)) but $name is $(size(X)); `mask` must have the shape " *
            "of Y (traits × units, true = observed) and match $name " *
            (unit === :cell ? "in its first two dimensions." :
             unit === :site ? "in its rows (units)." : "in its rows (traits).")))
    end
    bad = 0
    first_bad = nothing
    for I in CartesianIndices(X)
        x = X[I]
        (x isa Real && isfinite(x)) && continue
        if obs !== nothing
            seen = unit === :cell ? obs[I[1], I[2]] :
                   unit === :site ? any(view(obs, :, I[1])) : any(view(obs, I[1], :))
            seen || continue
        end
        bad += 1
        first_bad === nothing && (first_bad = I)
    end
    bad == 0 && return nothing
    idx = join(Tuple(first_bad), ", ")
    loc = obs === nothing ? "" : " at observed cells"
    hint = obs === nothing ? "Fix or impute the covariate." :
        "Fix or impute the covariate, or mark the response cell unobserved (`missing` / `mask = false`)."
    throw(ArgumentError("$caller: $name[$idx] = $(X[first_bad]) is not a finite number " *
        "($bad non-finite entr$(bad == 1 ? "y" : "ies")$loc). " *
        "Covariates must be finite; NaN, `missing` and Inf are not accepted. " * hint))
end

# Overflow- and underflow-safe BLAS-style scaled sum-of-squares accumulator.
@inline function _norm_update(scale::Float64, ssq::Float64, v::Float64)
    av = abs(v)
    av == 0.0 && return scale, ssq
    if av > scale
        r = scale / av
        return av, 1.0 + ssq * (r * r)
    else
        r = av / scale
        return scale, ssq + r * r
    end
end

# Check that a demeaned covariate design matrix `M` (m × q) has full column rank q.
# Per-column constancy is checked relative to each column's raw L2 norm `raw_norms[k]`
# so that floating-point rounding in the mean of a constant column (e.g. 0.1 or 2.3) is
# not mistaken for non-zero variation. For q > 1, columns are scaled to unit norm before
# SVD so rank detection is invariant to covariate units while accounting for shift-induced
# cancellation noise.
function _check_demeaned_cov_rank(M::Matrix{Float64}, raw_norms::Vector{Float64},
        caller::AbstractString; trait::Union{Nothing, Int} = nothing)
    m, q = size(M)
    q == 0 && return nothing
    const_tol = max(1e-10, 100.0 * sqrt(float(m)) * eps(Float64))
    col_norms = Vector{Float64}(undef, q)
    const_cols = Int[]
    @inbounds for k in 1:q
        sk = norm(view(M, :, k))
        col_norms[k] = sk
        rk = raw_norms[k]
        if !isfinite(sk) || !isfinite(rk) || sk <= const_tol * rk
            push!(const_cols, k)
        end
    end
    if !isempty(const_cols)
        cols_str = join(const_cols, ", ")
        if trait === nothing
            throw(ArgumentError(
                "$caller: covariate design X is rank-deficient (column(s) $cols_str are " *
                "constant within every trait and collinear with the per-trait intercepts); " *
                "drop the constant or collinear column(s)."))
        else
            throw(ArgumentError(
                "$caller: covariate design X is rank-deficient for trait $trait (column(s) " *
                "$cols_str are constant across observed sites and collinear with the trait " *
                "intercept); drop the constant or collinear column(s)."))
        end
    end
    q == 1 && return nothing

    max_ratio = 1.0
    @inbounds for k in 1:q
        sk = col_norms[k]
        for i in 1:m
            M[i, k] /= sk
        end
        ratio = raw_norms[k] / sk
        ratio > max_ratio && (max_ratio = ratio)
    end
    rank_tol = max(1e-10, 100.0 * q * sqrt(float(m)) * eps(Float64) * max_ratio)
    sv = svdvals(M)
    design_rank = count(>(rank_tol), sv)
    if design_rank < q
        if trait === nothing
            throw(ArgumentError(
                "$caller: covariate design X is rank-deficient after removing per-trait " *
                "intercepts (its $q columns have rank $design_rank); drop constant, " *
                "duplicated, or collinear covariate column(s)."))
        else
            throw(ArgumentError(
                "$caller: covariate design X is rank-deficient for trait $trait after " *
                "removing the trait intercept (its $q columns have rank $design_rank); " *
                "drop constant, duplicated, or collinear covariate column(s)."))
        end
    end
    return nothing
end

# Validate that a covariate design array has full column rank after projecting out the
# per-trait intercepts (respecting `obs`, where `nothing` means all cells are observed):
# - `mode = :shared` (`fit_gllvm_cov`): demean each trait's observed slice X[t, :, k] and
#   check the rank of the stacked (n_obs, q) demeaned design.
# - `mode = :per_trait` (`fit_gllvm_speciescov`): demean each trait t over its observed
#   sites and check the rank of each trait's (n_obs_t, q) demeaned design.
function _check_covariate_design_rank(X::AbstractArray{<:Real, 3}, caller::AbstractString;
        obs = nothing, mode::Symbol = :shared)
    p, n, q = size(X)
    if obs !== nothing
        ndims(obs) == 2 && size(obs) == (p, n) || throw(DimensionMismatch(
            "$caller: mask is $(size(obs)) but X is $(size(X)); `mask` must have the shape " *
            "of Y (traits × units, true = observed) and match X in its first two dimensions."))
    end
    q == 0 && return nothing
    mode === :shared || mode === :per_trait ||
        throw(ArgumentError("$caller: unknown covariate rank check mode :$mode"))

    if mode === :shared
        n_obs = 0
        p_obs = 0
        @inbounds for t in 1:p
            nt = 0
            for s in 1:n
                (obs === nothing || obs[t, s]) && (nt += 1)
            end
            if nt > 0
                n_obs += nt
                p_obs += 1
            end
        end
        dof = n_obs - p_obs
        dof >= q || throw(ArgumentError(
            "$caller: covariate design X is rank-deficient after removing per-trait " *
            "intercepts (need at least $q residual observed cells beyond the $p_obs " *
            "trait intercept(s), got $dof)."))

        M = Matrix{Float64}(undef, n_obs, q)
        raw_scale = zeros(Float64, q)
        raw_ssq = zeros(Float64, q)
        row = 0
        @inbounds for t in 1:p
            nt = 0
            for s in 1:n
                (obs === nothing || obs[t, s]) && (nt += 1)
            end
            nt == 0 && continue
            for k in 1:q
                acc = 0.0
                sc = raw_scale[k]
                ssq = raw_ssq[k]
                for s in 1:n
                    (obs === nothing || obs[t, s]) || continue
                    v = Float64(X[t, s, k])
                    isfinite(v) || throw(ArgumentError(
                        "$caller: X[$t, $s, $k] = $(X[t, s, k]) is not a finite number; " *
                        "covariates must be finite."))
                    acc += v
                    sc, ssq = _norm_update(sc, ssq, v)
                end
                raw_scale[k] = sc
                raw_ssq[k] = ssq
                μ = acc / nt
                r = row
                for s in 1:n
                    (obs === nothing || obs[t, s]) || continue
                    r += 1
                    M[r, k] = Float64(X[t, s, k]) - μ
                end
            end
            row += nt
        end
        raw_norms = [raw_scale[k] * sqrt(raw_ssq[k]) for k in 1:q]
        _check_demeaned_cov_rank(M, raw_norms, caller)
    else
        @inbounds for t in 1:p
            nt = 0
            for s in 1:n
                (obs === nothing || obs[t, s]) && (nt += 1)
            end
            nt > q || throw(ArgumentError(
                "$caller: covariate design X is rank-deficient for trait $t (need at " *
                "least $(q + 1) observed sites for an intercept plus $q covariate(s), got $nt)."))

            Mt = Matrix{Float64}(undef, nt, q)
            raw_norms = Vector{Float64}(undef, q)
            for k in 1:q
                acc = 0.0
                sc = 0.0
                ssq = 0.0
                for s in 1:n
                    (obs === nothing || obs[t, s]) || continue
                    v = Float64(X[t, s, k])
                    isfinite(v) || throw(ArgumentError(
                        "$caller: X[$t, $s, $k] = $(X[t, s, k]) is not a finite number; " *
                        "covariates must be finite."))
                    acc += v
                    sc, ssq = _norm_update(sc, ssq, v)
                end
                raw_norms[k] = sc * sqrt(ssq)
                μ = acc / nt
                r = 0
                for s in 1:n
                    (obs === nothing || obs[t, s]) || continue
                    r += 1
                    Mt[r, k] = Float64(X[t, s, k]) - μ
                end
            end
            _check_demeaned_cov_rank(Mt, raw_norms, caller; trait = t)
        end
    end
    return nothing
end

# 2D site-level covariate design (n × q): demean over observed sites and check full column rank.
function _check_covariate_design_rank(X::AbstractMatrix{<:Real}, caller::AbstractString;
        obs = nothing)
    n, q = size(X)
    if obs !== nothing
        ndims(obs) == 2 && size(obs, 2) == n || throw(DimensionMismatch(
            "$caller: mask is $(size(obs)) but X is $(size(X)); `mask` must have $n columns (units)."))
    end
    q == 0 && return nothing
    obs_sites = Int[]
    @inbounds for s in 1:n
        if obs === nothing || any(view(obs, :, s))
            push!(obs_sites, s)
        end
    end
    m = length(obs_sites)
    m > q || throw(ArgumentError(
        "$caller: covariate design X is rank-deficient (need at least $(q + 1) observed " *
        "sites for an intercept plus $q covariate(s), got $m)."))
    M = Matrix{Float64}(undef, m, q)
    raw_norms = Vector{Float64}(undef, q)
    @inbounds for k in 1:q
        acc = 0.0
        sc = 0.0
        ssq = 0.0
        for s in obs_sites
            v = Float64(X[s, k])
            isfinite(v) || throw(ArgumentError(
                "$caller: X[$s, $k] = $(X[s, k]) is not a finite number; " *
                "covariates must be finite."))
            acc += v
            sc, ssq = _norm_update(sc, ssq, v)
        end
        raw_norms[k] = sc * sqrt(ssq)
        μ = acc / m
        for (i, s) in enumerate(obs_sites)
            M[i, k] = Float64(X[s, k]) - μ
        end
    end
    _check_demeaned_cov_rank(M, raw_norms, caller)
    return nothing
end

# Species (row) indices whose observed cells are all zero counts.
function _all_zero_count_column_indices(Y::AbstractMatrix, mask)
    p, n = size(Y)
    cols = Int[]
    @inbounds for t in 1:p
        nobs = 0
        allzero = true
        for i in 1:n
            (mask === nothing || mask[t, i]) || continue
            y = Y[t, i]
            ismissing(y) && continue
            nobs += 1
            if y != 0
                allzero = false
                break
            end
        end
        (allzero && nobs > 0) && push!(cols, t)
    end
    return cols
end

# True when at least one cell is observed and every observed count is zero.
function _all_species_all_zero_counts(Y::AbstractMatrix, mask)
    seen = false
    @inbounds for i in axes(Y, 2), t in axes(Y, 1)
        (mask === nothing || mask[t, i]) || continue
        y = Y[t, i]
        ismissing(y) && continue
        iszero(y) || return false
        seen = true
    end
    return seen
end

# All-zero count columns (ruling on constant columns, second sentence). A species whose
# observed cells are all zero has no finite maximum-likelihood intercept: the fit runs to a
# large negative value and still reports `converged = true` (except a Poisson fit in which every
# species is all zero, which reports `false`: `_poisson_degenerate_converged`). The Poisson, ZIP and
# hurdle-Poisson fitters call this once per public call; it only warns (no number changes). A column with even one non-zero
# observed cell, a column with no observed cell at all, and sparse inputs are left alone.
# `maxlog = 1` as the NB2 Poisson-limit warning, but the logger's repeat counter is keyed by
# `_id`, which here is the fitter name and the exact column list written out (a Symbol made
# from that text: equal only when the text is equal, so two different column sets can never
# share a counter, and the same text gives the same id in every session and Julia version). A console therefore shows
# one message per distinct (fitter, columns) per session, not one per session.
function _warn_all_zero_count_columns(Y::AbstractMatrix, mask; caller::AbstractString)
    cols = _all_zero_count_column_indices(Y, mask)
    isempty(cols) && return nothing
    # ZIP only: the zero-inflation logit can also absorb the column, so it runs off too (observed on 24 fits:
    # logit +13 to +1600 and intercept -12 to -1500, with `converged = true`).
    zinote = caller == "fit_zip_gllvm" ? " The zero-inflation term of such a species also runs off to a large value, so it is not identified either." : ""
    # Hurdle: only the presence intercept runs off. The count part sees positive cells only, so the count
    # intercept of such a species does not enter the likelihood and stays at its start value.
    fate = caller == "fit_hurdle_poisson_gllvm" ?
        "the presence intercept of such a species has no finite maximum-likelihood value (it ends at a large negative number set by where the optimiser stops) and its count intercept stays at its start value, so `converged = true` does not mean either is identified." :
        "the intercept of such a species has no finite maximum-likelihood value (it ends at a large negative number set by where the optimiser stops), so `converged = true` does not mean it is identified."
    @warn "$caller: species column(s) $cols have no non-zero count in any observed cell. The fit still runs, but $fate$zinote Drop the column or treat its estimates as not identified." maxlog=1 _id=Symbol("all_zero_count_columns:", caller, ":", join(cols, ","))
    return nothing
end

# _check_dispersion_init(x, name, caller; lo = 0.0, hi = Inf, scalar = false)
#
# Entry check for a dispersion / shape / scale start value (`r_init`, `φ_init`, `α_init`,
# `σ_init`, `ν_init`, `nu_init`, `p_init`). Each entry of `x` (a real or a vector) must be
# finite and lie strictly inside (`lo`, `hi`). Before this check such a start was logged
# (`log(0)`, `log(NaN)`) into a `-Inf` objective and returned as `loglik = -Inf`,
# `converged = false` with no message, or died in a raw `DomainError`. `nothing` is the
# "use the default start" case and is left to the caller. `scalar = true` also refuses a
# vector, for the fitters whose `log(float(x))` takes one number only.
function _check_dispersion_init(x, name::AbstractString, caller::AbstractString;
        lo::Real = 0.0, hi::Real = Inf, scalar::Bool = false)
    x === nothing && return nothing
    scalar && !(x isa Real) && throw(ArgumentError(
        "$caller: $name must be one number; got $(repr(x))"))
    want = isfinite(hi) ? "finite and strictly between $lo and $hi" : "finite and > $lo"
    for (k, v) in pairs(x isa Real ? (x,) : x)
        (v isa Real && isfinite(v) && lo < v < hi) && continue
        cell = x isa Real ? "" : "[$k]"
        throw(ArgumentError("$caller: $name$cell must be $want; got $v"))
    end
    return nothing
end
