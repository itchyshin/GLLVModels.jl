# extract_Gamma, extract_coevolution_modules, and predict_cross_covariance for a
# fitted kernel tier of a GaussianSourcesFit (true-parity Wave 1, slice W1-4).
#
# Julia counterparts of gllvmTMB::extract_Gamma,
# gllvmTMB::extract_coevolution_modules, and
# gllvmTMB::predict_cross_covariance (R/extract-sigma.R at P1,
# 9539352f66f2db2cc26b1c393e67212a359b60c9). The first two start from
# extract_Sigma(fit, level, part = "shared", link_residual = "none"), the
# trait-by-trait shared covariance Lambda Lambda' of the named tier, and slice
# it by trait. Here the same matrix is the fitted trait covariance of the named
# source of a `fit_gaussian_sources` / `fit_kernel_latent_gllvm` fit, whose rows
# and columns are the traits (the rows of Y). This is R's orientation: rows of
# Gamma are row_traits, columns are col_traits, in the order given.
#
# The older `extract_Gamma(fit::GllvmFit; ...)` method (src/extract_gamma.jl) is
# a different estimand: it slices the phylo loadings of the Hadamard fit, whose
# rows are the stacked species, not the traits.

# The shared (Lambda Lambda') trait covariance of the source named `level`.
function _sources_shared_covariance(fit::GaussianSourcesFit, level)
    (level isa Symbol || level isa AbstractString) && !isempty(string(level)) ||
        throw(ArgumentError("`level` must be one non-empty source name (Symbol or String)."))
    name = Symbol(level)
    k = findfirst(s -> s.name === name, fit.sources)
    k === nothing && throw(ArgumentError(
        "no source named `$(name)` in the fit; available: " *
        join(string.(getfield.(fit.sources, :name)), ", ") * "."))
    s = fit.sources[k]
    shared = (s.mode === :latent && !s.unique) || s.mode === :dep
    shared || throw(ArgumentError(
        "source `$(name)` has no separable shared covariance (mode = :$(s.mode)" *
        (s.unique ? ", unique = true" : "") * "); refit it as a latent tier with " *
        "unique = false (for example `fit_kernel_latent_gllvm`)."))
    Sigma = Matrix{Float64}(fit.trait_covariances[k])
    (size(Sigma, 1) == size(Sigma, 2) && !isempty(Sigma)) || throw(ArgumentError(
        "shared trait covariance for source `$(name)` must be a non-empty square matrix."))
    all(isfinite, Sigma) || throw(ArgumentError(
        "shared trait covariance for source `$(name)` contains non-finite entries."))
    return Sigma
end

# Resolve trait selectors (positional integers, or names looked up in `trait_names`)
# to row indices of the p x p shared covariance. Returns (indices, labels).
function _cross_lineage_traits(x, arg::AbstractString, p::Integer, trait_names)
    (x isa AbstractVector && !isempty(x)) ||
        throw(ArgumentError("`$arg` must be a non-empty vector of trait names or indices."))
    allunique(x) || throw(ArgumentError("`$arg` must not contain duplicate traits."))
    if all(t -> t isa Integer && !(t isa Bool), x)
        all(t -> 1 <= t <= p, x) ||
            throw(ArgumentError("`$arg` indices must lie in 1:$p (the traits, rows of Y)."))
        return collect(Int, x), collect(Int, x)
    end
    all(t -> t isa AbstractString || t isa Symbol, x) ||
        throw(ArgumentError("`$arg` must be all integers or all trait names."))
    trait_names === nothing && throw(ArgumentError(
        "`$arg` gives trait names; pass `trait_names` (the names of the rows of Y, in order)."))
    (trait_names isa AbstractVector || trait_names isa Tuple) || throw(ArgumentError(
        "`trait_names` must be a vector or tuple of trait names in row order."))
    length(trait_names) == p ||
        throw(ArgumentError("`trait_names` must have length $p (one per row of Y)."))
    all(t -> t isa AbstractString || t isa Symbol, trait_names) || throw(ArgumentError(
        "`trait_names` must contain only strings or symbols."))
    names = [string(t) for t in trait_names]
    labels = [string(t) for t in x]
    all(!isempty, names) || throw(ArgumentError(
        "`trait_names` must not contain empty names."))
    allunique(names) || throw(ArgumentError(
        "`trait_names` must not contain duplicate trait names."))
    all(!isempty, labels) || throw(ArgumentError(
        "`$arg` must not contain empty trait names."))
    allunique(labels) || throw(ArgumentError(
        "`$arg` must not contain duplicate traits."))
    idx = [findfirst(==(t), names) for t in labels]
    missing_names = labels[idx .=== nothing]
    isempty(missing_names) || throw(ArgumentError(
        "`$arg` not found: $(join(missing_names, ", ")). Available traits: $(join(names, ", "))."))
    return Int.(idx), labels
end

function _cross_lineage_scale(scale)
    s = scale isa AbstractString ? Symbol(scale) : scale
    s === :shape && return nothing
    s === :effect && throw(ArgumentError(
        "scale = :effect needs the fixed cross-lineage rho recorded on the fitted tier; " *
        "a GaussianSourcesFit does not record rho (make_cross_kernel returns a plain matrix). " *
        "Use scale = :shape and multiply by your rho."))
    throw(ArgumentError("`scale` must be :shape (:effect is not available here)."))
end

"""
    extract_Gamma(fit::GaussianSourcesFit; level, row_traits, col_traits,
                  trait_names = nothing, scale = :shape) -> Matrix{Float64}

Cross-lineage block `Gamma_shape = Lambda_row Lambda_colᵀ` of a fitted kernel tier,
the counterpart of `gllvmTMB::extract_Gamma(fit, level, row_traits, col_traits)`.

`level` names the source (for example `:cross` in
`fit_kernel_latent_gllvm(Y, K, groups, d; name = :cross)`, R's `kernel_latent(...,
name = "cross")`). The source's shared trait covariance `Lambda Lambdaᵀ` (R's
`extract_Sigma(fit, level, part = "shared")`) is sliced to rows `row_traits` and
columns `col_traits`, in the order given; either set may contain any trait. Traits
are positional indices into the rows of `Y`, or names when `trait_names` (the names
of the rows of `Y`, in order) is given. Duplicates and unknown traits are errors.
Name lookup treats symbols and strings with the same spelling as the same name;
`trait_names` must therefore be non-empty and unique after normalization.

The source must be a latent tier with `unique = false` (or the full-rank tier that
`fit_kernel_latent_gllvm` builds when `d` equals the number of traits). `scale` must be
`:shape`; R's `scale = "effect"` multiplies by the `rho` it records on the fitted kernel,
which a `GaussianSourcesFit` does not record, so `:effect` raises an `ArgumentError`.
Point estimates only: no intervals.

```julia
fit = fit_kernel_latent_gllvm(Y, K, groups, 3; name = :cross)
Gamma = extract_Gamma(fit; level = :cross, row_traits = ["h_size", "h_defence"],
                      col_traits = ["p_size", "p_attack"],
                      trait_names = ["h_size", "h_defence", "p_size", "p_attack"])
```
"""
function extract_Gamma(fit::GaussianSourcesFit; level, row_traits, col_traits,
                       trait_names = nothing, scale = :shape)
    _cross_lineage_scale(scale)
    Sigma = _sources_shared_covariance(fit, level)
    p = size(Sigma, 1)
    ri, _ = _cross_lineage_traits(row_traits, "row_traits", p, trait_names)
    ci, _ = _cross_lineage_traits(col_traits, "col_traits", p, trait_names)
    return Sigma[ri, ci]
end

"""
    predict_cross_covariance(fit::GaussianSourcesFit, K; level, row_levels,
        col_levels, row_traits, col_traits, trait_names = nothing)
        -> NamedTuple of vectors

Pair-level cross-lineage covariance for a kernel-tier [`GaussianSourcesFit`](@ref).
This is the `gllvmTMB::predict_cross_covariance` counterpart on a
`kernel_latent` fit: `gamma_shape` is [`extract_Gamma`](@ref) at
`scale = :shape` for `level` (`Λ_row Λ_colᵀ`), and each row of the table is

    covariance = K[row_level, col_level] * gamma_shape.

`row_levels` and `col_levels` are 1-based indices into the supplied kernel `K`.
The nesting matches the [`GllvmFit`](@ref) method (`row_levels` slowest,
`col_traits` fastest). Stacking those entries with species outer and traits
inner equals `kron(K[row_levels, col_levels], Γ)`. `row_trait` and `col_trait`
are positional trait indices into the rows of `Y`, in the order given, including
when the selectors are names. The table fields match the `GllvmFit` method.
`gamma_shape` stays on the shape scale; a kernel from [`make_cross_kernel`](@ref)
already carries its fixed `rho` inside `K`.

Throws `ArgumentError` for a missing or unknown `level`, trait selectors
rejected by [`extract_Gamma`](@ref), level indices outside `K`, or selected
kernel entries or covariance products that are not finite real numbers.
"""
function predict_cross_covariance(fit::GaussianSourcesFit, K::AbstractMatrix;
                                  level = nothing,
                                  row_levels::AbstractVector{<:Integer},
                                  col_levels::AbstractVector{<:Integer},
                                  row_traits = nothing,
                                  col_traits = nothing,
                                  trait_names = nothing)
    level === nothing && throw(ArgumentError(
        "`level` must name the kernel tier whose shared trait covariance supplies Γ " *
        "(for example :cross)."))
    row_traits === nothing && throw(ArgumentError(
        "`row_traits` must be a non-empty vector of trait names or indices."))
    col_traits === nothing && throw(ArgumentError(
        "`col_traits` must be a non-empty vector of trait names or indices."))
    nK1, nK2 = size(K)
    _cross_levels(row_levels, "row_levels", nK1)
    _cross_levels(col_levels, "col_levels", nK2)

    Sigma = _sources_shared_covariance(fit, level)
    p = size(Sigma, 1)
    ri, _ = _cross_lineage_traits(row_traits, "row_traits", p, trait_names)
    ci, _ = _cross_lineage_traits(col_traits, "col_traits", p, trait_names)
    Γ = Sigma[ri, ci]

    n = length(row_levels) * length(col_levels) * length(ri) * length(ci)
    row_level = Vector{Int}(undef, n)
    col_level = Vector{Int}(undef, n)
    row_trait = Vector{Int}(undef, n)
    col_trait = Vector{Int}(undef, n)
    kernel_value = Vector{Float64}(undef, n)
    gamma_shape = Vector{Float64}(undef, n)
    covariance = Vector{Float64}(undef, n)

    idx = 0
    for rl in row_levels, cl in col_levels
        kv = _cross_kernel_value(K[rl, cl], rl, cl)
        for (ti, rt) in enumerate(ri), (tj, ct) in enumerate(ci)
            idx += 1
            gs = Γ[ti, tj]
            value = kv * gs
            isfinite(value) || throw(ArgumentError(
                "cross covariance is non-finite at kernel entry ($rl, $cl) " *
                "and trait pair ($rt, $ct)."))
            row_level[idx] = rl
            col_level[idx] = cl
            row_trait[idx] = rt
            col_trait[idx] = ct
            kernel_value[idx] = kv
            gamma_shape[idx] = gs
            covariance[idx] = value
        end
    end

    return (row_level = row_level, col_level = col_level,
            row_trait = row_trait, col_trait = col_trait,
            kernel_value = kernel_value, gamma_shape = gamma_shape,
            covariance = covariance)
end

function _cross_kernel_value(value, rl, cl)
    value isa Real || throw(ArgumentError(
        "K[$rl, $cl] must be a finite real kernel value."))
    kv = Float64(value)
    isfinite(kv) || throw(ArgumentError(
        "K[$rl, $cl] must be a finite real kernel value."))
    return kv
end

function _cross_levels(x, arg::AbstractString, n::Integer)
    (x isa AbstractVector && !isempty(x) && all(t -> t isa Integer && !(t isa Bool), x)) ||
        throw(ArgumentError("`$arg` must be a non-empty vector of integer indices into K."))
    all(t -> 1 <= t <= n, x) ||
        throw(ArgumentError("`$arg` must index 1:$n (the corresponding side of K)."))
    return nothing
end

"""
    extract_cross_correlations(fit::GaussianSourcesFit; level, traits_i, traits_j,
        trait_names = nothing) -> Matrix

Positional submatrix `R[traits_i, traits_j]` of the implied trait correlation at
the named kernel/source tier (`level`), with `R = cov2cor(Σ)` and `Σ` the fitted
shared trait covariance of that tier (matches `gllvmTMB::extract_Sigma(...,
part = "total", link_residual = "none")` correlation matrix on a `kernel_latent` tier, which equals
the shared block for `unique = FALSE`). This is the cross-lineage counterpart of
[`extract_cross_correlations(::GllvmFit)`](@ref); R's namesake
`extract_cross_correlations()` instead targets multinomial nominal-vs-partner
multiple-R on the unit tier only.

Traits are positional indices into the rows of `Y`, or names when `trait_names`
is supplied (same rules as [`extract_Gamma`](@ref)). Each selected trait must
have strictly positive shared variance for its correlation to be defined.
"""
function extract_cross_correlations(fit::GaussianSourcesFit; level,
                                    traits_i::AbstractVector,
                                    traits_j::AbstractVector,
                                    trait_names = nothing)
    Sigma = _sources_shared_covariance(fit, level)
    p = size(Sigma, 1)
    ri, _ = _cross_lineage_traits(traits_i, "traits_i", p, trait_names)
    ci, _ = _cross_lineage_traits(traits_j, "traits_j", p, trait_names)
    # An unrelated zero-loading trait must not invalidate the requested block.
    selected = union(ri, ci)
    for i in selected
        Sigma[i, i] > 0 || throw(ArgumentError(
            "trait $i at level `$(level)` must have positive shared variance " *
            "to compute a correlation; got $(Sigma[i, i])."))
    end
    R = _cov2cor(Sigma[selected, selected])
    positions = Dict(t => i for (i, t) in enumerate(selected))
    result = R[[positions[t] for t in ri], [positions[t] for t in ci]]
    all(isfinite, result) || throw(ArgumentError(
        "cross-lineage correlations at level `$(level)` contain non-finite entries."))
    return result
end

# gllvmTMB's .matrix_inv_sqrt: symmetric generalised inverse square root with a
# tolerance relative to max(max |eigenvalue|, 1).
function _matrix_inv_sqrt_rel(x::AbstractMatrix, tol::Real, arg::AbstractString)
    (!(tol isa Bool) && isfinite(tol) && tol > 0) || throw(ArgumentError(
        "`tol` must be one positive finite number."))
    (size(x, 1) == size(x, 2) && !isempty(x)) || throw(ArgumentError(
        "the shared covariance block for `$arg` must be a non-empty square matrix."))
    all(v -> v isa Real && isfinite(v), x) || throw(ArgumentError(
        "the shared covariance block for `$arg` must contain only finite real entries."))
    # Halve before adding to avoid overflow when finite entries are near floatmax.
    xs = Symmetric(x ./ 2 .+ transpose(x) ./ 2)
    all(isfinite, xs) || throw(ArgumentError(
        "the symmetrized shared covariance block for `$arg` is non-finite."))
    eg = eigen(xs)
    all(isfinite, eg.values) || throw(ArgumentError(
        "the shared covariance block for `$arg` has non-finite eigenvalues."))
    sc = max(maximum(abs, eg.values), 1.0)
    minimum(eg.values) < -tol * sc && throw(ArgumentError(
        "cannot standardise the cross-lineage block: the shared covariance block for " *
        "`$arg` is not positive semidefinite."))
    keep = eg.values .> tol * sc
    any(keep) || throw(ArgumentError(
        "cannot standardise the cross-lineage block: the shared covariance block for " *
        "`$arg` is numerically zero."))
    vals = [k ? 1 / sqrt(max(v, 0.0)) : 0.0 for (v, k) in zip(eg.values, keep)]
    return eg.vectors * Diagonal(vals) * transpose(eg.vectors)
end

function _coevolution_axes(M, labels, modules, component, side)
    nt, nm = length(labels), length(modules)
    # `module` is a Julia keyword, so the NamedTuple is built from its field names.
    return NamedTuple{(:component, :side, :module, :trait, :loading)}((
        fill(component, nt * nm), fill(side, nt * nm), repeat(modules; inner = nt),
        repeat(labels, nm), vec(M[:, 1:nm])))
end

"""
    extract_coevolution_modules(fit::GaussianSourcesFit; level, row_traits, col_traits,
        trait_names = nothing, scale = :shape, n_modules = nothing,
        tol = sqrt(eps(Float64))) -> NamedTuple

Coupled trait axes of a fitted kernel tier, the counterpart of
`gllvmTMB::extract_coevolution_modules(fit, level, row_traits, col_traits)`.

From the source's shared trait covariance `Sigma` (as in [`extract_Gamma`](@ref)),
`R = Sigma_row^(-1/2) Gamma Sigma_col^(-1/2)` with `Sigma_row = Sigma[row_traits,
row_traits]`, `Sigma_col = Sigma[col_traits, col_traits]` and `Gamma = Sigma[row_traits,
col_traits]`, followed by the singular-value decomposition `R = U Diagonal(d) Vᵀ`. The
inverse square roots keep eigenvalues above `tol * max(max |eigenvalue|, 1)` (R's rule)
and throw on a block that is not positive semidefinite or is numerically zero.

Returns `(R, modules, row_axes, col_axes, level, scale, row_traits, col_traits)`, in R's
layout: `modules` has columns `component` (the level name), `module` (`"module_1"`, ...),
`singular_value` and `squared_share` (`d_k^2 / sum(d^2)` over all axes); `row_axes` and
`col_axes` are long tables `(component, side, module, trait, loading)` with the trait
varying fastest, from `U` and `V`. `n_modules` keeps only the first axes. The sign of
each pair of axes (`U[:, k]`, `V[:, k]`) is not identified, as in R. Traits are given as
in [`extract_Gamma`](@ref); `scale` must be `:shape`.
"""
function extract_coevolution_modules(fit::GaussianSourcesFit; level, row_traits, col_traits,
                                     trait_names = nothing, scale = :shape,
                                     n_modules = nothing, tol::Real = sqrt(eps(Float64)))
    _cross_lineage_scale(scale)
    if n_modules !== nothing
        (n_modules isa Integer && !(n_modules isa Bool) && n_modules >= 1) ||
            throw(ArgumentError("`n_modules` must be a positive integer."))
    end
    (!(tol isa Bool) && isfinite(tol) && tol > 0) || throw(ArgumentError(
        "`tol` must be one positive number."))
    Sigma = _sources_shared_covariance(fit, level)
    p = size(Sigma, 1)
    ri, rl = _cross_lineage_traits(row_traits, "row_traits", p, trait_names)
    ci, cl = _cross_lineage_traits(col_traits, "col_traits", p, trait_names)
    R = _matrix_inv_sqrt_rel(Sigma[ri, ri], tol, "row_traits") * Sigma[ri, ci] *
        _matrix_inv_sqrt_rel(Sigma[ci, ci], tol, "col_traits")
    all(isfinite, R) || throw(ArgumentError(
        "cannot standardise the cross-lineage block: non-finite entries at level `$(level)`."))
    F = svd(R)
    all(isfinite, F.S) || throw(ArgumentError(
        "cross-lineage singular values at level `$(level)` are non-finite."))
    n_axis = n_modules === nothing ? length(F.S) : min(length(F.S), n_modules)
    component = string(level)
    modnames = ["module_$k" for k in 1:n_axis]
    sv = F.S[1:n_axis]
    # Normalize before squaring so a nonzero but tiny block still has defined shares.
    largest = maximum(F.S)
    share = if largest > 0
        scaled = F.S ./ largest
        scaled[1:n_axis] .^ 2 ./ sum(abs2, scaled)
    else
        fill(NaN, n_axis)
    end
    modules = NamedTuple{(:component, :module, :singular_value, :squared_share)}((
        fill(component, n_axis), modnames, sv, share))
    return (R = Matrix(R), modules = modules,
            row_axes = _coevolution_axes(F.U, rl, modnames, component, "row"),
            col_axes = _coevolution_axes(F.V, cl, modnames, component, "column"),
            level = component, scale = :shape, row_traits = rl, col_traits = cl)
end
