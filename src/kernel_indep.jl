# kernel × indep — Gaussian matrix fitter (per-trait variances on fixed dense K).
#
# Twin estimand (Identity 2026-09-14; pin gllvmTMB kernel_indep roxygen b4d5fee6):
# marginal-only dense-kernel trait variances on a user-supplied between-unit matrix K,
# phylo-equivalent to phylo_indep(..., vcv = K) on the twin dense path (Design 65 C1).
# Reuses fit_gaussian_sources / SourceCovariance mode :indep — not the J3 Σ_phy block.
# No @formula kernel_indep() sugar (formula recognizer exists separately).

"""
    fit_kernel_indep_gllvm(Y, K, groups; name = :kernel, common = false, rho = 1, kwargs...)
    fit_kernel_indep_gllvm(Y, K; groups, kwargs...)

Standalone **kernel × indep** Gaussian fit: separate trait variances (`mode = :indep`)
on a fixed dense between-unit covariance matrix `K`, with units projected via
one-based `groups` indices into the rows/columns of `K`.

Same estimand class as twin `kernel_indep(unit, K = K, name = "…")` /
`phylo_indep(0 + trait | unit, vcv = K)` on the dense supplied-kernel route
(documentary keyword only on the R side). `common = true` ties trait variances
(twin `kernel_scalar()` / `kernel_indep(..., common = TRUE)` spelling).

This is a **Gaussian matrix** fitter via [`fit_gaussian_sources`](@ref). It does
**not** estimate `K`, apply `rho` attenuation, or parse long-format grouping
columns. `@formula` `kernel_indep()` syntax is not currently available.

`Y` is traits × units (`size(Y, 2) == length(groups)`). `K` must be square PD;
`groups[i]` maps unit `i` to a row of `K` (integer in `1:size(K, 1)`).

Supply `groups` once, positionally or by keyword. Use a nonempty string or
symbol for `name`. The independent model has no latent rank. Only numeric
`rho = 1` is supported. Remaining fitting options, including `X`, `start`,
`sigma_eps_fixed` and `optimizer`, go to [`fit_gaussian_sources`](@ref).

```julia
p, n = 3, 12
Y = randn(p, n)
groups = repeat(1:4; inner = 3)
L = randn(4, 4); K = L * L' + 0.5I
fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known)
```
"""
function fit_kernel_indep_gllvm(Y::AbstractMatrix, K::AbstractMatrix, groups;
                                name = :kernel,
                                common = false,
                                rho = 1,
                                kwargs...)
    p, n = size(Y)
    m = size(K, 1)
    size(K, 1) == size(K, 2) ||
        throw(ArgumentError(
            "fit_kernel_indep_gllvm: K must be square; got $(size(K))"))
    m > 0 || throw(ArgumentError("fit_kernel_indep_gllvm: K must be nonempty"))
    p > 0 && n >= 2 || throw(ArgumentError(
        "fit_kernel_indep_gllvm: Y needs at least one trait and two units"))
    haskey(kwargs, :groups) && throw(ArgumentError(
        "fit_kernel_indep_gllvm: supply groups only once"))
    applicable(iterate, groups) && Base.IteratorSize(typeof(groups)) isa Union{Base.HasLength, Base.HasShape} &&
        applicable(length, groups) || throw(ArgumentError(
            "fit_kernel_indep_gllvm: groups must be a finite collection of indices"))
    length(groups) == n || throw(ArgumentError(
        "fit_kernel_indep_gllvm: length(groups) must equal n = $n; got $(length(groups))"))
    ids = collect(groups)
    ids isa AbstractVector && all(g -> g isa Integer && !(g isa Bool) && 1 <= g <= m, ids) ||
        throw(ArgumentError(
            "fit_kernel_indep_gllvm: groups must be one-based indices in 1:$m in a vector"))
    name isa Union{Symbol, AbstractString} && !isempty(strip(String(name))) ||
        throw(ArgumentError("fit_kernel_indep_gllvm: name must be a nonempty string or symbol"))
    common isa Bool || throw(ArgumentError("fit_kernel_indep_gllvm: common must be Bool"))
    rho isa Real && !(rho isa Bool) && isone(rho) || throw(ArgumentError(
        "fit_kernel_indep_gllvm: rho attenuation is not available; omit rho or pass 1."))

    # Only forward options supported by the Gaussian source engine.
    for key in keys(kwargs)
        key in (:X, :coefficient_names, :start, :sigma_eps_fixed, :g_tol, :iterations,
                :optimizer, :psi_sd_priors, :priors, :trait_names) || throw(ArgumentError(
            "fit_kernel_indep_gllvm: `$key` is not a knob on kernel × indep."))
    end
    iterations = get(kwargs, :iterations, 500)
    iterations isa Integer && !(iterations isa Bool) && 0 <= iterations <= typemax(Int) ||
        throw(ArgumentError("fit_kernel_indep_gllvm: iterations must be a nonnegative integer"))
    tol = get(kwargs, :g_tol, 1e-6)
    tol isa Real && !(tol isa Bool) && 0 < Float64(tol) < Inf ||
        throw(ArgumentError("fit_kernel_indep_gllvm: g_tol must be finite and positive"))

    # Allow complete matrices with a missing-capable or heterogeneous element type.
    _refuse_na_response("fit_kernel_indep_gllvm", Y; nan = true)
    if !(eltype(Y) <: Real)
        all(x -> x isa Real, Y) || throw(ArgumentError("fit_kernel_indep_gllvm: Y must be real"))
        Y = Matrix{Float64}(Y)
    end
    if !(eltype(K) <: Real)
        all(x -> x isa Real, K) || throw(ArgumentError("fit_kernel_indep_gllvm: K must be real and complete"))
        K = Matrix{Float64}(K)
    end
    sym_name = name isa Symbol ? name : Symbol(name)
    source = SourceCovariance(K; groups = ids, name = sym_name, mode = :indep, common = common)
    return fit_gaussian_sources(Y; sources = [source], kwargs...)
end

function fit_kernel_indep_gllvm(Y::AbstractMatrix, K::AbstractMatrix; groups = nothing, kwargs...)
    groups === nothing || return fit_kernel_indep_gllvm(Y, K, groups; kwargs...)
    throw(ArgumentError(
        "fit_kernel_indep_gllvm: pass unit-to-source `groups` (length n = $(size(Y, 2))) " *
        "as the third argument or by keyword; kernel × indep does not infer grouping from Y alone."))
end
