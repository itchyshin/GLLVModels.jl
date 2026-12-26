# kernel × dep — Gaussian matrix fitter (full-rank trait loadings on fixed dense K).
#
# Twin estimand (Identity 2026-09-14; pin gllvmTMB kernel_dep roxygen b4d5fee6):
# unstructured cross-trait covariance on a user-supplied between-unit matrix K,
# a true Kronecker model K_projected ⊗ Σ_trait (source_fit.jl: kron(S, B)). It matches R's
# phylo_dep(..., vcv = K) / animal_dep, NOT the Julia fit_phylo_dep_gllvm /
# fit_animal_dep_gllvm, which are Hadamard row models (#817, #823). Reuses fit_gaussian_sources / SourceCovariance mode :dep — not the J3 Σ_phy block.
# No @formula kernel_dep() sugar (formula recognizer exists separately).

"""
    fit_kernel_dep_gllvm(Y, K, groups; name = :kernel, rho = 1, kwargs...)
    fit_kernel_dep_gllvm(Y, K; groups, kwargs...)
    fit_kernel_dep_gllvm(Y; K, groups, kwargs...)

Standalone **kernel × dep** Gaussian fit: full-rank trait loadings (`mode = :dep`,
rank = p) on a fixed dense between-unit covariance matrix `K`, with units projected
via one-based `groups` indices into the rows/columns of `K`.

In this **Kronecker** model the kernel contribution to the covariance of
`vec(Y)` is `kron(K[groups, groups], Σ_trait)`, with traits varying fastest. It is
the same estimand class as twin `kernel_dep(unit, K = K, name = "…")` and as R's
`phylo_dep(0 + trait | unit, vcv = K)` / `animal_dep(0 + trait | id, A = A)` on the
dense supplied-kernel route. It is **not**
equivalent to [`fit_phylo_dep_gllvm`](@ref) or [`fit_animal_dep_gllvm`](@ref), which
are Hadamard row models `(Λ_phy Λ_phy') .* Σ`.

This is a **Gaussian matrix** fitter via [`fit_gaussian_sources`](@ref). It does
**not** estimate `K`, apply `rho` attenuation, or parse long-format grouping
columns. The matrix interface takes integer indices directly.

`Y` is traits × units (`size(Y, 2) == length(groups)`). `K` must be square PD;
`groups[i]` maps unit `i` to a row of `K` (integer in `1:size(K, 1)`).

Use a nonempty string or symbol for `name`. The optimizer accepts `"lbfgs"`
and `"bfgs"` as well as the symbols and objects accepted by
`fit_gaussian_sources`. For a known positive residual SD, pass either
`known_sigma_eps` or `sigma_eps_fixed`. Zero residual SD is unsupported.

Supply `K` only once. Rank is fixed by the trait count. The wrapper rejects
`num_lv`, `K_phy`, `Σ_phy`, `sources`, `common` and values of `rho` other than 1.

```julia
p, n = 3, 12
Y = randn(p, n)
groups = repeat(1:4; inner = 3)
L = randn(4, 4); K = L * L' + 0.5I
fit = fit_kernel_dep_gllvm(Y, K, groups; name = :known)
```
"""
function fit_kernel_dep_gllvm(Y::AbstractMatrix, K::AbstractMatrix, groups;
                              name = :kernel, rho = 1, optimizer = nothing,
                              known_sigma_eps = nothing, sigma_eps_fixed = nothing,
                              iterations = 500, g_tol = 1e-6, kwargs...)
    caller = "fit_kernel_dep_gllvm"
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError(
        "$caller: Y must contain at least one trait and two units"))
    m = size(K, 1)
    m > 0 && m == size(K, 2) || throw(ArgumentError(
        "$caller: K must be nonempty and square; got $(size(K))"))
    _refuse_na_response(caller, Y; nan = true)
    for (label, A) in (("Y", Y), ("K", K))
        all(x -> x isa Real && isfinite(x), A) ||
            throw(ArgumentError("$caller: $label must contain finite real values"))
    end
    # Narrow complete nullable matrices before dispatch to the real-valued engine.
    data = eltype(Y) <: Real ? Y : Matrix{Float64}(Y)
    kernel = eltype(K) <: Real ? K : Matrix{Float64}(K)

    applicable(iterate, groups) && !(groups isa Number) ||
        throw(ArgumentError("$caller: groups must be a collection of unit indices"))
    # Preserve linear iteration order for array inputs and bound unsized iterators.
    ids = collect(Iterators.take(groups, n + 1))
    length(ids) == n || throw(ArgumentError(
        "$caller: groups must have one index per unit (length $n)"))
    all(g -> g isa Integer && !(g isa Bool) && 1 <= g <= m, ids) ||
        throw(ArgumentError("$caller: groups must be one-based indices in 1:$m"))
    name isa Union{Symbol, AbstractString} && !isempty(strip(String(name))) ||
        throw(ArgumentError("$caller: name must be a nonempty string or symbol"))
    rho isa Real && !(rho isa Bool) && rho == 1 ||
        throw(ArgumentError("$caller: rho attenuation is not available; omit rho or pass 1."))

    for key in keys(kwargs)
        key in (:X, :coefficient_names, :start, :psi_sd_priors, :priors, :trait_names) ||
            throw(ArgumentError("$caller: unsupported keyword `$key` for full-rank kernel × dep"))
    end
    iterations isa Integer && !(iterations isa Bool) && 0 <= iterations <= typemax(Int) ||
        throw(ArgumentError("$caller: iterations must be a nonnegative integer in Int range"))
    g_tol isa Real && !(g_tol isa Bool) && 0 < Float64(g_tol) < Inf ||
        throw(ArgumentError("$caller: g_tol must be finite and positive in Float64"))
    if optimizer isa AbstractString
        method = lowercase(strip(optimizer))
        method in ("lbfgs", "bfgs") || throw(ArgumentError(
            "$caller: optimizer must be lbfgs or bfgs"))
        optimizer = Symbol(method)
    end
    if known_sigma_eps !== nothing
        sigma_eps_fixed === nothing || throw(ArgumentError(
            "$caller: supply only one of known_sigma_eps and sigma_eps_fixed"))
        known_sigma_eps isa Real && !(known_sigma_eps isa Bool) &&
            0 < Float64(known_sigma_eps) < Inf || throw(ArgumentError(
                "$caller: known_sigma_eps must be a finite positive residual SD"))
        sigma_eps_fixed = known_sigma_eps
    end
    sym_name = name isa Symbol ? name : Symbol(name)
    source = SourceCovariance(kernel; groups = ids, name = sym_name, mode = :dep)
    return fit_gaussian_sources(data; sources = [source], optimizer, iterations, g_tol,
                                sigma_eps_fixed, kwargs...)
end

function fit_kernel_dep_gllvm(Y::AbstractMatrix, K::AbstractMatrix; groups = nothing, kwargs...)
    groups === nothing && throw(ArgumentError(
        "fit_kernel_dep_gllvm: pass unit-to-source `groups` (length n = $(size(Y, 2))) " *
        "as the third argument or a keyword."))
    return fit_kernel_dep_gllvm(Y, K, groups; kwargs...)
end

function fit_kernel_dep_gllvm(Y::AbstractMatrix; K = nothing, kwargs...)
    K isa AbstractMatrix || throw(ArgumentError("fit_kernel_dep_gllvm: supply K as a matrix"))
    return fit_kernel_dep_gllvm(Y, K; kwargs...)
end
