# kernel × latent — Gaussian matrix fitter (rank-d Λ on fixed dense K).
#
# Twin estimand (Identity 2026-09-14; pin gllvmTMB kernel_latent roxygen b4d5fee6):
# low-rank cross-trait loadings on a user-supplied between-unit matrix K,
# phylo-equivalent to phylo_latent(..., vcv = K, d = d) on the twin dense path
# (Design 65 C1). Reuses fit_gaussian_sources / SourceCovariance mode :latent.
# No @formula kernel_latent() sugar (formula recognizer exists separately).

"""
    fit_kernel_latent_gllvm(Y, K; groups, d = 1, kwargs...)
    fit_kernel_latent_gllvm(Y, K, groups; d, kwargs...)
    fit_kernel_latent_gllvm(Y, K, groups, d; name = :kernel, unique = false, kwargs...)

Standalone **kernel × latent** Gaussian fit: rank-`d` trait loadings (`mode = :latent`,
`rank = d`) on a fixed dense between-unit covariance matrix `K`, with units projected
via one-based `groups` indices into the rows/columns of `K`.

Same estimand class as twin `kernel_latent(unit, K = K, d = d, name = "…")` /
`phylo_latent(0 + trait | unit, vcv = K, d = d)` on the dense supplied-kernel route.
When `d == p` this is the same estimand as kernel × dep (full-rank loadings on
`K`; twin `kernel_latent(..., d = T)`).

`unique = false` (default) is loadings-only on the kernel block. `unique = true`
(twin folded `kernel_latent(..., unique = TRUE)` with diag(psi)) is not yet
available and raises an error.

This is a **Gaussian matrix** fitter via [`fit_gaussian_sources`](@ref). It does
**not** estimate `K`, apply `rho` attenuation, or parse long-format grouping
columns. `@formula` `kernel_latent()` syntax is not currently available.

`Y` is traits × units (`size(Y, 1) == p`, `size(Y, 2) == length(groups)`). `K` must
be square PD; `groups[i]` maps unit `i` to a row of `K`. Require `1 ≤ d ≤ p`.

With keyword `groups`, the rank defaults to one as in R. Positional `groups`
requires an explicit rank. Use `num_lv` as a Julia keyword alias for `d` only
when no other rank is supplied. The optional `family` and `link` labels accept
`"gaussian"` and `"identity"` (or equivalent symbols). Offsets and non-default
`rho` are unsupported. Unlike R's positive-semidefinite kernel route, this
fitter requires positive definiteness and adds no jitter.

```julia
p, n = 3, 12
Y = randn(p, n)
groups = repeat(1:4; inner = 3)
L = randn(4, 4); K = L * L' + 0.5I
fit = fit_kernel_latent_gllvm(Y, K, groups, 1; name = :known)
```
"""
function fit_kernel_latent_gllvm(Y, K, groups, d;
                                 name = :kernel, unique = false, rho = 1,
                                 family = :gaussian, link = :identity, kwargs...)
    Y isa AbstractMatrix{<:Union{Missing,Real}} || throw(ArgumentError(
        "fit_kernel_latent_gllvm: Y must be a real traits × units matrix"))
    K isa AbstractMatrix{<:Real} || throw(ArgumentError(
        "fit_kernel_latent_gllvm: K must be a real numeric matrix without missing values"))
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError(
        "fit_kernel_latent_gllvm: Y must contain at least one trait and two units"))
    m = size(K, 1)
    m > 0 && m == size(K, 2) || throw(ArgumentError(
        "fit_kernel_latent_gllvm: K must be nonempty and square; got $(size(K))"))
    all(isfinite, K) || throw(ArgumentError(
        "fit_kernel_latent_gllvm: K must contain only finite values"))
    if groups isa Union{Number,AbstractString} || !applicable(length, groups) ||
            !applicable(iterate, groups)
        throw(ArgumentError(
            "fit_kernel_latent_gllvm: groups must be a collection of one-based indices"))
    end
    length(groups) == n || throw(ArgumentError(
        "fit_kernel_latent_gllvm: length(groups) must equal n = $n; got $(length(groups))"))
    ids = collect(groups)
    all(g -> g isa Integer && !(g isa Bool) && 1 <= g <= m, ids) ||
        throw(ArgumentError(
            "fit_kernel_latent_gllvm: groups must be one-based indices in 1:$m"))
    any(k -> haskey(kwargs, k), (:d, :num_lv)) && throw(ArgumentError(
        "fit_kernel_latent_gllvm: supply rank only once, as d or num_lv"))
    d isa Real && !(d isa Bool) && isfinite(d) && isinteger(d) && 1 <= d <= p ||
        throw(ArgumentError(
            "fit_kernel_latent_gllvm: d must be a positive integer with 1 ≤ d ≤ p = $p; got d = $d"))
    name isa Union{Symbol,AbstractString} || throw(ArgumentError(
        "fit_kernel_latent_gllvm: name must be a symbol or string"))
    sym_name = name isa Symbol ? name : Symbol(name)
    unique isa Bool || throw(ArgumentError(
        "fit_kernel_latent_gllvm: unique must be true or false"))
    unique && throw(ArgumentError(
        "fit_kernel_latent_gllvm: unique = true (kernel × latent with diag(psi) " *
        "on the kernel tier) is not available; use unique = false."))
    if !(rho isa Real && !(rho isa Bool) && rho == 1)
        throw(ArgumentError(
            "fit_kernel_latent_gllvm: rho attenuation is not available; omit rho or pass 1."))
    end
    family isa Union{Symbol,AbstractString} && lowercase(string(family)) == "gaussian" ||
        throw(ArgumentError("fit_kernel_latent_gllvm: family must be :gaussian"))
    link isa Union{Symbol,AbstractString} && lowercase(string(link)) == "identity" ||
        throw(ArgumentError("fit_kernel_latent_gllvm: link must be :identity"))
    for sym in (:K, :groups, :offset, :K_W, :has_diag, :K_phy, :has_phy_unique, :Σ_phy, :sources,
                :common, :rank)
        if haskey(kwargs, sym)
            throw(ArgumentError(
                "fit_kernel_latent_gllvm: `$sym` is not a knob on kernel × latent."))
        end
    end
    source = if d == p
        SourceCovariance(K; groups = ids, name = sym_name, mode = :dep)
    else
        SourceCovariance(K; groups = ids, name = sym_name, mode = :latent, rank = Int(d),
            unique = false)
    end
    return fit_gaussian_sources(Y; sources = [source], kwargs...)
end

function fit_kernel_latent_gllvm(Y, K, groups; d = nothing, num_lv = nothing, kwargs...)
    if d === nothing && num_lv === nothing
        throw(ArgumentError(
            "fit_kernel_latent_gllvm: pass latent rank `d` as the fourth argument or keyword d or num_lv."))
    end
    d !== nothing && num_lv !== nothing && throw(ArgumentError(
        "fit_kernel_latent_gllvm: supply rank only once, as d or num_lv"))
    return fit_kernel_latent_gllvm(Y, K, groups, something(d, num_lv); kwargs...)
end

function fit_kernel_latent_gllvm(Y, K; groups = nothing, kwargs...)
    groups === nothing && throw(ArgumentError(
        "fit_kernel_latent_gllvm: pass unit-to-source `groups`; grouping cannot be inferred from Y."))
    if haskey(kwargs, :d) || haskey(kwargs, :num_lv)
        return fit_kernel_latent_gllvm(Y, K, groups; kwargs...)
    end
    return fit_kernel_latent_gllvm(Y, K, groups, 1; kwargs...)
end
