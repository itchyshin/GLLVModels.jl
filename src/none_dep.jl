# none × dep — Gaussian matrix fitter (K = p full-rank packed Λ).
#
# Twin estimand (Identity 2026-08-18; pin b8a1891a / e1922dbf L1721):
# standalone unstructured T×T Σ, PSD via Cholesky Σ = L Lᵀ, T(T+1)/2 free
# parameters. Same estimand as standalone latent(..., d = T).
#
# Reuses existing packing: rr_theta_len(p, p) = p(p+1)/2 and pack_lambda /
# unpack_lambda as L. This file does **not** add @formula dep() sugar
# (formula.jl v1 rejects FunctionTerm / `(… | g)`). Combo fail-loud waits
# for a later FunctionTerm slice. No phylo_dep / animal / spatial / kernel.

"""
    fit_dep_gllvm(Y; family = Normal(), kwargs...)

Standalone unstructured trait covariance (**none × dep**). Rank is forced
to `K = p`: full-rank packed-triangular ``Λ`` with
[`rr_theta_len`](@ref)`(p, p) = p(p + 1)/2` free parameters and Cholesky
``Σ = L Lᵀ``. Same estimand as [`fit_gaussian_gllvm`](@ref)`(Y; K = p)`
and twin `latent(0 + trait | g, d = T, unique = FALSE)`.

Supply traits in rows and sites in columns. The Gaussian matrix fitter
accepts `Normal()`, `:gaussian` or `"gaussian"`. The identity link and
observed Hessian also accept symbol or string names. Gaussian options
such as `mask`, `offset` and `iterations` pass through to [`fit_gaussian_gllvm`](@ref).
If supplied, `λ_init` must be a `p × p` matrix with a finite lower triangle and
`σ_eps_init` must be finite and positive.

`@formula` `dep()` syntax is not
currently available (v1 rejects `FunctionTerm` and random-effect terms `(… | g)`).

!!! warning "σ_eps is not separately identified on this path"
    Because `K = p`, `ΛΛᵀ` is already full rank, so the likelihood pins only
    the TOTAL covariance `Σ_total = ΛΛᵀ + σ²I` — not the split between them.
    Measured 2026-08-28 (seed 4747, p=4, n=200): a fit reporting
    `σ_eps = 0.9875` has an exactly-equivalent parameterisation
    `(Λ = cholesky(Σ_total).L, σ_eps = 0)` matching `Σ_total` to `4.4e-16`.
    Interpret the returned `σ_eps` as one point on a flat ridge, and read
    `Σ_total` as the estimand.
`K` / `num_lv`, W-tier (`K_W`), `has_diag`, and phylogenetic kwargs
(`K_phy`, `has_phy_unique`, `Σ_phy`) are fail-loud — they are not knobs
on this path.

```julia
fit = fit_dep_gllvm(Y; family = Normal())
# equivalent latent(d = T) path:
fit2 = fit_gaussian_gllvm(Y; K = size(Y, 1))
```
"""
function fit_dep_gllvm(Y::AbstractMatrix; family = Normal(),
                      K = nothing, num_lv = nothing,
                      K_W = 0,
                      has_diag = false,
                      K_phy = 0,
                      has_phy_unique = false,
                      Σ_phy = nothing,
                      link = nothing, hessian = :observed,
                      kwargs...)
    p, n = size(Y)
    (family isa Normal || family === :gaussian ||
        (family isa AbstractString && family == "gaussian")) || throw(ArgumentError(
        "fit_dep_gllvm: family must be Normal(), :gaussian or \"gaussian\"."))
    if link === :identity || (link isa AbstractString && link == "identity")
        link = IdentityLink()
    end
    if hessian isa AbstractString && hessian == "observed"
        hessian = :observed
    end
    p > 0 && n > 0 || throw(ArgumentError(
        "fit_dep_gllvm: Y needs at least one trait and one site, got size $(size(Y))."))
    for key in (:d, :rank, :unique, :latent, :indep, :group, :groups)
        haskey(kwargs, key) && throw(ArgumentError(
            "fit_dep_gllvm: $key is unsupported. Each column is one unit and rank is fixed at p = $p."))
    end
    K === nothing || throw(ArgumentError(
        "fit_dep_gllvm: K is not a knob; none × dep forces K = p = $p " *
        "(full-rank packed Λ). Do not pass K."))
    num_lv === nothing || throw(ArgumentError(
        "fit_dep_gllvm: num_lv is not a knob; none × dep forces K = p = $p. " *
        "Do not pass num_lv."))
    (K_W isa Integer && K_W == 0) || throw(ArgumentError(
        "fit_dep_gllvm: W-tier is out of scope for none × dep " *
        "(unstructured trait covariance; got K_W=$K_W)."))
    has_diag === false || throw(ArgumentError(
        "fit_dep_gllvm: has_diag is out of scope for none × dep " *
        "(expected has_diag=false)."))
    (K_phy isa Integer && K_phy == 0 && has_phy_unique === false && Σ_phy === nothing) || throw(ArgumentError(
        "fit_dep_gllvm: phylogenetic kwargs are out of scope " *
        "(phylo_dep is a later slice). Got K_phy=$K_phy, " *
        "has_phy_unique=$has_phy_unique, " *
        "Σ_phy=$(Σ_phy === nothing ? "nothing" : "set")."))
    # pack_lambda infers rank from its input. Check the shape before packing
    # so a different shape with the same packed length cannot change the start.
    Λ = get(kwargs, :λ_init, nothing)
    if Λ !== nothing
        (Λ isa AbstractMatrix && size(Λ) == (p, p) &&
            # only the lower triangle is read
            all(Λ[i, k] isa Real && isfinite(Λ[i, k]) for k in 1:p for i in k:p)) || throw(ArgumentError(
            "fit_dep_gllvm: λ_init must be a $p × $p matrix with a finite real lower triangle."))
    end
    σ = get(kwargs, :σ_eps_init, 1.0)
    (σ isa Real && isfinite(σ) && σ > 0) || throw(ArgumentError(
        "fit_dep_gllvm: σ_eps_init must be finite and positive."))
    return fit_gaussian_gllvm(Y; K = p, link = link, hessian = hessian, kwargs...)
end
