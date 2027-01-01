# `reml = true` for the spatial fitters (issue #2172): the terms share a relatedness C(ρ) with one
# estimated number, searched by `_reml_profile` (gaussian_reml_profile.jl). The result is a
# `GaussianREMLTermsFit` with model `:spatial`.

# `terms` are `_REMLNamedTerm`s whose `level` and `W` have one entry per observed cell; those with
# `related` true use `relation`, and their levels are its levels. The mean design is `D`; the
# coefficients reported are `A` times those of `D`, and `offset` is added to the log-likelihood
# (both for a design that was orthogonalised). `extra(value, se, Σ, se_Σ)` makes the `relation`
# field from ρ, its standard error and the first term's covariance.
function _reml_relation_fit(caller::AbstractString, model::Symbol, y::Vector{Float64},
        D::Matrix{Float64}, A::Matrix{Float64}, offset::Float64, names::Vector{String},
        terms::Vector{_REMLNamedTerm}, related::AbstractVector{Bool}, relation::_REMLRelation,
        extra; fixed_sd::Union{Nothing, Float64} = nothing, shape, spread::Integer,
        algorithm::Symbol, iterations::Integer)
    iterations >= 1 || throw(ArgumentError("$caller: iterations must be at least 1."))
    size(D, 2) > 0 || throw(ArgumentError(
        "$caller: with no mean coefficients REML is the same as maximum likelihood; use reml = false."))
    n_levels = [length(unique(t.level)) for t in terms]
    for (t, L) in zip(terms, n_levels)
        L >= 2 || throw(ArgumentError(
            "$caller: the number of groups with observed cells in the term $(t.name) is $L. REML needs at least 2."))
    end
    engine = _REMLTerm[]
    on = Int[]
    parts = map(terms, related) do t, rel                  # the engine terms of each named term
        both = t.K > 0 && t.diag !== :none
        first_ = length(engine) + 1
        t.K > 0 && push!(engine, _REMLTerm(both ? "$(t.name): loadings" : "$(t.name)", t.level,
            t.W; K = t.K))
        t.diag === :none || push!(engine, _REMLTerm(both ? "$(t.name): per row" : "$(t.name)",
            t.level, t.W; shape = t.diag))
        rel && append!(on, first_:length(engine))
        first_:length(engine)
    end
    N = length(y)
    P = fixed_sd === nothing ? _REMLProfile(y, D, engine, on, relation; shape) :
        _REMLProfile(y, D, engine, on, relation; resid = zeros(Int, N), known = fill(fixed_sd^2, N),
            shape)
    _reml_profile_check(P)
    r = _reml_profile(P; spread, algorithm, iterations, max_steps = min(iterations, 100))
    st = _reml_state(r.theta, r.M)
    β = st === nothing ? fill(NaN, size(D, 2)) : A * st.β
    se = r.converged ? _reml_profile_se(r, P) : nothing
    V = se === nothing ? fill(NaN, length(β), length(β)) : A * se.cov_β * A'
    status = r.status === :edge ? :boundary : r.status
    ranges = _reml_ranges(engine)
    Λ, ψ², Σ, se_Σ = Matrix{Float64}[], Vector{Float64}[], Matrix{Float64}[], Matrix{Float64}[]
    boundary = String[]
    for (t, ks) in zip(terms, parts)
        m = size(t.W, 1)
        i = findfirst(==(first(ks)), on)
        c = i === nothing ? 1.0 : r.scale[i]
        # Both engine terms of a named term have the same levels and weights, so one scale.
        L = t.K > 0 ? unpack_lambda(r.theta[ranges[first(ks)]], m, t.K) ./ sqrt(c) : zeros(m, 0)
        L = L .* [L[k, k] < 0 ? -1.0 : 1.0 for k in 1:t.K]'              # a positive diagonal
        v = t.diag === :none ? Float64[] : (t.diag === :common ?
            fill(only(r.theta[ranges[last(ks)]])^2, m) : r.theta[ranges[last(ks)]] .^ 2) ./ c
        full = L * L' + Diagonal(isempty(v) ? zeros(m) : v)
        push!(Σ, Matrix(Symmetric(full)))
        push!(se_Σ, r.converged ? _reml_profile_total_se(r, P, ks) : fill(NaN, m, m))
        push!(ψ², v)
        push!(Λ, t.unstructured ? zeros(m, 0) : L)
        status === :boundary && append!(boundary, _reml_term_boundary(t, L, v))
    end
    if status === :boundary
        "residual" in r.edges && push!(boundary, "σ_eps")
        relation.name in r.edges && push!(boundary, relation.name)
        isempty(boundary) && append!(boundary, r.edges)
    end
    if status === :flat
        @warn "$caller: the data do not determine the $(relation.name): the restricted " *
            "likelihood is flat in it. The fit is reported with status = :flat. Do not use the " *
            "$(relation.name) or the covariances that go with it."
    elseif status === :boundary && relation.name in boundary
        @warn "$caller: the REML estimate is on a boundary: $(join(boundary, ", ")). The " *
            "$(relation.name) is at an end of its search, so its value there is that end and it " *
            "has no standard error; the other standard errors hold it there. The fit is " *
            "reported with status = :boundary and converged = false."
    else
        _reml_report(caller, status, boundary)
    end
    # ρ and its standard error on the search scale
    rho_se = se === nothing ? NaN : se.ρ
    rho = relation.name in r.edges ? (r.rho, NaN) : (r.rho, rho_se)
    sigma = fixed_sd !== nothing ? fixed_sd : exp(r.theta[end])
    return GaussianREMLTermsFit(model, β, names, Matrix(Symmetric((V .+ V') ./ 2)),
        [t.name for t in terms], [t.rows for t in terms], Λ, ψ², Σ, se_Σ, n_levels, sigma,
        fixed_sd !== nothing, offset - r.value, status, status === :interior, boundary,
        r.algorithm, r.fallback_used, r.iterations, length(β) + _reml_npar(r.M) + 1, N,
        Float64[], Symbol[], extra(rho..., Σ[1], se_Σ[1]))
end

_refuse_identity_link_reml(caller::AbstractString, link) = link isa IdentityLink ||
    throw(ArgumentError("$caller: reml = true needs the identity link; got $(nameof(typeof(link)))."))

# ---------------------------------------------------------------------------
# Spatial fields
# ---------------------------------------------------------------------------

# The spatial fitters: Y (traits × sites) with an intercept per trait, one named term `:spatial`
# with `K` loadings or a variance per trait (`diag`), one residual SD.
function _fit_spatial_reml(caller::AbstractString, Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; mask, α::Integer, K::Int = 0,
        diag::Symbol = :none, coefficient_names = nothing, algorithm::Symbol,
        iterations::Integer)
    p, M = size(Y)
    p >= 1 && M >= 2 || throw(ArgumentError(
        "$caller: fitting needs at least one trait and two sites"))
    size(locs, 1) == M && size(locs, 2) == 2 || throw(DimensionMismatch(
        "$caller: locs must be $M × 2, one row per site; got $(size(locs))"))
    Yf, seen = _reml_response(caller, Y, mask)
    cells = findall(vec(seen))
    trait = [(c - 1) % p + 1 for c in cells]
    site = [(c - 1) ÷ p + 1 for c in cells]
    W = zeros(p, length(cells))
    for (j, t) in enumerate(trait)
        W[t, j] = 1
    end
    D = _trait_mean_design(p, M)[cells, :]
    names = coefficient_names === nothing ?
        String.(_source_coefficient_names(nothing, p; default_trait_names = true)) :
        coefficient_names
    term = _REMLNamedTerm(:spatial, ["trait$t" for t in 1:p], site, W, K, diag, false)
    extra = function (ρ, se, Σ, se_Σ)
        κ = exp(ρ)
        if K > 0
            tau, se_tau = ones(p), fill(NaN, p)
        else
            tau = [Σ[t, t] > 0 ? 1 / sqrt(Σ[t, t]) : NaN for t in 1:p]
            se_tau = [tau[t] * se_Σ[t, t] / (2Σ[t, t]) for t in 1:p]
        end
        return (parameter = :kappa, value = κ, se = κ * se, tau = tau, se_tau = se_tau,
            alpha = Int(α))
    end
    return _reml_relation_fit(caller, :spatial, vec(Yf)[cells], D, Matrix(1.0I, p, p), 0.0, names,
        [term], [true], _reml_spde_relation(nodes, tris, locs; α), extra;
        shape = length(cells) == p * M ? (p, M) : nothing, spread = _REML_MODEL_SPREAD,
        algorithm, iterations)
end

# ---------------------------------------------------------------------------
# Readers of maximum likelihood fits that REML fits do not have
# ---------------------------------------------------------------------------

confint_spde_latent(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("confint_spde_latent", f)
predict_spatial(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("predict_spatial", f)
getLV(f::_GaussianREMLVarianceFit, args...; kwargs...) = _refuse_reml_reader("getLV", f)
coef_table(f::_GaussianREMLVarianceFit, ::AbstractMatrix, ::AbstractMatrix; kwargs...) =
    _refuse_reml_reader("coef_table", f)
