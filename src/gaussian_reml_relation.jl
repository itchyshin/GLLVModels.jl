# `reml = true` for the spatial and temporal fitters (issue #2172): the terms share a relatedness
# C(ρ) with one estimated number, searched by `_reml_profile` (gaussian_reml_profile.jl). The
# result is a `GaussianREMLTermsFit` with model `:spatial` or `:temporal`.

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
    # The search works on the residuals from a least-squares fit of the means, whose coefficients
    # are added back below: REML does not change, and large means cost no precision.
    b0 = D \ y
    e = y .- D * b0
    fixed_sd !== nothing || norm(e) > 1e-12 * norm(y) || throw(ArgumentError(
        "$caller: the means fit Y exactly, so there is no residual variance to estimate."))
    y = e
    P = fixed_sd === nothing ? _REMLProfile(y, D, engine, on, relation; shape) :
        _REMLProfile(y, D, engine, on, relation; resid = zeros(Int, N), known = fill(fixed_sd^2, N),
            shape)
    _reml_profile_check(P)
    r = _reml_profile(P; spread, algorithm, iterations, max_steps = min(iterations, 100))
    st = _reml_state(r.theta, r.M)
    β = st === nothing ? fill(NaN, size(D, 2)) : A * (st.β .+ b0)
    se = r.converged ? _reml_profile_se(r, P) : nothing
    V = se === nothing ? fill(NaN, length(β), length(β)) : A * se.cov_β * A'
    status = r.status === :edge ? :boundary : r.status
    sign_only = status === :flat && "sign of $(relation.name)" in r.edges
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
        (status === :boundary || sign_only) && append!(boundary, _reml_term_boundary(t, L, v))
    end
    if status === :boundary
        "residual" in r.edges && push!(boundary, "σ_eps")
        relation.name in r.edges && push!(boundary, relation.name)
        isempty(boundary) && append!(boundary, r.edges)
    end
    sign_only && "residual" in r.edges && push!(boundary, "σ_eps")
    sign_only && push!(boundary, "sign of $(relation.name)")
    if sign_only
        @warn "$caller: the data determine the size of the $(relation.name) correlation but not " *
            "its sign: φ and -φ, with the signs of some covariances between traits changed, fit " *
            "equally well. The fit with φ ≥ 0 is reported, with status = :flat and no standard errors."
    elseif status === :flat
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
    status === :interior && _reml_warn_open(caller, relation, r)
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

# An interior maximum can still have no limit on one side: warn where the restricted likelihood at
# an end of the search is within 0.5 of the best, the drop that gives one standard error. The lower
# end of an AR1 search that starts above zero is φ = 0, which is not a limit of that kind.
function _reml_warn_open(caller::AbstractString, relation::_REMLRelation, r)
    sides = relation.name == "range" ? ("long ranges (κ near 0)", "short ranges (large κ)") :
        relation.name == "AR1" ? ("correlations near -1", "correlations near 1") :
        ("rates near 0", "large rates")
    ends = [(relation.lower, sides[1]), (relation.upper, sides[2])]
    relation.name == "AR1" && relation.lower > 0 && popfirst!(ends)
    open_ = [side for (ρ, side) in ends if
        minimum((f for (x, f) in r.points if x == ρ); init = Inf) - r.value < 0.5]
    isempty(open_) && return nothing
    @warn "$caller: the data set no limit to the $(relation.name) towards " *
        "$(join(open_, " or towards ")): the restricted likelihood there is within 0.5 of its " *
        "maximum. Do not trust the standard error of the $(relation.name)."
    return nothing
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
    mask === nothing || eltype(mask) <: Bool || throw(ArgumentError(
        "$caller: mask must hold true and false; its entries are $(eltype(mask))."))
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
# Time series
# ---------------------------------------------------------------------------

# `fit_temporal_gllvm(...; reml = true)`. Level i of the relation is occasion i of the pair table.
function _fit_temporal_reml(long_data; formula, temporal::TemporalTerm, trait::Symbol,
        structure, unit, unit_obs, algorithm::Symbol, iterations::Integer)
    caller = "fit_temporal_gllvm"
    cols = Tables.columntable(long_data)
    formula isa StatsModels.FormulaTerm && formula.lhs isa StatsModels.Term ||
        throw(ArgumentError("formula must be a StatsModels formula with one response column, such as @formula(value ~ 0 + trait)"))
    response = formula.lhs.sym
    # A missing response keeps its row for the checks of the panel, with a zero in its place.
    haskey(cols, response) || throw(ArgumentError("$caller: the data have no column $response."))
    all(v -> ismissing(v) || v isa Real && isfinite(v), cols[response]) || throw(ArgumentError(
        "$caller: the response $response has a NaN, Inf, nothing or a value that is not a " *
        "number; use missing for a value that was not measured."))
    seen = BitVector(.!ismissing.(cols[response]))
    cols = merge(cols, NamedTuple{(response,)}((map(v -> ismissing(v) ? 0.0 : v,
        cols[response]),)))
    spec = _parse_temporal_term(temporal, cols; trait, response, structure)
    y = Float64.(cols[response])
    p, n = length(spec.traits), length(y)
    count(seen) >= 2 && all(t -> any(seen[spec.trait_id .== t]), 1:p) || throw(ArgumentError(
        "$caller: every trait needs an observed response."))
    spec = _temporal_with_composition(spec, _temporal_composition(spec, structure, cols, y;
        unit, unit_obs, sd_y = std(y[seen])))
    c = spec.composition
    _formula_covariate_columns(formula.rhs, cols; long_route = caller)
    cols = _formula_narrow_union_cols(formula.rhs, cols)
    _, X, names = _temporal_design(formula, cols)

    # The observed rows, in the order of vec(Y): traits within measurement within occasion.
    measurement = spec.replicate_col === nothing ? fill("", n) :
        string.(cols[spec.replicate_col])
    order = sortperm(collect(zip(spec.state_id, measurement, spec.trait_id)))
    rows = order[seen[order]]
    N = length(rows)
    # An orthogonal design of the same column space: covariates can be far from zero.
    D = X[rows, :]
    q = size(D, 2)
    for j in 1:q
        all(isfinite, view(D, :, j)) || throw(ArgumentError(
            "$caller: the covariate column $(names[j]) has a NaN or Inf."))
    end
    A, offset = Matrix(1.0I, q, q), 0.0
    if q > 0
        scale = [norm(x) for x in eachcol(D)]
        all(>(0), scale) && rank(D ./ scale') == q || throw(ArgumentError(
            "$caller: the columns of the mean design are linearly dependent" * (N == n ? "." :
            " in the $N rows with an observed response; $(n - N) rows have a missing response.")))
        F = qr(D)
        R = Matrix(F.R) ./ sqrt(N)
        D = Matrix(F.Q) .* sqrt(N)
        A = Matrix(inv(UpperTriangular(R)))
        offset = -sum(log ∘ abs, diag(R))
    end

    if c.sigma_fixed !== nothing
        spread_y = norm(y[rows] .- D * (D \ y[rows])) / sqrt(N)
        c.sigma_fixed <= 0.2 * spread_y || throw(ArgumentError(
            "$caller: the per-row rule fixes sigma_eps at $(round(c.sigma_fixed; sigdigits = 3)) " *
            "(1e-3 of sd(y), at least 1e-6), which is more than 0.2 times the SD of the " *
            "residuals from the fitted means ($(round(spread_y; sigdigits = 3))). This happens " *
            "when the trait means differ a lot: subtract a constant from each trait and fit " *
            "again. If the response has very small numbers, multiply it by a constant."))
    end

    W = zeros(p, N)
    for (j, o) in enumerate(rows)
        W[spec.trait_id[o], j] = 1
    end
    traits = copy(spec.traits)
    terms = [_REMLNamedTerm(:temporal, traits, spec.state_id[rows], W,
        spec.mode === :indep ? 0 : spec.rank,
        spec.mode === :indep || spec.unique ? :diag : :none, spec.mode === :dep)]
    for (name, t, ids) in ((:unit, c.B, c.unit_id), (:unit_obs, c.W, c.unit_obs_id))
        t === nothing && continue
        push!(terms, _REMLNamedTerm(name, traits, ids[rows], W, t.rank,
            t.diag ? :diag : :none, t.kind === :dep))
    end
    c.re_int === nothing || push!(terms, _REMLNamedTerm(:re_int, ["(Intercept)"],
        c.re_int_id[rows], ones(1, N), 0, :common, false))

    ar1 = spec.structure === :ar1
    extra = function (ρ, se, Σ, se_Σ)
        value = ar1 ? tanh(ρ) : exp(ρ)
        return (parameter = ar1 ? :phi : :ou_rate, value = value,
            se = (ar1 ? sech(ρ)^2 : value) * se)
    end
    # Several terms, or loadings and variances per trait, can have several maxima.
    several = length(terms) > 1 || spec.unique && spec.mode === :latent
    return _reml_relation_fit(caller, :temporal, y[rows], D, A, offset, String.(names), terms,
        [t.name === :temporal for t in terms],
        _reml_series_relation(spec.structure, spec.pair_table.series, spec.pair_table.time),
        extra; fixed_sd = c.sigma_fixed, shape = N == n ? (p, n ÷ p) : nothing,
        spread = several ? _REML_SLOPE_SPREAD : _REML_MODEL_SPREAD, algorithm, iterations)
end

# ---------------------------------------------------------------------------
# Readers of maximum likelihood fits that REML fits do not have
# ---------------------------------------------------------------------------

confint_spde_latent(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("confint_spde_latent", f)
predict_spatial(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("predict_spatial", f)
getLV(f::_GaussianREMLVarianceFit, args...; kwargs...) = _refuse_reml_reader("getLV", f)
extract_ordination(f::_GaussianREMLVarianceFit, ::AbstractMatrix; kwargs...) =
    _refuse_reml_reader("extract_ordination", f)
coef_table(f::_GaussianREMLVarianceFit, ::AbstractMatrix, ::AbstractMatrix; kwargs...) =
    _refuse_reml_reader("coef_table", f)
for _f in (:extract_temporal, :forecast_temporal, :profile_temporal, :bootstrap_temporal,
        :extract_ordination, :ordination_uncertainty, :update)
    @eval $_f(f::_GaussianREMLVarianceFit, args...; kwargs...) =
        _refuse_reml_reader($(string(_f)), f)
end
