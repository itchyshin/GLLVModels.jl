include("structured_ordinal_rank.jl")
include("structured_zip_rank.jl")
include("structured_delta_rank.jl")
include("structured_tweedie_rank.jl")
include("structured_hurdle_poisson_rank.jl")
include("structured_compoisson_rank.jl")

# Structured rank search for explicitly specified covariance sources.
struct _AutoRankSource <: _RankSourceSpec
    source::SourceCovariance
end

"""
    auto_rank(source::SourceCovariance)

Mark a latent or independent source for automatic rank selection with `fit_gllvm`.
Other sources in the vector retain their fixed ranks.
"""
function auto_rank(source::SourceCovariance)
    source.mode in (:latent, :indep) ||
        throw(ArgumentError("automatic rank requires a latent or independent source"))
    return _AutoRankSource(source)
end

function _shared_rank_groups(sources)
    partitions = map(sources) do source
        labels = Int[]
        nodes = Dict{Int,Int}()
        for row in eachrow(source.projection)
            node = findfirst(!iszero, row)
            (node !== nothing && row[node] == 1 && count(!iszero, row) == 1) ||
                return nothing
            push!(labels, get!(nodes, node, length(nodes) + 1))
        end
        labels
    end
    isempty(partitions) && return nothing
    first_partition = first(partitions)
    maximum(first_partition; init=0) >= 2 || return nothing
    return all(==(first_partition), partitions) ? first_partition : nothing
end

function _normalize_rank_search(raw_sources, ranks, ntraits, max_candidates)
    sources = SourceCovariance[s isa _AutoRankSource ? s.source : s for s in raw_sources]
    marked = findall(s -> s isa _AutoRankSource, raw_sources)
    positional = ranks isa Tuple || ranks isa AbstractVector
    if (positional || !isempty(marked)) && !allunique(s.name for s in sources)
        ranks isa Union{NamedTuple,AbstractDict} &&
            throw(ArgumentError("named rank candidates require unique source names"))
        sources = [SourceCovariance(Symbol("source_", i), s.covariance, s.projection,
                                    s.mode, s.rank, s.unique, s.common)
                   for (i, s) in enumerate(sources)]
    end
    if ranks === nothing
        isempty(marked) && throw(ArgumentError("supply ranks or mark a source with auto_rank"))
        ranks = Dict(sources[i].name => [d for d in 0:min(5, ntraits - 1) if
            (d > 0 || sources[i].unique || sources[i].mode === :indep) &&
            (!(sources[i].unique || sources[i].mode === :indep) ||
             ntraits * d - d * (d - 1) ÷ 2 + (sources[i].common ? 1 : ntraits) <=
                ntraits * (ntraits + 1) ÷ 2)] for i in marked)
    elseif positional
        selectable = findall(s -> s.mode in (:latent, :indep), sources)
        length(ranks) == length(selectable) ||
            throw(ArgumentError("supply one positional rank entry per rank-bearing source"))
        any(x -> x isa Bool, ranks) && throw(ArgumentError("rank entries must be integers, not booleans"))
        entries = zip(selectable, ranks)
        # An entirely fixed positional specification is still one candidate.
        fixed_only = all(entry -> entry[2] isa Integer && entry[2] == sources[entry[1]].rank, entries)
        ranks = Dict(sources[i].name => (values isa Integer ? [values] : values)
                     for (i, values) in entries
                     if fixed_only || i in marked || !(values isa Integer && values == sources[i].rank))
    end
    if ranks isa AbstractDict && any(k -> k isa AbstractString, keys(ranks))
        named = Dict{Symbol,Any}()
        for (key, values) in ranks
            key isa Union{Symbol,AbstractString} ||
                throw(ArgumentError("unrecognized structured rank term: $key"))
            name = Symbol(key)
            haskey(named, name) && throw(ArgumentError("duplicate structured rank term: $name"))
            named[name] = values
        end
        ranks = named
    end
    for (name, candidates) in pairs(ranks)
        name isa Symbol && any(s -> s.name == name, sources) ||
            throw(ArgumentError("unrecognized structured rank term: $name"))
        candidates isa AbstractVector && !isempty(candidates) ||
            throw(ArgumentError("ranks for $name must be a nonempty integer vector"))
        all(d -> d isa Integer && !(d isa Bool), candidates) ||
            throw(ArgumentError("ranks for $name must contain integer ranks"))
    end
    if !isempty(marked)
        names = Set(sources[i].name for i in marked)
        all(name -> haskey(ranks, name), names) ||
            throw(ArgumentError("supply rank candidates for every automatic source"))
        for s in sources
            s.name in names && continue
            if haskey(ranks, s.name) && ranks[s.name] != [s.rank]
                throw(ArgumentError("numeric rank for $(s.name) is fixed"))
            end
        end
        ranks = Dict(name => ranks[name] for name in names)
    end
    if max_candidates !== nothing
        max_candidates isa Integer && !(max_candidates isa Bool) && max_candidates > 0 ||
            throw(ArgumentError("max_candidates must be a positive integer"))
        candidate_count = prod(big(length(v)) for v in Base.values(ranks); init=big(1))
        candidate_count <= max_candidates ||
            throw(ArgumentError("rank grid has $candidate_count candidates; reduce it or raise max_candidates"))
    end
    return sources, ranks
end

function _check_structured_rank_coordinates(source, rank, ntraits)
    if source.mode === :indep || source.unique
        diagonals = source.common ? 1 : ntraits
        covariance_entries = ntraits * (ntraits + 1) ÷ 2
        loadings = ntraits * rank - rank * (rank - 1) ÷ 2
        loadings + diagonals <= covariance_entries ||
            throw(ArgumentError("rank $rank for $(source.name) has more free coordinates than covariance entries"))
    end
    return nothing
end

function _structured_rank_grid(sources, ranks, ntraits)
    names = [source.name for source in sources]
    length(unique(names)) == length(names) ||
        throw(ArgumentError("source names must be unique"))
    choices = Dict{Symbol,Vector{Int}}()
    for (name, values) in pairs(ranks)
        name isa Symbol && name in names ||
            throw(ArgumentError("unrecognized structured rank term: $name"))
        values isa AbstractVector && !isempty(values) ||
            throw(ArgumentError("ranks for $name must be a nonempty integer vector"))
        all(d -> d isa Integer && !(d isa Bool) && 0 <= d <= ntraits, values) ||
            throw(ArgumentError("ranks for $name must be integers in 0:$ntraits"))
        length(unique(values)) == length(values) ||
            throw(ArgumentError("duplicate candidate rank for $name"))
        source = sources[findfirst(==(name), names)]
        source.mode in (:indep, :latent) ||
            throw(ArgumentError("rank search requires an independent or latent source: $name"))
        0 in values && source.mode === :latent && !source.unique &&
            throw(ArgumentError("rank zero for $name requires trait-specific variances"))
        for rank in values
            _check_structured_rank_coordinates(source, rank, ntraits)
        end
        choices[name] = sort!(Int.(values))
    end
    isempty(choices) && throw(ArgumentError("supply ranks for at least one source"))
    selected = [name for name in names if haskey(choices, name)]
    grid = sort!(vec(collect(Iterators.product((choices[name] for name in selected)...))))
    return selected, grid
end

function _structured_candidate_sources(sources, configuration)
    map(sources) do source
        haskey(configuration, source.name) || return source
        rank = configuration[source.name]
        if iszero(rank)
            return SourceCovariance(source.covariance, source.projection;
                                    name=source.name, mode=:indep, common=source.common)
        end
        return SourceCovariance(source.covariance, source.projection;
                                name=source.name, rank, common=source.common,
                                unique=source.mode === :indep || source.unique)
    end
end

function _select_structured_ranks(fit_candidate, sources, ranks;
                                  ntraits, cells, sites, criterion, tie_atol=1e-8,
                                  check_fit=Returns(nothing))
    criterion in (:aic, :bic, :bic_sites) ||
        throw(ArgumentError("criterion must be :aic, :bic or :bic_sites"))
    tie_atol isa Real && !(tie_atol isa Bool) && isfinite(tie_atol) && tie_atol >= 0 ||
        throw(ArgumentError("tie_atol must be finite and nonnegative"))
    selected, grid = _structured_rank_grid(sources, ranks, ntraits)
    attempts = map(grid) do candidate
        configuration = NamedTuple{Tuple(selected)}(candidate)
        try
            candidate_sources = _structured_candidate_sources(sources, configuration)
            fit = fit_candidate(candidate_sources)
            ll = loglikelihood(fit)
            npar = dof(fit)
            observed = nobs(fit)
            comparable = observed == cells && isfinite(ll) && npar >= 0
            diagnostic = comparable ? check_fit(fit, candidate_sources) : nothing
            status = if !comparable
                :incomparable
            elseif !fit.converged
                :nonconverged
            elseif diagnostic !== nothing
                :diagnostic_failure
            else
                :ok
            end
            message = if !comparable
                "likelihood, parameter count or observation count is unavailable or incompatible"
            elseif status === :nonconverged && diagnostic === nothing
                details = String["optimizer did not converge"]
                hasproperty(fit, :stopping_reason) && push!(details, "stopping reason $(fit.stopping_reason)")
                hasproperty(fit, :gradient_norm) && push!(details, "gradient norm $(fit.gradient_norm)")
                join(details, ", ")
            else
                diagnostic
            end
            aic = comparable ? -2ll + 2npar : missing
            bic = comparable ? -2ll + log(cells) * npar : missing
            bic_sites = comparable ? -2ll + log(sites) * npar : missing
            return (; ranks=configuration, status, message, loglik=ll, npar,
                    nobs=observed, aic, bic, bic_sites, fit)
        catch err
            err isa InterruptException && rethrow()
            return (; ranks=configuration, status=:error, message=sprint(showerror, err),
                    loglik=missing, npar=missing, nobs=missing, aic=missing,
                    bic=missing, bic_sites=missing, fit=nothing)
        end
    end
    bic_sample_sizes = (; cells, sites)
    eligible = filter(row -> row.status === :ok, attempts)
    complete = length(eligible) == length(attempts)
    isempty(eligible) && return (; attempts, criterion, best=nothing, ties=eligible, complete, provisional=false, bic_sample_sizes)
    best_score = minimum(row -> getproperty(row, criterion), eligible)
    ties = filter(row -> getproperty(row, criterion) - best_score <= tie_atol, eligible)
    # Compare rank tuples in the caller’s source declaration order.
    best = argmin(row -> (sum(values(row.ranks)), Tuple(row.ranks)), ties)
    return (; attempts, criterion, best, ties, complete, provisional=!complete, bic_sample_sizes)
end

function _bernoulli_rank_diagnostic(fit, Y, sources, X; observed=nothing)
    fit.converged || return nothing
    p, n = size(Y)
    max_loading = zeros(p)
    first_source = length(fit.beta) + 1
    for source in sources
        if source.mode === :latent
            last_loading = first_source + rr_theta_len(p, source.rank) - 1
            L = unpack_lambda(view(fit.parameters, first_source:last_loading), p, source.rank)
            max_loading .= max.(max_loading, vec(maximum(abs, L; dims=2)))
        end
        first_source += _source_nparams(source, p)
    end
    positive = filter(>(0), max_loading)
    relative = if isempty(positive)
        zeros(p)
    else
        typical = median(positive)
        spread = median(abs.(positive .- typical))
        max_loading ./ max(typical, spread)
    end
    runaway = findall(>=(25), relative)
    isempty(runaway) || return "Bernoulli loading ratio reached 25 for trait rows " * join(runaway, ", ")
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    link_variance = sum(diag(K) * diag(B)' for (K, B) in zip(projected, fit.trait_covariances))
    trait_cells = observed === nothing ? nothing : [findall(==(t), observed.traits) for t in 1:p]
    peak_variance = observed === nothing ? vec(maximum(link_variance; dims=1)) :
        [maximum(link_variance[observed.units[trait_cells[t]], t]) for t in 1:p]
    inflated = findall(>=(8^2), peak_variance)
    isempty(inflated) || return "Bernoulli latent link-scale SD reached 8 for trait rows " * join(inflated, ", ")
    prevalence = observed === nothing ? vec(mean(Y; dims=2)) : [mean(observed.y[cells]) for cells in trait_cells]
    prevalence_limit = 0.9
    extreme = findall(x -> x <= 1 - prevalence_limit || x >= prevalence_limit, prevalence)
    isempty(extreme) && return nothing
    design = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    saturated_cells = if fit isa BinomialRankSourcesFit
        mode = _binomial_rank_cv_point(Y, fit.trials, design, sources, fit; observed)
        mode === nothing && return "Bernoulli prevalence diagnostic could not recover the conditional modes"
        probabilities = linkinv.(Ref(fit.link), mode.eta)
        (probabilities .<= 0.01) .| (probabilities .>= 0.99)
    elseif observed !== nothing
        covariance = _masked_canonical_rank_covariance(projected, fit.trait_covariances, observed)
        mode = _laplace_rank_mode_value(Binomial(), observed.y, observed.trials, design[observed.cells, :],
                                       covariance, fit.beta; allow_roundoff_psd=true)
        mode === nothing && return "Bernoulli prevalence diagnostic could not recover the conditional modes"
        abs.(mode.eta) .>= log(99)
    else
        covariance = sum(kron(K, B) for (K, B) in zip(projected, fit.trait_covariances))
        mode = _laplace_rank_mode_value(Binomial(), vec(Float64.(Y)), ones(length(Y)), design,
                                        covariance, fit.beta; allow_roundoff_psd=true)
        mode === nothing && return "Bernoulli prevalence diagnostic could not recover the conditional modes"
        abs.(mode.eta) .>= log(99)
    end
    saturated = observed === nothing ? vec(mean(reshape(saturated_cells, p, n); dims=2)) :
        [mean(saturated_cells[cells]) for cells in trait_cells]
    flagged = filter(j -> relative[j] >= 8 || saturated[j] >= 0.5, extreme)
    isempty(flagged) && return nothing
    return "Bernoulli extreme prevalence with loading or saturation diagnostic for trait rows " * join(flagged, ", ")
end

function _nb2_rank_diagnostic(fit, ntraits; trait_rows=1:ntraits)
    sizes = fit.sizes
    length(sizes) == ntraits && all(r -> isfinite(r) && r > 0, sizes) ||
        return "NB2 fit did not return a finite positive size for every trait"
    # Same cutoff as gllvmTMB's check_gllvmTMB NB2 dispersion diagnostic.
    cutoff = 10000
    flagged = findall(>=(cutoff), sizes)
    isempty(flagged) && return nothing
    return "NB2 size reached the Poisson-limit diagnostic (size >= $cutoff) for trait rows " *
           join(trait_rows[flagged], ", ")
end

function _truncnb2_size_diagnostic(fit, p)
    length(fit.sizes) == p && all(s -> isfinite(s) && s > 0, fit.sizes) ||
        return "truncated NB2 fit did not return one finite positive size per trait"
    flagged = findall(s -> s <= 1e-6 || s >= 1e4, fit.sizes)
    isempty(flagged) || return "truncated NB2 size reached the dispersion boundary (size <= 1e-6 or >= 1e4) for trait rows " *
                               join(flagged, ", ")
    return nothing
end

function _truncnb2_rank_point(Y, design, sources, fit)
    return _truncnb2_rank_point(vec(Float64.(Y)), ones(length(Y)), design, sources, fit, size(Y, 1))
end

function _truncnb2_rank_point(y, trials, design, sources, fit, p; cells=nothing, traits=nothing)
    _, lift = _rank_source_span(sources, [s.projection * s.covariance * s.projection' for s in sources], p)
    coordinates = view(fit.parameters, length(fit.beta)+1:length(fit.parameters)-p)
    factors = _rank_kernel_factors(sources, lift, p)
    observed_lift = lift === nothing || cells === nothing ? lift : lift[cells, :]
    loading = _truncnb2_rank_loading(sources, p, coordinates, factors, observed_lift)
    loading === nothing && return nothing
    if lift === nothing && cells !== nothing
        loading = loading[cells, :]
    end
    return _truncnb2_rank_loading_value(y, trials, loading, design * fit.beta, log.(fit.sizes); traits)
end

function _truncnb2_precision_diagnostic(result)
    result === nothing && return "truncated NB2 conditional mode or curvature could not be verified"
    precision = Symmetric(I + result.loading' * result.weighted_loading)
    eigmin(precision) > 1.1 * TRUNCNB2_LAPLACE_EIGMIN_FLOOR ||
        return "truncated NB2 conditional precision reached the Laplace curvature diagnostic"
    return nothing
end

function _truncnb2_rank_diagnostic(fit, Y, sources, X)
    fit.converged || return nothing
    p, n = size(Y)
    diagnostic = _truncnb2_size_diagnostic(fit, p)
    diagnostic === nothing || return diagnostic
    design = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    return _truncnb2_precision_diagnostic(_truncnb2_rank_point(Y, design, sources, fit))
end

function _student_rank_diagnostic(fit, response_spread, family::StudentTFamily)
    scales = fit.scales
    length(scales) == length(response_spread) && all(s -> isfinite(s) && s > 0, scales) ||
        return "Student-t fit did not return a finite positive scale for every trait"
    bad = findall(scales .<= sqrt(eps(Float64)) .* response_spread)
    isempty(bad) || return "Student-t scale is numerically near zero relative to the response spread for trait rows " *
                           join(bad, ", ")
    if family.ν === nothing
        length(fit.dfs) == length(scales) && all(df -> isfinite(df) && df > 1, fit.dfs) ||
            return "Student-t fit did not return finite estimated degrees of freedom greater than one for every trait"
        boundary = _student_rank_large_dfs(fit.dfs)
        isempty(boundary) || return "estimated Student-t degrees of freedom reached the Gaussian limit diagnostic (df >= 1000) for trait rows " *
                                    join(boundary, ", ")
    end
    return nothing
end

function _nb2_cv_diagnostic(fit, ntraits; trait_rows=1:ntraits, lower_label="blocked-CV lower diagnostic")
    reason = _nb2_rank_diagnostic(fit, ntraits; trait_rows)
    reason === nothing || return reason
    small = findall(<=(1e-6), fit.sizes)
    isempty(small) && return nothing
    return "NB2 size reached the $lower_label (size <= 1e-6) for trait rows " *
           join(trait_rows[small], ", ")
end

function _gamma_rank_diagnostic(fit, ntraits; trait_rows=1:ntraits)
    shapes = fit.shapes
    length(shapes) == ntraits && all(shape -> isfinite(shape) && shape > 0, shapes) ||
        return "Gamma fit did not return a finite positive shape for every trait"
    lower = 1e-6
    upper = _GAMMA_SHAPE_UPPER_WARN
    flagged = findall(shape -> shape <= lower || shape >= upper, shapes)
    isempty(flagged) && return nothing
    return "Gamma shape reached a dispersion diagnostic (shape <= $lower or >= $upper) for trait rows " *
           join(trait_rows[flagged], ", ")
end

function _beta_rank_diagnostic(fit, ntraits)
    precisions = fit.precisions
    length(precisions) == ntraits && all(precision -> isfinite(precision) && precision > 0, precisions) ||
        return "Beta fit did not return a finite positive precision for every trait"
    lower = 1e-6
    flagged = findall(<=(lower), precisions)
    isempty(flagged) && return nothing
    return "Beta precision reached the boundary diagnostic (precision <= $lower) for trait rows " *
           join(flagged, ", ")
end

function _betabinomial_rank_diagnostic(fit, ntraits)
    precisions = fit.precisions
    length(precisions) == ntraits && all(x -> isfinite(x) && x > 0, precisions) ||
        return "beta-binomial fit did not return a finite positive precision for every trait"
    bad = findall(>=(1e4), precisions)
    isempty(bad) || return "beta-binomial precision reached the binomial-limit diagnostic " *
                           "(precision >= 10000) for trait rows " * join(bad, ", ")
    return nothing
end

function _nb1_rank_diagnostic(fit, ntraits)
    dispersion = fit.nb1_dispersion
    length(dispersion) == ntraits && all(x -> isfinite(x) && x > 0, dispersion) ||
        return "NB1 fit did not return a finite positive dispersion for every trait"
    lower = findall(<=(1e-6), dispersion)
    upper = findall(>=(1e4), dispersion)
    messages = String[]
    isempty(lower) || push!(messages, "NB1 dispersion reached the selector's Poisson-limit diagnostic " *
                           "(dispersion <= 1e-6) for trait rows " * join(lower, ", "))
    isempty(upper) || push!(messages, "NB1 dispersion reached the extreme-overdispersion diagnostic " *
                           "(dispersion >= 10000) for trait rows " * join(upper, ", "))
    return isempty(messages) ? nothing : join(messages, ". ")
end

struct LognormalSourcesFit <: StatsAPI.StatisticalModel
    gaussian_fit::GaussianSourcesFit
    sigma_eps::Float64
    converged::Bool
    loglik::Float64
end

LognormalSourcesFit(fit::GaussianSourcesFit, log_jacobian) =
    LognormalSourcesFit(fit, fit.sigma_eps, fit.converged, loglikelihood(fit) - log_jacobian)

coef(fit::LognormalSourcesFit) = coef(fit.gaussian_fit)
loglikelihood(fit::LognormalSourcesFit) = fit.loglik
nobs(fit::LognormalSourcesFit) = nobs(fit.gaussian_fit)
dof(fit::LognormalSourcesFit) = dof(fit.gaussian_fit)

function _source_aliases_shared_residual(source, ntraits)
    # A free common diagonal in trait covariance times cI in observation
    # space spans the same covariance direction as the common residual.
    diagonal_shift = source.mode in (:indep, :dep) || source.unique || source.rank == ntraits
    diagonal_shift || return false
    projected = source.projection * source.covariance * source.projection'
    scale = projected[1, 1]
    return isfinite(scale) && scale > 0 && isdiag(projected) && all(==(scale), diag(projected))
end

_lognormal_source_aliases_residual(source, ntraits) =
    _source_aliases_shared_residual(source, ntraits)

function _lognormal_rank_diagnostic(fit)
    variance = fit.sigma_eps^2
    isfinite(variance) && variance > 0 && return nothing
    return "Lognormal fit did not retain a finite positive log-scale residual variance"
end

_valid_structured_group_label(label) = !ismissing(label) && !(label isa AbstractFloat && isnan(label))

function _structured_rank_criterion(value)
    choices = (:aic, :bic, :bic_sites, :blocked_cv)
    if value isa Union{Symbol,AbstractString}
        key = lowercase(String(value))
        # As in R's match.arg, exact "bic" wins over the longer "bic_sites".
        for choice in choices
            String(choice) == key && return choice
        end
        matches = filter(choice -> startswith(String(choice), key), choices)
        length(matches) == 1 && return only(matches)
    end
    throw(ArgumentError("criterion must be :aic, :bic, :bic_sites or :blocked_cv (or an unambiguous prefix)"))
end

"""
    select_lv(Y, sources; ranks=nothing, criterion=:bic, family=Normal(), N=nothing,
              folds=nothing, site_groups=nothing, tie_atol=1e-8, kwargs...)

Compare independent ranks for covariance sources. Rows of `Y` are traits
and columns are measurement units. Supply the criterion as a symbol or
string, ignoring case. Unique prefixes work too, for example "block" for
`:blocked_cv`. Dictionary keys may be strings or symbols and must name
distinct sources.
Set `ranks` to a named collection
such as `(phy=0:1, tip=1:2)`. Sources omitted from `ranks` keep their
existing ranks. Alternatively pass a tuple with one entry per rank-bearing
source in declaration order. Mark sources with `auto_rank` to generate
candidate ranks automatically. Automatic and positional searches count
the grid before fitting and default to a limit of 100 candidates, which
can be overridden with `max_candidates`. A rank-zero candidate retains the source's diagonal trait
covariance. Each candidate uses the same fixed effects, data and residual
specification. Distinct names label the sources. Check that their projected
covariances permit the individual variance components to be estimated. If a
Gaussian identity kernel with free trait variances is confounded with the
observation SD, supply a justified finite positive `sigma_eps_fixed`.

For a Gaussian `:blocked_cv` grid, `gaussian_restarts=true` enables a
bounded restart policy for two positive-rank fixed kernel sources with
trait-specific variances, trait intercepts, one column per shared group
and fixed observation SD. Each source may have positive candidates or a
fixed positive rank. Use the default optimizer and iteration cap.
Each of the up to three attempts gets the full cap of 500 iterations, the
same as an ordinary fit, so the three together may use up to 1500. A
different `iterations` value is refused, because the three attempts have no
shared total to split. The result includes `restart_attempts` with fold
labels, optimizer budgets and fit diagnostics.

For masked `:blocked_cv` with two named kernels sharing repeated site groups,
`count_restarts=true` tries training-only starts at rank (1, 1) for NB1 and
at rank (1, 0) for zero-inflated NB2. For zero-inflated NB2, pass the relatedness
kernel first and the identity kernel second. Supply explicit zero/one candidates,
folds and `site_groups`. The `iterations` budget is split across the available
starts and includes optimizer retries. Inspect `restart_attempts` for the
fold diagnostics. If no start qualifies for a required fold, the selector
withholds its winner.
`nb1_restarts=true` is the NB1-only form of `count_restarts=true`; supply only
one of the two.

For a masked `DeltaGamma` `:blocked_cv` grid, `delta_restarts=true` adds one
training-only restart to the rank (1, 0) candidate (`phy` rank one, `tip` rank
zero), where the default fit can stop short of its optimum. Pass the
relatedness kernel first and the identity kernel second, ranks zero or one for
both, explicit `folds`, at least one missing response cell, the default
optimizer and at least 500 iterations. In each training fold the default fit
competes with two fits started from the rank (0, 0) and rank (0, 1) training
fits. The fit with the highest eligible training likelihood is kept, and a
restart must improve it by more than `1e-8`. The full-data refit is not
restarted. The result includes `restart_attempts`, one row per fold and start
(`:native`, `Symbol("transferred_0.7")` and `:transferred_1`) with the budget,
iterations, log likelihood and status. The default is `false`, which leaves
every score unchanged.

Use `:aic`, `:bic` (measured cells), or `:bic_sites`. By default the
sample size for `:bic_sites` is the number of columns in `Y`. Supply
`site_groups`, one label per column, to use the number of distinct
groups for repeated measurements. Automatic and positional searches
infer a common one-hot grouping when the source projections identify it.
The result contains `attempts`, `best`, `ties`, `complete`, and
`provisional`. A failed or nonconverged fit stays in `attempts` without
becoming the winner. If every fit fails, `best` is `nothing`. A provisional
winner is best among the eligible subset of the grid. Numerical ties within
`tie_atol` favor smaller total rank, then ranks in source declaration order.
Gaussian rank selection accepts an observation `mask` or `missing`
entries in `Y`. BIC counts observed cells, or observed groups for
`:bic_sites`. Masked comparisons return the observed cells as
`observation_mask`. If the sampled source trait diagonals can span the
residual identity, supply `sigma_eps_fixed` to separate the variances.
Masked Gaussian `:blocked_cv` uses fixed covariance kernels. For repeated
columns, provide `site_groups` matching the shared source projections and
put each group in one fold. The covariance patterns must separately identify
each source's trait variances in the observed training cells. When the
residual SD is estimated, its variance must also have a separate pattern.
Each fold fits the observed training cells and
scores the observed held cells at those estimates. The score is the joint
Gaussian log likelihood minus the training log likelihood. Positive held
log densities are valid. Each training fold needs at least two observed
units and an observed cell in every trait. A failed fold retains its cell
counts and withholds the winner.
Poisson, logit Binomial, NB1 and NB2 rank selection also accept a Boolean
observation `mask` or `missing` responses. Information criteria count observed
cells, or observed groups for `:bic_sites`. Measured Binomial cells retain their
trial counts in `N`, with single trials when `N` is omitted. With `:blocked_cv`,
each training fold needs at least two observed groups and positive Poisson,
NB1 or NB2 counts or both Binomial outcomes in every trait. NB1 dispersion
and NB2 size are estimated separately for each trait using its observed
training cells. Each held fold needs at least one observed response. Fold
scores use only measured cells, with cell counts and Binomial trial totals
retained when a fold fails.
For complete Gaussian and Lognormal responses, set `criterion=:blocked_cv` and
supply one fold label per measurement column to compare joint conditional
log scores on held-out units. Keep all measurements of a unit in the same
fold. A complete Gaussian analysis with one measurement per group accepts
optional `site_groups` with one unique label per column. For Lognormal CV,
supply `site_groups` to check that repeated
measurements share a fold. The held-out score includes the lognormal
Jacobian and is reported on the original response scale. Lower scores in
the result represent smaller negative total held-out log density. Covariance
kernels and any supplied design are treated as fixed. Fold labels must exclude
`missing` and `NaN`. A failed fold withholds
the grid winner. When no optimizer is specified, a nonconverged training fit
gets one BFGS retry on the same training data and convergence tolerance.
Lognormal CV uses a backtracking line search for the initial fold fits.
The full-data refit first uses the information-criterion optimizer and
retries with backtracking after nonconvergence or a line-search assertion.
An explicitly supplied optimizer is used for both steps.
Poisson `:blocked_cv` uses the joint Laplace log likelihood minus the
training Laplace log likelihood, both
recomputed at the training fit with their own conditional latent modes.
The resulting held-block log density is approximate. All required folds
must succeed before choosing ranks. The default Poisson training fit
can retry with a derivative-based line search and a perturbed start.
For two fixed named covariance kernels on common groups, map each
measurement column to its group in both sources. Supply `site_groups`
for repeated measurements and assign all columns from a group to one fold.
The paired crossed NB1 example uses complete log-linked counts, two
fixed kernels and whole groups of one source for blocked CV. A required
training fold at the Poisson-limit dispersion boundary prevents CV selection.
For all complete NB1 fits, a held log score that is positive or not finite
stops that fold and the fold keeps the error message.

The paired crossed beta-binomial example uses complete responses, two
fixed named kernels, trait intercepts, and at least two trials per cell.
It compares measured-cell `:bic` and `:blocked_cv` with whole groups of
one source held out and retains trait-specific variances at ranks zero
and one.
Zero-truncated Poisson `:blocked_cv` uses positive measured counts and
explicit `site_groups`. Keep all measurements of each group in the same
fold. Use a Boolean `mask` or `missing` for unmeasured cells. Each masked
training trait needs a measured count above one and measurements in at least
two groups. Each held fold needs a measured count. Both terms of the joint
held score condition on positive counts at the training fit.
Zero-truncated NB2 `:blocked_cv` uses the same positive-count support and
whole-group folds. Each trait size is estimated on the training groups.
The joint held score retains signed observed curvature and applies the
conditional precision diagnostic to the training and combined likelihoods.
Right-censored Poisson `:blocked_cv` requires explicit `site_groups`.
Give every measurement of a group the same fold. Each training set needs
at least two observed groups, an exact count and a positive count or censor
limit per trait. Each held set needs a measured cell. The held score
subtracts the training Laplace log likelihood from the joint Laplace
log likelihood at the training fit. Each exact count contributes its
Poisson mass, including at zero, and each measured right-censored cell
contributes the inclusive upper-tail probability. Masked folds report
measured cell and group counts even when a fit fails.
NB2 `:blocked_cv` requires explicit `site_groups`. Keep repeated measurements
of a group in the same fold. The joint held score uses the observed-curvature
Laplace likelihood and the trait sizes estimated in that fold. A size at or
below `1e-6` or at or above `10000` makes the fit ineligible for prediction.
NB1 `:blocked_cv` requires explicit `site_groups`. Each training set
needs at least two groups and an observed positive count for each trait.
Two fixed named covariance sources can use the same group projection.
The joint held score uses the fold's trait-specific dispersions and signed
observed curvature.
Gamma log rank selection accepts a Boolean `mask` or `missing` entries in
`Y`. Measured responses must be finite and positive. Information criteria
count measured cells or observed groups. For `:blocked_cv`, supply
`site_groups` and give each group one fold. Each training split needs at
least two observed groups and a measured response for every trait. Each
held split needs a measured response. The observed-curvature Laplace
score uses the training fit's shapes and joint minus training likelihoods
on the measured cells. Positive held log densities are valid. A failed
required fold withholds the winner. The shape diagnostic also applies
to the full-data refit. If needed, the default optimizer retries with
backtracking or a derivative-based line search from a training-only start.
Exponential log rank selection accepts the same measured-response format.
Use `Exponential()` to fit a log mean with Gamma shape fixed at one. The shape
adds no parameter to AIC or BIC. For `:blocked_cv`, supply `site_groups` and
keep each group's measurements in one fold. Each fold uses observed curvature
and evaluates the joint and training likelihoods at the training estimates.
A failed required fold withholds the winner.
Beta logit rank selection accepts a Boolean `mask` or `missing` entries in
`Y`. Measured responses must be within the existing endpoint bounds.
Information criteria count measured cells or observed groups. For
`:blocked_cv`, pass `site_groups` and assign each group to one fold.
Training folds need at least two observed groups and a measured response
for every trait. Held folds need at least one measured response. The score
subtracts the training Laplace log likelihood from the joint Laplace log
likelihood on measured cells, using the training trait precisions and
signed observed curvature. Positive held log densities are valid.
A failed required fold withholds the winner.
Grouped-binomial `:blocked_cv` uses the joint Laplace score with a supplied
trial matrix `N` and `site_groups`. All cells must have at least two trials.
Keep repeated measurements in one fold. Each training fit uses only its
training counts and their denominators, with at least two training groups.
Beta-binomial `:blocked_cv` pairs observed successes in `Y` with their
trials in `N`. Assign all measurements from each `site_groups` group to
a single fold. Each training fold needs at least two observed groups and
both successes and failures for every trait. Each held fold needs at least
one observed cell. The score subtracts the training Laplace log likelihood
from the joint Laplace log likelihood for the observed cells, using the
training fit's trait precisions and signed observed curvature. A failed
required fold withholds the winner. Masked results report observed cells,
groups, trials, and successes by fold.
For Bernoulli `:blocked_cv`, omit `N` or supply a matrix of ones and give
`site_groups` and whole-group folds. Each training trait must have both
outcomes. The Bernoulli loading and saturation diagnostics use the
training data in each fold and apply again to the full-data refit.
Information criteria use the log link for `Poisson()`, `TruncatedPoisson()`, `NegativeBinomial(r, p)`,
and `Gamma(α, θ)`, and the logit link for `Binomial()` and `Beta(α, β)`. Supply a matrix `N`
of at least two integer trials per cell for grouped binomial successes in `Y`.
For ordinary Bernoulli responses omit `N` or supply a matrix of ones.
The named selector uses an unpenalized likelihood and flags extreme
loadings or fitted saturation. NB2
uses `r` as an initial size and estimates a size for each trait. Gamma requires
positive responses and uses `α` to initialize the per-trait shapes. The Gamma
scale `θ` does not enter the fit. Beta requires interior proportions away
from the endpoint clamps and uses `α` to initialize the per-trait precisions.
The second Beta marker parameter `β` does not enter the fit.
`TruncatedPoisson()` requires positive integer counts and at least one
count above one per trait. Its log link applies to the untruncated rate
and its likelihood conditions on positive counts, with no free dispersion.
Both zero-truncated families accept a Boolean `mask` or `missing` entries.
Measured counts of one contribute to the likelihood. Cell BIC uses the number
of measured cells and site BIC uses the number of groups with measurements.
`CensoredPoisson()` uses the log link and a matching censor-limit matrix
`N` with zero for exact counts and `N == Y` for positive right-censoring
limits. A Boolean `mask` or `missing` in either matrix omits the whole
cell. Each trait needs an observed exact count and at least one positive
count or limit. Cell BIC uses the number of observed cells and site BIC
uses the number of groups with observations. There are no censoring parameters.
`NB1()` uses the log link and estimates one dispersion `φ` per trait,
with response variance `μ * (1 + φ)`. Its dispersion estimates start at 1
and are available as `nb1_dispersion`. Scores with a dispersion at or below
1e-6 or at or above 10000 remain visible and are ineligible.
`BetaBinom(φ)` requires a matching matrix `N` with at least two integer
trials per observed cell. Mark unmeasured cells with a Boolean `mask`
or `missing` in either `Y` or `N`. An explicit mask requires both values
at each `true` cell, and observed zero successes retain their trials.
Cell BIC counts observed pairs and site BIC counts groups with observed
pairs. The fit estimates a separate precision for each trait from the
supplied positive initial value `φ`. Scores with a precision of 10000 or
higher are ineligible under the binomial-limit diagnostic. `StudentTFamily(ν, σ)` uses identity
means and fixed finite `ν > 1`. `StudentTFamily()` estimates a separate `ν`
for each trait on the `log(ν - 1)` scale and leaves an estimated `ν >= 1000`
ineligible under the Gaussian-limit diagnostic. Both modes estimate separate
scales and expose the fitted `scales` and `dfs`. Student-t information
criteria and `:blocked_cv` use measured cells and signed observed conditional
curvature. Mark unmeasured cells with `missing` or a Boolean `mask`. Cell BIC
counts measured responses, and site BIC counts groups with measurements.
Student-t blocked CV requires whole-group folds specified with `site_groups`.
Each fold scores the measured joint minus measured training Laplace log
likelihood at the training-only estimates. A missing or constant training
trait or fewer than two measured training groups makes the fold ineligible.
A residual probe that finds a higher conditional log joint also invalidates
the fold. The probes check selected directions, and the score remains a
local Laplace approximation.
`Lognormal()`
fits strictly positive responses on the log scale with a common residual SD.
Its likelihood, AIC, and BIC include the change-of-variables term for the
original response scale. The candidate fit exposes the underlying fit as
`gaussian_fit` and the log-scale residual SD as `sigma_eps`. A free residual
is ineligible when a source with projected covariance proportional to the
observation identity can absorb the same trait variance. A finite positive
`sigma_eps_fixed` permits a comparison with the residual held fixed. The selector
keeps scores but excludes fits with an NB2 size of 10000 or higher, a Gamma
shape at or below 1e-6 or at or above 1e5, or a Beta precision at or below
1e-6. The worked Gamma, Beta, and Lognormal cases use replicated measurements
and fixed covariance kernels.

Masked Lognormal selection accepts a Boolean `mask` or `missing` responses.
Only measured cells enter the original-scale likelihood, and their responses
must be finite and strictly positive. With `:blocked_cv`, supply `site_groups`
and assign each group's measurement columns to one fold. Each training fold
needs at least two observed groups and a measured response for every trait.
Each held fold needs at least one measured response. The result records the
observation mask and the numbers of measured cells and observed groups per
fold. A failed required fold withholds the winner.

The dense Laplace fitter requires linearly independent projected covariance
patterns and trait variances for each source, including a diagonal variance
term for every latent source. Its selection diagnostics cover convergence,
score comparability, and dispersion checks for NB2, NB1, Gamma, Beta, and beta-binomial.
Bernoulli fits also check loading ratios, projected latent standard deviations,
and fitted saturation near extreme prevalence. Grouped binomial fits use the
convergence and score-comparability checks. The selector supplies point fits.

Binomial responses use logit by default. Information criteria and
`:blocked_cv` also support `link=ProbitLink()` and `link=CLogLogLink()` for
both Bernoulli and grouped responses. These links use observed conditional
curvature at a fixed link scale. With either link, use a Boolean `mask`
or missing successes or trial counts to omit pairs. Each measured pair counts once
for cell BIC. The fit records `link`, `successes`, and `trials`.
For blocked CV, each training trait needs measured successes and
failures. The held-group score subtracts the training Laplace log
likelihood from the joint Laplace log likelihood at the training fit.
Each likelihood uses the trial counts for its own measured pairs.

Use `family=HurdlePoisson()` to compare ranks for the conditional
positive counts in a hurdle model. Each trait has an intercept-only
occurrence model and a log-linked zero-truncated Poisson count model.
The structured covariance sources enter the count model. A Boolean
`mask` or `missing` marks unmeasured cells. Measured zeros count in the
occurrence likelihood and in cell BIC. The fit retains the positive-count
`count_fit` and the `occurrence_logits` for the probability of a positive
count. The fit's likelihood, observation count and parameter count
describe the two components together.

For `:blocked_cv`, supply `site_groups` and whole-group folds. Each
training trait needs measured zeros, positives in at least two groups
and a count above one. The held score adds the held occurrence log mass
to the joint-minus-training count log likelihood at the training
estimates. A held fold of measured zeros contributes occurrence mass
only. Fold rows retain measured, positive and group counts. A failed
required fold withholds the winner.

Use `family=HurdleNB()` for the same structured rank comparison with
zero-truncated NB2 positive counts. The named count fit estimates a
separate size for each trait, available in `count_fit.sizes`. It uses
the observed curvature of the truncated likelihood. The selector
retains candidates and folds that fail the count diagnostics and
requires finite sizes strictly between `1e-6` and `1e4` for eligible
fits. This interface supplies rank comparison and point estimates.

Use `family=BetaHurdle()` for measured zeros and proportions between
`1e-12` and `1 - 1e-12`, inclusive. The positive component uses a logit mean, a
precision per trait, and signed observed curvature. The named fit
retains `positive_fit`, `occurrence_logits`, and `occurrence_loglik`.
The same measured-cell penalties and training-only fold scoring apply.
A held score can be positive because the positive part uses a density.
A held block of zeros contributes occurrence mass only.

Use `family=zi_poisson()` with `:aic`, `:bic`, `:bic_sites` or
`:blocked_cv`. Each trait has a count intercept and a structural-zero
logit. Covariance sources apply to the count predictor. The fit records
`zi` and `logit_zi` by trait.
Mark unmeasured counts with a Boolean `mask` or `missing`. Measured
zeros contribute to the mixture. Cell BIC counts measured responses and
site BIC counts groups with measurements.
For `:blocked_cv`, supply `site_groups` and whole-group folds. Training
requires at least two measured groups and a measured zero and positive
count in every trait. Each held fold needs at least one measured count.
The held score is the difference between the joint and training Laplace
log likelihoods on measured cells, both evaluated at the training fit.
Use `family=zi_nbinom2()` for the same criteria with zero-inflated NB2
counts. Pass a Boolean `mask` or use `missing` for unmeasured counts.
This adds one NB2 size per trait, recorded in `sizes`, and requires sizes
strictly between 1e-6 and 10000. Each fold uses the training fit's sizes
in both likelihoods.

Use `family=zi_binomial()` for grouped successes and supply `N` as a
positive integer or a trial-count matrix matching `Y`. Use a Boolean
`mask` or `missing` in the successes or trial counts to omit cells. Each
trait needs a measured zero and a positive count and at least one
measured cell with two or more trials in the full data and in each
blocked-CV training split. The training and joint likelihoods each use
their own measured pairs of successes and trial counts, evaluated at
the training fit's parameters. Measured fold rows report totals of
cells, groups, successes and trials.

For mixed responses, give `family` as a vector of markers in trait-row
order with at least two different families among `Normal()`,
`Poisson()`, `Exponential()` and `Bernoulli()`. Gaussian traits, when
present, share one fitted residual SD (`gaussian_sd`). In a mixture without
Gaussian traits, fitted variances come from the structured covariance. Poisson and
Exponential traits use the log link. Exponential responses must be
positive and have fixed shape one, so they add no dispersion parameter.
Bernoulli traits use a logit link. Each measured Bernoulli response is
zero or one. The full data and each
training fold need both outcomes for every Bernoulli trait. Bernoulli
traits use one implicit trial per cell. Omit `N` for a mixed family
vector. Compare information criteria or use `:blocked_cv` with
`site_groups` and whole-group folds. Use a Boolean `mask` or `missing`
entries for unmeasured cells. The likelihood and sample-size counts use
the measured cells. A masked training split needs at least two observed
groups, a measured response for every trait, and a positive observed
count for every Poisson or NB2 trait. A held split needs a measured response.
The held score subtracts the training Laplace log likelihood from the
joint log likelihood at the training estimates, including the fitted
Gaussian residual SD. A held score may be positive when a measured
held response uses a continuous density. Covariance source
directions that can absorb the Gaussian residual variance on the
measured cells make the fit ineligible.

For mixtures containing Gamma traits, supply markers from `Normal()`,
`Poisson()` and `Gamma()`, with at least two different families. Poisson
and Gamma use log means. Each Gamma trait needs positive finite measured
values and estimates its own shape, recorded in `shapes` in Gamma trait
order. Use replicated Gaussian measurements within groups to identify
the shared residual SD separately from the source variances. In blocked
CV, evaluate both likelihoods in the held score at the training fit's
Gamma shapes and, when present, the training fit's Gaussian residual SD.

Combine `NegativeBinomial(r, 0.5)` with `Normal()`, `Poisson()`, or both. A mixture of
`Normal()`, `Gamma()`, and `NegativeBinomial(r, 0.5)` estimates a Gaussian
residual SD and separate Gamma shapes and NB2 sizes in their trait orders.
This mixture can also contain Bernoulli traits with both outcomes observed
in the fitted data and in each blocked-CV training fold.
NB2 uses a log mean. With Normal traits, use replicated measurements to
identify the Gaussian residual SD separately from the source variances.
The NB2 marker supplies a starting size `r`. The model estimates a size
per NB2 trait, recorded in `sizes` in NB2 trait order.
Eligible sizes are strictly between `1e-6` and `10000`. Both likelihoods
used for each held score use the training fit's sizes and, when present,
the training fit's Gaussian residual SD.

`Ordinal()` uses an ordinal logit link by default or probit with
`link=ProbitLink()`. `OrdinalLogit()` uses the logit link. The structured
ordinal model supports information criteria and blocked CV for contiguous
measured integer codes `1:K` with at least two levels in each trait.
Use a Boolean `mask` or `missing` entries for unmeasured cells. It fits a
trait intercept, fixes the first cutpoint at zero, and estimates `K - 2`
positive successive spacings per trait. It uses the fixed link scale and
observed conditional curvature. The fitted thresholds are in `cutpoints`.
Correlated or replicated projections are required for each covariance
source. Ordinal `:blocked_cv` requires `site_groups` and whole-group folds.
Each fold needs at least two measured training groups and learns the category
map from the measured training responses. A measured held category outside
that map makes the fold ineligible. The score subtracts the measured training
Laplace log likelihood from the combined measured Laplace log likelihood at
the training fit. Both use the same fitted cutpoints and covariance parameters.

Use `DeltaLogNormal()` or `DeltaGamma()` for delta responses with
`predictor=:shared` (the default for structured Delta). Both parts share a trait
intercept and the two group effects. Occurrence uses a logit link. Positive
amounts use the standard lognormal or log-link Gamma density with one estimated
dispersion per trait. The fit's `dispersion` contains lognormal log-scale
standard deviations or Gamma shapes. Supply both an identity group source and
a distinct kernel source with one-hot projections matching the replicated
`site_groups`. Ranks zero and one keep both source trait diagonals. Use
`:aic`, `:bic`, or `:bic_sites` for information criteria. Pass a Boolean
`mask` or use `missing` to omit measurements from both parts. Measured
zeros contribute to occurrence. Cell BIC and site BIC count measured
cells and groups. For `:blocked_cv`, supply whole-group `folds`.
Each training split must contain replicated measured groups, zeros,
and at least two distinct positive amounts per trait. Each fold uses
its training fit's parameters to subtract the training Laplace log likelihood
from the joint Laplace log likelihood. Positive held log densities are valid.
Measured fold rows include counts of cells, groups and zeros. A failed
required fold withholds the winner.

For replicated Tweedie responses, use `GLLVModels.TweedieED(1.0, 1.5)`
or another interior power, with a log link and one estimated dispersion per
trait. The family marker supplies the fixed common power. The keyword `power`
can override it. Use `power_group=:species` to estimate one power per trait,
starting from the family marker's power. Supply the identity and kernel sources
on the same replicated `site_groups`, with both trait diagonals retained and
ranks zero or one. The fitted powers and dispersions are in `powers` and
`dispersion`. Use `:aic`, `:bic`, or `:bic_sites` for information criteria.
Pass a Boolean `mask` or use `missing` for unmeasured cells. A measured
zero contributes its Tweedie point mass. Cell BIC and site BIC count measured
cells and groups. For `:blocked_cv`, supply whole-group `folds`. Each training
split needs replicated measured groups and two distinct positive amounts per
trait. Each fold estimates its own dispersions and, when requested, powers
from the measured training data. Its score subtracts the training Laplace log
likelihood from the joint Laplace log likelihood at those training estimates.
Measured fold rows include cell, group and zero counts. Positive held log
densities are valid. A failed required fold withholds the winner.
"""
function select_lv(Y::AbstractMatrix{<:Union{Missing,Real}}, sources::AbstractVector{<:_RankSourceSpec};
                   ranks=nothing, criterion=:bic, max_candidates=nothing,
                   site_groups=nothing, kwargs...)
    _refuse_reml_route("select_lv", kwargs)
    criterion = _structured_rank_criterion(criterion)
    new_interface = ranks === nothing || ranks isa Tuple || ranks isa AbstractVector ||
        any(s -> s isa _AutoRankSource, sources)
    resolved, ranks = _normalize_rank_search(sources, ranks, size(Y, 1),
        max_candidates === nothing && new_interface ? 100 : max_candidates)
    if new_interface && site_groups === nothing
        site_groups = _shared_rank_groups(resolved)
        site_groups === nothing && criterion === :bic_sites &&
            throw(ArgumentError("supply site_groups for this criterion when sources lack a shared grouping"))
    end
    selection = _select_lv_resolved(Y, resolved; ranks, criterion, site_groups, kwargs...)
    new_interface || return selection
    source_terms = [(index=i, name=s.name, mode=s.mode,
                     fixed_rank=haskey(ranks, s.name) ? nothing : s.rank)
                    for (i, s) in enumerate(resolved)]
    bic_site_basis = site_groups === nothing ? :measurement_columns : :site_groups
    return (; selection..., source_terms, bic_site_basis)
end

struct _DefaultStructuredRankIterations end

function _select_lv_resolved(Y, sources; ranks, criterion, family=Normal(), N=nothing, folds=nothing,
                             site_groups=nothing, tie_atol=1e-8, mask=nothing,
                             X=nothing, coefficient_names=nothing, sigma_eps_fixed=nothing,
                             g_tol=family isa COMPoisson ? 2e-6 : 1e-6,
                             iterations=_DefaultStructuredRankIterations(),
                             optimizer=nothing, link=nothing, predictor=nothing,
                             power=nothing, power_group=nothing, gaussian_restarts::Bool=false,
                             nb1_restarts::Bool=false, count_restarts::Bool=false,
                             delta_restarts::Bool=false)
    default_iterations = iterations isa _DefaultStructuredRankIterations
    default_iterations && (iterations = family isa COMPoisson ? 110 : 500)
    size(Y, 1) > 0 && size(Y, 2) >= 2 ||
        throw(ArgumentError("structured rank selection requires traits and at least two sites"))
    tie_atol isa Real && !(tie_atol isa Bool) && isfinite(tie_atol) && tie_atol >= 0 ||
        throw(ArgumentError("tie_atol must be finite and nonnegative"))
    p, n = size(Y)
    if gaussian_restarts
        family isa Normal && criterion === :blocked_cv && optimizer === nothing &&
            iterations == 500 && X === nothing && sigma_eps_fixed !== nothing ||
            throw(ArgumentError("Gaussian kernel restarts require blocked CV with trait intercepts, fixed residual SD and default optimizer controls"))
        folds isa AbstractVector && !any(isnothing, folds) ||
            throw(ArgumentError("Gaussian kernel restarts require explicit non-nothing fold labels"))
        groups = _shared_rank_groups(sources)
        length(sources) == 2 && groups !== nothing && allunique(groups) &&
            (site_groups === nothing || allunique(site_groups)) &&
            all(s -> s.mode === :latent && s.unique && !s.common &&
                     (haskey(ranks, s.name) ? all(>(0), ranks[s.name]) : s.rank > 0),
                sources) ||
            throw(ArgumentError("Gaussian kernel restarts require two positive-rank latent sources with one measurement per shared group"))
        for source in sources
            haskey(ranks, source.name) && continue
            source.rank <= p || throw(ArgumentError("fixed rank for $(source.name) must be at most $p"))
            _check_structured_rank_coordinates(source, source.rank, p)
        end
    end
    delta_restarts && (nb1_restarts || count_restarts || gaussian_restarts) &&
        throw(ArgumentError("supply only one of delta_restarts and the other restart options"))
    if delta_restarts
        family isa DeltaGamma ||
            throw(ArgumentError("delta_restarts requires the DeltaGamma response family"))
        _check_delta_gamma_restarts(sources, ranks, criterion, mask, Y, optimizer, iterations, folds, site_groups)
    end
    nb1_restarts && count_restarts && throw(ArgumentError("supply either count_restarts or nb1_restarts, not both"))
    nb1_restarts && !(family isa NB1) && throw(ArgumentError("nb1_restarts requires the NB1 response family"))
    count_restarts && !(family isa Union{NB1,ZiNbinom2}) &&
        throw(ArgumentError("count_restarts requires the NB1 or zero-inflated NB2 response family"))
    nb1_restarts = nb1_restarts || (count_restarts && family isa NB1)
    zinb2_restarts = count_restarts && family isa ZiNbinom2
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, mask = mask, caller = "select_lv")
    if family isa COMPoisson
        return _select_compoisson_ranks(Y, sources; ranks, criterion, site_groups, folds, mask, tie_atol,
            X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer, link,
            predictor, power, power_group)
    end
    if family isa TweedieED
        return _select_tweedie_ranks(Y, sources, family; ranks, criterion, site_groups, tie_atol,
            mask, X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer, link,
            predictor, folds, power, power_group)
    end
    power === nothing && power_group === nothing ||
        throw(ArgumentError("power and power_group are available for structured Tweedie rank selection"))
    if family isa _DeltaRankFamily
        return _select_delta_ranks(Y, sources, family; ranks, criterion, site_groups, tie_atol,
            mask, X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer, link,
            predictor, folds, delta_restarts)
    end
    predictor === nothing ||
        throw(ArgumentError("predictor is available for structured Delta rank selection"))
    family isa AbstractVector && (family = _mixed_rank_response(family, p))
    family isa Union{Normal,Lognormal,_LaplaceRankFamily,_ZIRankFamily,_HurdleRankFamily,Ordinal,OrdinalLogit} ||
        throw(ArgumentError("Named rank selection cannot score $(nameof(typeof(family))) by $criterion. " *
            "Structured rank selection supports Gaussian, Lognormal, Poisson, censored, truncated, hurdle or zero-inflated Poisson, " *
            "binomial, NB2, truncated, hurdle or zero-inflated NB2, NB1, Gamma, Exponential, Beta, " *
            "hurdle Beta, beta-binomial, Student-t, ordinal, and the documented mixed response models."))
    ordinal = family isa Union{Ordinal,OrdinalLogit}
    binomial = family isa Binomial
    zero_inflated = family isa _ZIRankFamily
    zib = family isa ZiBinomial
    hurdle = family isa _HurdleRankFamily
    exponential = family isa Exponential
    if hurdle && link !== nothing
        links = family isa BetaHurdle ? "logit occurrence and positive-mean links" :
                                       "a logit occurrence link and a log count link"
        throw(ArgumentError("structured $(_hurdle_rank_label(family)) uses $links"))
    end
    !(ordinal || binomial || zero_inflated || exponential) && link !== nothing &&
        throw(ArgumentError("link is available for structured ordinal, binomial, zero-inflated or Exponential rank selection"))
    exponential && !(link isa Union{Nothing,LogLink}) &&
        throw(ArgumentError("structured Exponential rank selection supports LogLink"))
    zero_inflated && link !== nothing && _zi_check_link(family, link)
    zero_inflated && criterion === :blocked_cv && site_groups === nothing &&
        throw(ArgumentError("structured $(_zip_rank_description(family)) blocked CV requires site_groups for the measurement columns"))
    hurdle && criterion === :blocked_cv && site_groups === nothing &&
        throw(ArgumentError("structured $(_hurdle_rank_label(family)) blocked CV requires site_groups for the measurement columns"))
    binomial && !(link isa Union{Nothing,LogitLink,_NoncanonicalBinomialRankLink}) &&
        throw(ArgumentError("structured binomial rank selection supports LogitLink, ProbitLink or CLogLogLink"))
    binomial_link = binomial && link isa _NoncanonicalBinomialRankLink ? link : nothing
    ordinal && criterion === :blocked_cv && site_groups === nothing &&
        throw(ArgumentError("structured ordinal blocked CV requires site_groups for the measurement columns"))
    mixed = family isa _MixedRankResponse
    if mixed && sigma_eps_fixed !== nothing
        message = any(family.gaussian) ? "mixed rank selection requires an estimated Gaussian residual SD" :
                  "this response mixture has no Gaussian residual SD"
        throw(ArgumentError(message))
    end
    betabinomial = family isa BetaBinom
    censored = family isa CensoredPoisson
    resolved_mask = if censored
        _censored_poisson_rank_mask(Y, N, mask)
    elseif betabinomial
        _beta_binomial_rank_mask(Y, N, mask)
    elseif zib
        _zib_rank_mask(Y, N, mask)
    elseif binomial_link !== nothing
        _binomial_rank_mask(Y, N, mask)
    else
        _derive_obs_mask(mask, Y; caller="structured rank selection")
    end
    masked = resolved_mask !== nothing && !all(resolved_mask)
    if nb1_restarts || zinb2_restarts
        count_label = zinb2_restarts ? "Zero-inflated NB2" : "NB1"
        criterion === :blocked_cv && masked && X === nothing &&
            optimizer === nothing && iterations >= 3 && folds isa AbstractVector &&
            !any(isnothing, folds) || throw(ArgumentError(
                "$count_label restarts require masked blocked CV, explicit folds, trait intercepts and a default optimizer"))
        partition = _count_site_partition(sources)
        p >= 2 && length(sources) == 2 && partition !== nothing && length(unique(partition)) < n &&
            site_groups isa AbstractVector && length(site_groups) == n &&
            length(Set(zip(partition, site_groups))) == length(unique(partition)) == length(unique(site_groups)) &&
            all(s -> (s.mode === :indep || s.mode === :latent && s.unique) && !s.common &&
                     haskey(ranks, s.name) && all(in((0, 1)), ranks[s.name]), sources) ||
            throw(ArgumentError("$count_label restarts require two rank-zero/one kernels sharing repeated site groups"))
        if zinb2_restarts
            (!isdiag(sources[1].covariance) && isdiag(sources[2].covariance) &&
             all(isone, diag(sources[2].covariance))) ||
                throw(ArgumentError("Zero-inflated NB2 restarts require the relatedness source first and the identity source second"))
        end
    end
    repeated_gaussian = family isa Normal && site_groups isa AbstractVector && !allunique(site_groups)
    masked_gaussian_cv = (masked || repeated_gaussian) && family isa Normal && criterion === :blocked_cv
    observed_units = masked ? vec(any(resolved_mask; dims=1)) : trues(n)
    sites = count(observed_units)
    lognormal = family isa Lognormal
    poisson = family isa Poisson
    truncated = family isa TruncatedPoisson
    grouped_poisson = truncated || censored
    poisson_label = censored ? "Right-censored Poisson" : "Zero-truncated Poisson"
    nb2 = family isa NegativeBinomial
    truncated_nb2 = family isa TruncatedNegBin2
    nb1 = family isa NB1
    gamma = family isa Gamma
    beta = family isa Beta
    student = family isa StudentTFamily
    dispersed_cv = nb2 || truncated_nb2 || nb1 || gamma || exponential || beta || betabinomial || student || mixed
    if criterion === :blocked_cv && (dispersed_cv || binomial || grouped_poisson) && site_groups === nothing
        label = binomial ? "binomial" : grouped_poisson ? poisson_label : _structured_dispersed_cv_label(family)
        throw(ArgumentError("$label blocked CV requires site_groups for the measurement columns"))
    end
    if site_groups !== nothing
        criterion === :blocked_cv && !(family isa Normal || lognormal || poisson || grouped_poisson || dispersed_cv || binomial || ordinal || zero_inflated || hurdle) &&
            throw(ArgumentError("site_groups specifies the sample size for site-based BIC"))
        site_groups isa AbstractVector && length(site_groups) == n &&
            all(_valid_structured_group_label, site_groups) ||
            throw(ArgumentError("supply one site group label per measurement column, excluding missing and NaN"))
        sites = length(unique(site_groups[observed_units]))
        sites >= 2 || throw(ArgumentError("supply at least two distinct site groups"))
    end
    repeated_poisson_cv = criterion === :blocked_cv && poisson && site_groups !== nothing && !allunique(site_groups)
    all(source -> size(source.projection, 1) == n, sources) ||
        throw(DimensionMismatch("source projection rows must equal Y's unit count"))
    if family isa Normal && criterion === :blocked_cv && !masked && !repeated_gaussian && !isempty(sources)
        projections = hcat((source.projection for source in sources)...)
        allunique(eachrow(projections)) || throw(ArgumentError(
            "Gaussian blocked CV requires site_groups for repeated source projections. " *
            "Give columns with matching source projections the same group label."))
    end
    if hurdle
        label = _hurdle_rank_label(family)
        X === nothing && coefficient_names === nothing || throw(ArgumentError(
            "structured $label uses one intercept per trait in each component"))
        N === nothing && sigma_eps_fixed === nothing || throw(ArgumentError(
            "structured $label uses neither trial counts nor a Gaussian residual scale"))
        measured = resolved_mask === nothing ? trues(size(Y)) : resolved_mask
        return _select_hurdle_ranks(family, Y, measured, sources; ranks, criterion, site_groups,
            sites, tie_atol, folds, g_tol, iterations, optimizer)
    end
    if ordinal
        X === nothing && coefficient_names === nothing ||
            throw(ArgumentError("structured ordinal rank selection uses a separate intercept per trait"))
        N === nothing && sigma_eps_fixed === nothing ||
            throw(ArgumentError("structured ordinal responses use the fixed link scale and no trial counts"))
        ordinal_link = link === nothing ? default_link(family) : link
        ordinal_link isa Union{LogitLink,ProbitLink} ||
            throw(ArgumentError("structured ordinal rank selection supports LogitLink or ProbitLink"))
        family isa OrdinalLogit && _check_ordinal_logit_link((; link=ordinal_link))
        ordinal_mask = masked ? resolved_mask : nothing
        return _select_ordinal_ranks(Y, ordinal_mask, sources, ordinal_link;
            ranks, criterion, folds, site_groups, sites, tie_atol, g_tol, iterations, optimizer)
    end
    if (masked || repeated_poisson_cv || repeated_gaussian) && !zero_inflated
        if poisson || censored || truncated || nb1 || nb2 || truncated_nb2 || gamma || exponential || beta || betabinomial || student || mixed || binomial
            measured = masked ? resolved_mask : trues(size(Y))
            return _select_masked_canonical_ranks(family, Y, measured, sources; ranks, criterion,
                site_groups, sites, tie_atol, folds, N, X, coefficient_names, sigma_eps_fixed, g_tol, iterations,
                optimizer, binomial_link, nb1_restarts)
        end
        (family isa Normal || lognormal) ||
            throw(ArgumentError("structured observation masks are unavailable for this response family"))
        criterion === :blocked_cv || folds === nothing ||
            throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
        N === nothing || throw(ArgumentError("trial counts N require a binomial response"))
        sites >= 2 || throw(ArgumentError("structured observation masks require at least two observed sites"))
        measured = masked ? resolved_mask : trues(size(Y))
        _check_every_trait_observed(measured, Y)
        lognormal || _check_response_support(:finite, Y, measured; caller="structured Gaussian rank selection")
        g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
            throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
        if lognormal
            return _select_masked_lognormal(Y, resolved_mask, sources, ranks, criterion, folds, site_groups, sites,
                tie_atol; X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer)
        end
        if masked_gaussian_cv
            return _select_masked_gaussian_cv(Y, measured, sources, ranks, folds, site_groups, tie_atol;
                X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer, gaussian_restarts)
        end
        function fit_observed(candidate)
            fit = _fit_masked_gaussian_rank(Y, measured, candidate;
                X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer, analytic_gradient=repeated_gaussian)
            if masked && !repeated_gaussian && default_iterations && optimizer === nothing &&
               fit.stopping_reason === :iteration_limit
                retry = try
                    _fit_masked_gaussian_rank(Y, measured, candidate;
                        X, coefficient_names, sigma_eps_fixed, g_tol, iterations,
                        optimizer=Optim.BFGS(linesearch=Optim.LineSearches.BackTracking()))
                catch err
                    err isa Union{PosDefException,SingularException,DomainError} || rethrow()
                    nothing
                end
                if retry !== nothing && retry.converged && retry.loglik >= fit.loglik - 1e-8
                    return retry
                end
            end
            return fit
        end
        result = _select_structured_ranks(fit_observed, sources, ranks;
                                          ntraits=p, cells=count(measured), sites, criterion, tie_atol)
        return merge(result, (; observation_mask=copy(measured)))
    end
    if !masked
        all(isfinite, Y) ||
            throw(ArgumentError("structured rank selection requires finite observed responses"))
        Y = eltype(Y) <: Real ? Y : Matrix{Float64}(Y)
    end
    if zero_inflated
        X === nothing && coefficient_names === nothing ||
            throw(ArgumentError("structured $(_zip_rank_description(family)) rank selection uses count and structural-zero intercepts per trait"))
        if zib
            sigma_eps_fixed === nothing ||
                throw(ArgumentError("structured zero-inflated binomial responses use no Gaussian residual scale"))
        elseif N !== nothing || sigma_eps_fixed !== nothing
            throw(ArgumentError("structured $(_zip_rank_description(family)) responses use no trial counts or Gaussian residual scale"))
        end
        zip_mask = masked ? resolved_mask : nothing
        measured = masked ? _zip_rank_observed(Y, zip_mask; family, trials=N) : nothing
        trials = masked ? N : _zip_rank_validate(Y; family, trials=N)
        fit_zip(data, candidate, fit_trials=nothing, fit_mask=nothing) =
            _fit_zip_rank_sources(data, candidate; g_tol, iterations, optimizer, family,
                                  trials=fit_trials, mask=fit_mask)
        zip_restart_attempts = zinb2_restarts ? NamedTuple[] : nothing
        restart_cell(candidate) = zinb2_restarts && Tuple(s.rank for s in candidate) == (1, 0)
        function fit_zip_selected(data, candidate, fit_trials, fit_mask, fold)
            restart_cell(candidate) || return fit_zip(data, candidate, fit_trials, fit_mask)
            starts = _count_training_pc_loadings(data, fit_mask, candidate)
            fit_start(loading, budget, remaining) = _fit_zip_rank_sources(data, candidate;
                g_tol, iterations=budget, optimizer, family, trials=fit_trials, mask=fit_mask,
                loading, iteration_limit=remaining)
            function check_fit(fit)
                fit.converged || return "zero-inflated NB2 training fit did not converge: gradient $(fit.gradient_norm)"
                nobs(fit) == count(fit_mask) && dof(fit) == _zip_rank_nparams(family, candidate, p) ||
                    return "zero-inflated NB2 restart returned an invalid observation or parameter count"
                return _zinb2_rank_diagnostic(fit, candidate)
            end
            return _choose_count_restart(fit_start, check_fit, starts, (:pc1, :pc2),
                iterations, zip_restart_attempts, fold, "zero-inflated NB2")
        end
        refit_zip(candidate) = zinb2_restarts ? fit_zip_selected(Y, candidate, trials, zip_mask, :refit) :
            fit_zip(Y, candidate, trials, zip_mask)
        diagnostic = zib ? _zib_rank_diagnostic :
            family isa ZiNbinom2 ? _zinb2_rank_diagnostic : _zip_rank_diagnostic
        result = if criterion === :blocked_cv
            function counts_zip(training)
                train = in.(measured.units, Ref(BitSet(training)))
                metadata = (; n_train=count(train), n_held=count(!, train),
                    groups_train=length(unique(site_groups[measured.units[train]])),
                    groups_held=length(unique(site_groups[measured.units[.!train]])))
                zib || return metadata
                return (; metadata..., trials_train=sum(Int128, measured.trials[train]; init=Int128(0)),
                    trials_held=sum(Int128, measured.trials[.!train]; init=Int128(0)),
                    successes_train=sum(Int128, measured.y[train]; init=Int128(0)),
                    successes_held=sum(Int128, measured.y[.!train]; init=Int128(0)))
            end
            function evaluate_zip(candidate, training)
                groups_train = masked ? counts_zip(training).groups_train : length(unique(site_groups[training]))
                groups_train >= 2 ||
                    error("each $(_zip_rank_name(family)) training fold requires at least two observed groups")
                callback = if restart_cell(candidate)
                    fold = folds[first(setdiff(eachindex(folds), training))]
                    (data, sources, fit_trials, fit_mask) ->
                        fit_zip_selected(data, sources, fit_trials, fit_mask, fold)
                else
                    fit_zip
                end
                return _structured_zip_cv_score(Y, training, candidate, callback; family, trials, mask=zip_mask)
            end
            _structured_blocked_grid(evaluate_zip, refit_zip, sources, ranks, folds, p, n, tie_atol;
                groups=site_groups, check_refit=diagnostic, fold_counts=masked ? counts_zip : Returns((;)))
        else
            folds === nothing || throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
            cells = masked ? length(measured.cells) : length(Y)
            _select_structured_ranks(refit_zip, sources, ranks;
                                     ntraits=p, cells, sites, criterion, tie_atol, check_fit=diagnostic)
        end
        masked || return result
        result = merge(result, (; observation_mask=copy(zip_mask)))
        zinb2_restarts && return merge(result, (; restart_attempts=zip_restart_attempts))
        zib || return result
        return merge(result, (; observed_trials=sum(Int128, measured.trials),
                              observed_successes=sum(Int128, measured.y)))
    end
    if family isa _LaplaceRankFamily
        criterion === :blocked_cv && !(poisson || grouped_poisson || dispersed_cv || binomial) &&
            throw(ArgumentError("structured blocked CV requires Gaussian, Lognormal, Poisson, zero-truncated or right-censored Poisson, NB2, zero-truncated NB2, NB1, Gamma, Exponential, Beta, binomial, beta-binomial, Student-t or a supported response mixture"))
        criterion === :blocked_cv || folds === nothing ||
            throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
        sigma_eps_fixed === nothing || throw(ArgumentError("non-Gaussian rank selection has no Gaussian residual SD"))
        coefficient_names === nothing || throw(ArgumentError("coefficient names are unavailable for these non-Gaussian fits"))
        N = binomial && N === nothing ? ones(Int, size(Y)) : N
        if binomial_link !== nothing && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; require_both_outcomes=false)
        elseif binomial && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; allow_constant_bernoulli=true)
        elseif (truncated || truncated_nb2) && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; check_above_one=false)
        elseif nb1 && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; require_positive_trait=false)
        elseif censored && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; check_trait_support=false)
        elseif betabinomial && criterion === :blocked_cv
            _laplace_rank_trials(family, Y, N; require_both_outcomes=false)
        else
            _laplace_rank_trials(family, Y, N)
        end
        bernoulli = binomial && all(isone, N)
        nb2_predictive = nb2 && criterion === :blocked_cv
        beta_predictive = (beta || betabinomial) && criterion === :blocked_cv
        roundoff_psd = criterion === :blocked_cv || family isa Union{Poisson,CensoredPoisson,TruncatedPoisson,Exponential} || bernoulli
        fit_laplace(candidate) =
            _fit_laplace_rank_sources(Y; sources=candidate, family, N, X, g_tol, iterations, optimizer, nb2_predictive,
                                      allow_roundoff_psd=roundoff_psd, beta_predictive, binomial_link)
        if criterion === :blocked_cv
            design = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
            if binomial_link !== nothing
                fit_binomial(data, trials, candidate, mean_design) =
                    _fit_laplace_rank_sources(data; sources=candidate, X=mean_design,
                                              family, N=trials, g_tol, iterations, optimizer, binomial_link)
                function evaluate_binomial(candidate, training)
                    length(unique(site_groups[training])) >= 2 ||
                        error("each binomial training fold requires at least two groups")
                    return _structured_binomial_cv_score(Y, N, design, training, candidate,
                                                         binomial_link, fit_binomial)
                end
                check_binomial_refit(fit, candidate) =
                    bernoulli ? _bernoulli_rank_diagnostic(fit, Y, candidate, X) : nothing
                return _structured_blocked_grid(evaluate_binomial, fit_laplace, sources, ranks, folds, p, n, tie_atol;
                                                groups=site_groups, check_refit=check_binomial_refit)
            end
            if binomial || censored
                warm = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
                function fit_observations(data, counts_or_limits, candidate, mean_design)
                    fit = _fit_laplace_rank_sources(data; N=counts_or_limits, sources=candidate, X=mean_design,
                                              family, g_tol, iterations, optimizer, warm_optimizer=warm,
                                              allow_roundoff_psd=true)
                    censored && nobs(fit) != length(data) &&
                        error("right-censored Poisson fit returned the wrong observation count")
                    if bernoulli
                        diagnostic = _bernoulli_rank_diagnostic(fit, data, candidate, mean_design)
                        diagnostic === nothing || error(diagnostic)
                    end
                    return fit
                end
                function evaluate_observations(candidate, training)
                    label = binomial ? "binomial" : "right-censored Poisson"
                    length(unique(site_groups[training])) >= 2 ||
                        error("each $label training fold requires at least two groups")
                    return _structured_canonical_cv_score(Y, N, design, training, candidate, family, fit_observations)
                end
                return _structured_blocked_grid(evaluate_observations, candidates -> fit_observations(Y, N, candidates, design),
                                                sources, ranks, folds, p, n, tie_atol; groups=site_groups)
            end
            if dispersed_cv
                fit_dispersed_training(data, candidate, train_design; N=nothing) =
                    _fit_structured_dispersed_cv(data, candidate, train_design, family, g_tol, iterations, optimizer; N)
                function evaluate_dispersed(candidate, training)
                    if !nb2 && length(unique(site_groups[training])) < 2
                        label = _structured_dispersed_cv_label(family)
                        error("each $label training fold requires at least two groups")
                    end
                    return _structured_dispersed_cv_score(Y, design, training, candidate, fit_dispersed_training, family; N)
                end
                check_refit(fit, candidate) = truncated_nb2 ?
                    _truncnb2_rank_diagnostic(fit, Y, candidate, X) : _structured_dispersed_cv_diagnostic(family, fit, p, Y)
                function measured_counts(training)
                    groups_train = length(unique(site_groups[training]))
                    return (; n_train=p*length(training), n_held=p*(n-length(training)),
                            groups_train, groups_held=sites-groups_train)
                end
                record_counts = nb1 || exponential || (mixed && !isempty(family.dispersion_start))
                return _structured_blocked_grid(evaluate_dispersed, fit_laplace, sources, ranks, folds, p, n, tie_atol;
                    groups=site_groups, check_refit, fold_counts=record_counts ? measured_counts : Returns((;)))
            end
            fit_poisson_training(data, candidate, train_design) =
                _fit_structured_poisson_cv(data, candidate, train_design, family, g_tol, iterations, optimizer)
            function evaluate_poisson(candidate, training)
                truncated && length(unique(site_groups[training])) < 2 &&
                    error("each zero-truncated Poisson training fold requires at least two groups")
                return _structured_poisson_cv_score(Y, design, training, candidate, fit_poisson_training; family)
            end
            return _structured_blocked_grid(evaluate_poisson, fit_laplace, sources, ranks, folds, p, n, tie_atol;
                                            groups=site_groups)
        end
        check_fit = if family isa NegativeBinomial
            (fit, _) -> _nb2_rank_diagnostic(fit, p)
        elseif family isa TruncatedNegBin2
            (fit, candidate) -> _truncnb2_rank_diagnostic(fit, Y, candidate, X)
        elseif family isa NB1
            (fit, _) -> _nb1_rank_diagnostic(fit, p)
        elseif family isa Gamma
            (fit, _) -> _gamma_rank_diagnostic(fit, p)
        elseif mixed && !isempty(family.dispersion_start)
            (fit, _) -> _structured_dispersed_cv_diagnostic(family, fit, p)
        elseif family isa Beta
            (fit, _) -> _beta_rank_diagnostic(fit, p)
        elseif family isa BetaBinom
            (fit, _) -> _betabinomial_rank_diagnostic(fit, p)
        elseif family isa StudentTFamily
            spread = vec(std(Float64.(Y); dims=2))
            (fit, _) -> _student_rank_diagnostic(fit, spread, family)
        elseif bernoulli
            (fit, candidate) -> _bernoulli_rank_diagnostic(fit, Y, candidate, X)
        else
            Returns(nothing)
        end
        return _select_structured_ranks(fit_laplace, sources, ranks;
                                       ntraits=p, cells=length(Y), sites, criterion, tie_atol, check_fit)
    end
    N === nothing || throw(ArgumentError("trial counts N require a binomial response"))
    model_data = if lognormal
        all(>(0), Y) || throw(ArgumentError("Lognormal rank fitting requires strictly positive responses"))
        log_data = Float64.(log.(Y))
        all(isfinite, log_data) || throw(ArgumentError("log responses exceed Float64 range"))
        log_data
    else
        Y
    end
    restart_attempts = gaussian_restarts ? NamedTuple[] : nothing
    function fit_candidate(data, candidate, design, method=optimizer; fold=nothing)
        if gaussian_restarts
            return _rank_gaussian_restart_fit!(restart_attempts, data, nothing, candidate;
                                               coefficient_names, sigma_eps_fixed, g_tol, fold, iterations)
        end
        if lognormal && sigma_eps_fixed === nothing
            aliased = findfirst(source -> _source_aliases_shared_residual(source, p), candidate)
            aliased === nothing || throw(ArgumentError(
                "Lognormal residual variance is confounded with source $(candidate[aliased].name); supply sigma_eps_fixed"))
        end
        return fit_gaussian_sources(data; sources=candidate, X=design, coefficient_names,
                                    sigma_eps_fixed, g_tol, iterations, optimizer=method)
    end
    cv_optimizer = if criterion === :blocked_cv && lognormal && optimizer === nothing
        Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    else
        optimizer
    end
    function refit(candidate)
        retry = criterion === :blocked_cv && lognormal && optimizer === nothing
        fit = try
            fit_candidate(model_data, candidate, X, optimizer)
        catch err
            retry && err isa AssertionError || rethrow()
            nothing
        end
        if retry && (fit === nothing || !fit.converged)
            fit = fit_candidate(model_data, candidate, X, cv_optimizer)
        end
        return lognormal ? LognormalSourcesFit(fit, sum(model_data)) : fit
    end
    check_fit = lognormal ? _lognormal_rank_diagnostic : Returns(nothing)
    if criterion === :blocked_cv
        design = X === nothing ? nothing : _source_mean_design(X, p, n)
        function fit_training(data, candidate, design)
            first = fit_candidate(data, candidate, design, cv_optimizer)
            if optimizer === nothing && !first.converged
                return fit_candidate(data, candidate, design, Optim.BFGS())
            end
            return first
        end
        function evaluate(candidate, training)
            gaussian_restarts || return _structured_cv_score(
                model_data, design, training, candidate, fit_training; lognormal)
            fold = first(folds[setdiff(eachindex(folds), training)])
            fit_fold(data, sources, X) = fit_candidate(data, sources, X; fold)
            return _structured_cv_score(model_data, design, training, candidate, fit_fold; lognormal)
        end
        result = _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
                                          groups=site_groups, check_refit=(fit, _) -> check_fit(fit))
        return gaussian_restarts ? (; result..., restart_attempts) : result
    end
    folds === nothing || throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    return _select_structured_ranks(refit, sources, ranks;
                                   ntraits=p, cells=length(Y), sites,
                                   criterion, tie_atol, check_fit=(fit, _) -> check_fit(fit))
end

"""
    fit_gllvm(Y, sources; ranks=nothing, criterion=:bic, return_selection=false, kwargs...)

Choose ranks for the named covariance sources with [`select_lv`](@ref) and
return the selected fit. Supply `ranks` or mark sources with `auto_rank`.
Set `return_selection=true` to return both the fit and selection. If selection
finds no eligible rank combination or the full-data refit fails, return
`nothing`. The information log includes the full selector result under
`selection`, including failed attempts and provisional status.
"""
function fit_gllvm(Y::AbstractMatrix{<:Union{Missing,Real}}, sources::AbstractVector{<:_RankSourceSpec};
                   ranks=nothing, criterion=:bic, return_selection::Bool=false, kwargs...)
    _refuse_reml_route("fit_gllvm", kwargs)
    selection = select_lv(Y, sources; ranks, criterion, kwargs...)
    criterion = selection.criterion
    best = selection.best
    message = if best === nothing
        "fit_gllvm: no eligible structured rank combination by $criterion."
    elseif best.fit === nothing
        "fit_gllvm: chose structured ranks $(best.ranks) by $criterion. The full-data refit failed."
    elseif selection.provisional
        "fit_gllvm: provisionally chose structured ranks $(best.ranks) by $criterion."
    else
        "fit_gllvm: chose structured ranks $(best.ranks) by $criterion."
    end
    @info message selection
    fit = best === nothing ? nothing : best.fit
    return return_selection ? (; fit, selection) : fit
end

function _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
                                  groups=nothing, check_refit=Returns(nothing), fold_counts=Returns((;)))
    folds isa AbstractVector && length(folds) == n && all(_valid_structured_group_label, folds) ||
        throw(ArgumentError("supply one fold label per measurement unit, excluding missing and NaN"))
    if groups !== nothing
        fold_by_group = Dict{eltype(groups),eltype(folds)}()
        for (group, fold) in zip(groups, folds)
            isequal(get!(fold_by_group, group, fold), fold) ||
                throw(ArgumentError("measurement group $group belongs to more than one fold"))
        end
    end
    labels = unique(folds)
    training = [findall(x -> !isequal(x, label), folds) for label in labels]
    length(labels) >= 2 && all(units -> length(units) >= 2, training) ||
        throw(ArgumentError("supply at least two folds, each retaining at least two training units"))
    selected, grid = _structured_rank_grid(sources, ranks, p)
    attempts = map(grid) do candidate
        configuration = NamedTuple{Tuple(selected)}(candidate)
        candidate_sources = _structured_candidate_sources(sources, configuration)
        scores = map(eachindex(labels)) do j
            fold = labels[j]
            counts = fold_counts(training[j])
            try
                value = evaluate(candidate_sources, training[j])
                isfinite(value) || error("prediction score is not finite")
                return (; fold, log_score=value, message=nothing, counts...)
            catch err
                err isa InterruptException && rethrow()
                return (; fold, log_score=missing, message=sprint(showerror, err), counts...)
            end
        end
        loss = -sum(row -> row.log_score, scores)
        ok = !ismissing(loss) && isfinite(loss)
        return (; ranks=configuration, folds=scores, status=ok ? :ok : :incomplete,
                blocked_cv=ok ? loss : missing)
    end
    criterion = :blocked_cv
    complete = all(row -> row.status === :ok, attempts)
    base = (; attempts, criterion, complete, provisional=false)
    complete || return (; base..., best=nothing, ties=empty(attempts), refit_message=nothing)
    score = minimum(row -> row.blocked_cv, attempts)
    ties = filter(row -> row.blocked_cv - score <= tie_atol, attempts)
    best = argmin(row -> (sum(values(row.ranks)), Tuple(row.ranks)), ties)
    fit, refit_message = try
        selected_sources = _structured_candidate_sources(sources, best.ranks)
        result = refit(selected_sources)
        result.converged || error("full-data refit did not converge")
        diagnostic = check_refit(result, selected_sources)
        diagnostic === nothing || error(diagnostic)
        result, nothing
    catch err
        err isa InterruptException && rethrow()
        nothing, sprint(showerror, err)
    end
    return (; base..., best=(; best..., fit), ties, refit_message)
end

function _structured_normal_score(covariance, centered)
    lower = cholesky(Symmetric(covariance)).L
    whitened = lower \ centered
    return -(length(centered) * log(2pi) + 2sum(log, diag(lower)) + sum(abs2, whitened)) / 2
end

function _structured_training_sources(sources, training)
    return map(sources) do source
        rank = source.mode === :latent ? source.rank : nothing
        SourceCovariance(source.covariance, source.projection[training, :];
                         source.name, source.mode, rank, source.unique, source.common)
    end
end

function _structured_cv_covariance(sources, covariances, nobs; residual_variance=0.0)
    covariance = Matrix{Float64}(I, nobs, nobs) .* residual_variance
    for (source, trait_covariance) in zip(sources, covariances)
        projected = source.projection * source.covariance * source.projection'
        covariance .+= kron(projected, trait_covariance)
    end
    return covariance
end

function _select_masked_gaussian_cv(Y, mask, sources, ranks, folds, site_groups, tie_atol;
                                    X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer,
                                    gaussian_restarts=false)
    p, n = size(Y)
    groups = site_groups === nothing ? (1:n) : site_groups
    repeated = !allunique(groups)
    if !isempty(sources)
        projections = hcat((s.projection for s in sources)...)
        first_row = Dict{eltype(groups),Int}()
        for (row, group) in enumerate(groups)
            first = get!(first_row, group, row)
            view(projections, row, :) == view(projections, first, :) ||
                throw(ArgumentError("masked Gaussian blocked CV requires one measurement column per unit or matching source projections within each site group"))
        end
        length(unique(eachrow(projections))) == length(first_row) ||
            throw(ArgumentError("masked Gaussian blocked CV requires one measurement column per unit unless site_groups identifies the shared projections"))
    end
    design = X === nothing ? nothing : _source_mean_design(X, p, n)
    observed_units = vec(any(mask; dims=1))
    total_groups = length(unique(groups[observed_units]))
    function counts(training)
        n_train = count(view(mask, :, training))
        groups_train = length(unique(groups[training[observed_units[training]]]))
        return (; n_train, n_held=count(mask)-n_train,
                groups_train, groups_held=total_groups-groups_train)
    end
    restart_attempts = gaussian_restarts ? NamedTuple[] : nothing
    function fit_candidate(data, cells, candidate, X, method; fold=nothing)
        if gaussian_restarts
            return _rank_gaussian_restart_fit!(restart_attempts, data, cells, candidate;
                                               coefficient_names, sigma_eps_fixed, g_tol, fold, iterations)
        end
        return _fit_masked_gaussian_rank(data, cells, candidate;
            X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer=method,
            analytic_gradient=repeated)
    end
    function fit_training(data, cells, candidate, X)
        fit = fit_candidate(data, cells, candidate, X, optimizer)
        if optimizer === nothing && iterations > 0 && !fit.converged
            return fit_candidate(data, cells, candidate, X, Optim.BFGS())
        end
        return fit
    end
    function evaluate(candidate, training)
        counts(training).groups_train >= 2 || error("masked Gaussian training fold requires at least two observed units")
        gaussian_restarts || return _structured_masked_gaussian_cv_point(
            Y, mask, design, training, candidate, fit_training).held_score
        fold = first(folds[setdiff(eachindex(folds), training)])
        fit_fold(data, cells, sources, X) = fit_candidate(data, cells, sources, X, optimizer; fold)
        return _structured_masked_gaussian_cv_point(Y, mask, design, training, candidate, fit_fold).held_score
    end
    refit(candidate) = fit_candidate(Y, mask, candidate, design, optimizer)
    result = _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
                                      groups=site_groups, fold_counts=counts)
    return gaussian_restarts ? (; result..., observation_mask=copy(mask), restart_attempts) :
           (; result..., observation_mask=copy(mask))
end

function _select_masked_lognormal(Y, mask, sources, ranks, criterion, folds, groups, sites, tie_atol;
                                  X, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer)
    _check_response_support(:positive, Y, mask; caller="structured Lognormal rank selection")
    logs = Float64.(log.(Y[mask]))
    all(isfinite, logs) || throw(ArgumentError("log responses exceed Float64 range"))
    model_data = zeros(size(Y))
    model_data[mask] = logs
    p, n = size(Y)
    blocked = criterion === :blocked_cv
    blocked && groups === nothing &&
        throw(ArgumentError("masked Lognormal blocked CV requires site_groups for the measurement columns"))
    design = X === nothing ? nothing : _source_mean_design(X, p, n)
    fit_candidate(data, cells, candidate, mean_design, method) = _fit_masked_gaussian_rank(data, cells, candidate;
        X=mean_design, coefficient_names, sigma_eps_fixed, g_tol, iterations, optimizer=method)
    function fit_training(data, cells, candidate, mean_design)
        fit = fit_candidate(data, cells, candidate, mean_design, optimizer)
        if optimizer === nothing && iterations > 0 && !fit.converged
            return fit_candidate(data, cells, candidate, mean_design, Optim.BFGS())
        end
        return fit
    end
    function refit(candidate)
        fit = blocked ? fit_training(model_data, mask, candidate, design) :
              fit_candidate(model_data, mask, candidate, design, optimizer)
        return LognormalSourcesFit(fit, sum(logs))
    end
    check_fit(fit, _) = _lognormal_rank_diagnostic(fit)
    result = if blocked
        observed_units = vec(any(mask; dims=1))
        function counts(training)
            n_train = count(view(mask, :, training))
            groups_train = length(unique(groups[training[observed_units[training]]]))
            return (; n_train, n_held=length(logs)-n_train,
                    groups_train, groups_held=sites-groups_train)
        end
        function evaluate(candidate, training)
            counts(training).groups_train >= 2 ||
                error("masked Lognormal training fold requires at least two observed groups")
            return _structured_masked_gaussian_cv_point(model_data, mask, design, training, candidate, fit_training;
                                                         lognormal=true).held_score
        end
        _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
                                  groups, fold_counts=counts, check_refit=check_fit)
    else
        _select_structured_ranks(refit, sources, ranks;
                                 ntraits=p, cells=length(logs), sites, criterion, tie_atol, check_fit)
    end
    return merge(result, (; observation_mask=copy(mask)))
end

function _structured_masked_gaussian_cv_point(Y, mask, design, training, sources, fit_candidate; lognormal=false)
    label = lognormal ? "masked Lognormal" : "masked Gaussian"
    p, n = size(Y)
    cells = findall(vec(mask))
    units, traits = cld.(cells, p), mod1.(cells, p)
    training_rows = findall(in(BitSet(training)), units)
    length(training_rows) < length(cells) || error("$label fold has no observed held responses")
    columns = vec(reshape(1:length(Y), p, n)[:, training])
    training_design = design === nothing ? nothing : design[columns, :]
    training_data, training_mask = Y[:, training], mask[:, training]
    _check_every_trait_observed(training_mask, training_data)
    fit = fit_candidate(training_data, training_mask, _structured_training_sources(sources, training), training_design)
    fit.converged || error("$label training fit did not converge: $(fit.stopping_reason), gradient $(fit.gradient_norm)")
    nobs(fit) == length(training_rows) || error("$label training fit returned the wrong observation count")
    if lognormal
        diagnostic = _lognormal_rank_diagnostic(fit)
        diagnostic === nothing || error(diagnostic)
    end

    projected = [s.projection * s.covariance * s.projection' for s in sources]
    covariance = _masked_canonical_rank_covariance(projected, fit.trait_covariances, (; units, traits))
    covariance += fit.sigma_eps^2 * I
    mean = design === nothing ? fit.beta[traits] : design[cells, :] * fit.beta
    y = Float64.(vec(Y)[cells])
    centered = y - mean
    training_loglik = _structured_normal_score(covariance[training_rows, training_rows], centered[training_rows])
    isapprox(training_loglik, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("$label training fit and joint predictive model have different " *
              (lognormal ? "log-scale likelihoods" : "likelihoods"))
    joint_loglik = _structured_normal_score(covariance, centered)
    held_score = joint_loglik - training_loglik
    if lognormal
        held_rows = setdiff(eachindex(y), training_rows)
        held_score -= sum(view(y, held_rows))
    end
    return (; fit, training_loglik, joint_loglik, held_score)
end

function _beta_binomial_rank_mask(Y, N, mask)
    if mask === nothing && N isa AbstractMatrix && size(N) == size(Y) &&
       Missing <: eltype(N) && any(ismissing, N)
        observed = observed_mask(Y) .& observed_mask(N)
        _check_every_trait_observed(observed, Y)
        @info "structured beta-binomial rank selection: derived the observation mask from missing entries in Y or N" maxlog=1
        return observed
    end
    return _derive_obs_mask(mask, Y; caller="structured rank selection")
end

function _censored_poisson_rank_mask(Y, N, mask)
    _check_censored_rank_limits_size(Y, N)
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("right-censored Poisson mask must be a Boolean matrix"))
    mask === nothing || size(mask) == size(Y) ||
        throw(DimensionMismatch("right-censored Poisson mask must match Y"))
    count_missing = Missing <: eltype(Y) && any(ismissing, Y)
    limit_missing = Missing <: eltype(N) && any(ismissing, N)
    count_missing || limit_missing || return mask
    observed = observed_mask(Y) .& observed_mask(N)
    if mask !== nothing
        return observed .& mask
    end
    @info "structured right-censored Poisson rank selection: derived the observation mask from missing entries in Y or N" maxlog=1
    return observed
end

function _masked_canonical_rank_diagnostic(fit, family, Y, observed, sources, design; predictive=false)
    last_attempt = last(fit.optimizer_diagnostics)
    last_attempt.start_kind === :variance_boundary && return last_attempt.message
    fit.converged || return "$(_masked_canonical_label(family)) optimization did not converge: gradient $(fit.gradient_norm)"
    if family isa Binomial && all(isone, observed.trials)
        return _bernoulli_rank_diagnostic(fit, Y, sources, design; observed)
    elseif family isa NegativeBinomial
        p = size(Y, 1)
        return predictive ? _nb2_cv_diagnostic(fit, p) : _nb2_rank_diagnostic(fit, p)
    elseif family isa TruncatedNegBin2
        p = size(Y, 1)
        diagnostic = _truncnb2_size_diagnostic(fit, p)
        diagnostic === nothing || return diagnostic
        point = _truncnb2_rank_point(observed.y, observed.trials, design[observed.cells, :], sources, fit, p;
                                     observed.cells, observed.traits)
        return _truncnb2_precision_diagnostic(point)
    elseif family isa NB1
        return _nb1_rank_diagnostic(fit, size(Y, 1))
    elseif family isa StudentTFamily
        spread = [std(view(observed.y, observed.traits .== i)) for i in axes(Y, 1)]
        return _student_rank_diagnostic(fit, spread, family)
    elseif family isa Union{Gamma,Beta,BetaBinom,_MixedRankResponse}
        return _structured_dispersed_cv_diagnostic(family, fit, size(Y, 1))
    end
    return nothing
end

function _masked_canonical_cv_point(family, Y, N, mask, observed, design, training, sources, fit_candidate;
                                    binomial_link=nothing, allow_empty_held=false)
    p, n = size(Y)
    label = _masked_canonical_label(family)
    training_units = BitSet(training)
    training_rows = findall(in(training_units), observed.units)
    length(training_rows) < length(observed.cells) || allow_empty_held ||
        error("$label fold has no observed held responses")
    columns = vec(reshape(1:length(Y), p, n)[:, training])
    training_sources = _structured_training_sources(sources, training)
    Y_train, mask_train = Y[:, training], mask[:, training]
    N_train = N === nothing ? nothing : N[:, training]
    D_train = design[columns, :]
    obs_train = _masked_canonical_rank_data(family, Y_train, mask_train, N_train)
    if family isa StudentTFamily
        constant = findall(1:p) do trait
            values = view(obs_train.y, obs_train.traits .== trait)
            all(==(first(values)), values)
        end
        isempty(constant) || error("$label training fold has constant response trait rows " * join(constant, ", "))
    end
    fit = fit_candidate(Y_train, N_train, mask_train, training_sources, D_train)
    diagnostic = _masked_canonical_rank_diagnostic(fit, family, Y_train, obs_train, training_sources, D_train;
                                                   predictive=true)
    diagnostic === nothing || error("$label training fold: $diagnostic")
    nobs(fit) == length(training_rows) ||
        error("$label training fit returned the wrong observation count")
    dof(fit) == size(design, 2) + sum(s -> _source_nparams(s, p), sources) + _rank_dispersion_count(family, p) ||
        error("$label training fit returned the wrong parameter count")

    D = design[observed.cells, :]
    train, joint = if binomial_link !== nothing
        fit.link isa typeof(binomial_link) || error("binomial training fit returned a different link")
        isequal(fit.successes[obs_train.cells], obs_train.y) &&
            isequal(fit.trials[obs_train.cells], obs_train.trials) ||
            error("binomial training fit returned different measured successes or trial counts")
        train_point = _binomial_rank_cv_point(Y_train, N_train, D_train, training_sources, fit; observed=obs_train)
        joint_point = _binomial_rank_cv_point(Y, N, design, sources, fit; observed)
        (train_point === nothing ? -Inf : train_point.value, joint_point === nothing ? -Inf : joint_point.value)
    elseif family isa StudentTFamily
        train_point = _structured_dispersed_cv_point(Y_train, D_train, training_sources, fit, family;
                                                     observed=obs_train)
        joint_point = _structured_dispersed_cv_point(Y, design, sources, fit, family; observed)
        train_point.value, joint_point.value
    elseif family isa TruncatedNegBin2
        _masked_truncnb2_cv_likelihoods(observed, D, sources, fit, training_rows, p)
    elseif family isa Union{NB1,NegativeBinomial,Gamma,Exponential,Beta,BetaBinom,_MixedRankResponse}
        projected = [s.projection * s.covariance * s.projection' for s in sources]
        _masked_dispersed_cv_likelihoods(family, observed, D, projected, sources, fit, training_rows, p)
    else
        projected = [s.projection * s.covariance * s.projection' for s in sources]
        covariance = _masked_canonical_rank_covariance(projected, fit.trait_covariances, observed)
        training_ll = _laplace_rank_point(observed.y[training_rows], observed.trials[training_rows], D[training_rows, :],
                                         covariance[training_rows, training_rows], fit.beta; family, allow_roundoff_psd=true)
        joint_ll = if allow_empty_held && length(training_rows) == length(observed.cells)
            training_ll
        else
            _laplace_rank_point(observed.y, observed.trials, D, covariance, fit.beta; family, allow_roundoff_psd=true)
        end
        training_ll, joint_ll
    end
    isfinite(train) && isapprox(train, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("$label training fit and joint predictive model have different likelihoods")
    isfinite(joint) || error("joint $label Laplace likelihood failed at the training parameters")
    score = joint - train
    if family isa _MixedRankResponse
        held_traits = (trait for (trait, unit) in zip(observed.traits, observed.units) if unit ∉ training_units)
        _check_mixed_rank_held_score(family, score, label, held_traits)
    elseif family isa Union{Gamma,Exponential,Beta,StudentTFamily}
        isfinite(score) || error("$label held log density must be finite")
    else
        isfinite(score) && score <= 0 || error("$label held log probability must be finite and nonpositive")
    end
    return (; fit, training_loglik=train, joint_loglik=joint, held_score=score)
end

function _masked_truncnb2_cv_likelihoods(observed, design, sources, fit, training, p)
    (; y, trials, cells, traits) = observed
    train = _truncnb2_rank_point(y[training], trials[training], design[training, :], sources, fit, p;
                                 cells=cells[training], traits=traits[training])
    # A hurdle fold may hold only measured zeros, so the two count sets coincide.
    joint = length(training) == length(cells) ? train :
        _truncnb2_rank_point(y, trials, design, sources, fit, p; cells, traits)
    for (label, point) in (("training", train), ("joint", joint))
        diagnostic = _truncnb2_precision_diagnostic(point)
        diagnostic === nothing || error("$label $diagnostic")
    end
    return train.value, joint.value
end

function _masked_dispersed_cv_likelihoods(family, observed, design, projected, sources, fit, training, p)
    projected, lift = _rank_source_span(sources, projected, p)
    if lift === nothing
        covariance = _masked_canonical_rank_covariance(projected, fit.trait_covariances, observed)
        training_covariance, training_lift = covariance[training, training], nothing
    else
        covariance = sum(kron(K, B) for (K, B) in zip(projected, fit.trait_covariances))
        lift = lift[observed.cells, :]
        training_covariance, training_lift = covariance, lift[training, :]
    end
    dispersion = if family isa Gamma
        fit.shapes
    elseif family isa Exponential
        Float64[]
    elseif family isa Union{Beta,BetaBinom}
        fit.precisions
    elseif family isa _MixedRankResponse
        _mixed_rank_fit_dispersion(family, fit)
    else
        family isa NB1 ? fit.nb1_dispersion : fit.sizes
    end
    log_dispersion = log.(dispersion)
    train = _masked_dispersed_rank_point(family, observed.y[training], observed.trials[training],
        design[training, :], training_covariance, fit.beta, log_dispersion, training_lift, observed.traits[training])
    if length(training) == length(observed.cells)
        # A hurdle fold with all measured zeros has no held positive density.
        value = train === nothing ? -Inf : train.value
        return value, value
    end
    joint = _masked_dispersed_rank_point(family, observed.y, observed.trials, design, covariance, fit.beta,
                                        log_dispersion, lift, observed.traits)
    return train === nothing ? -Inf : train.value, joint === nothing ? -Inf : joint.value
end

function _masked_poisson_cv_point(Y, mask, observed, design, training, sources, fit_candidate)
    fit_poisson(data, _, obs, candidate, mean_design) = fit_candidate(data, obs, candidate, mean_design)
    return _masked_canonical_cv_point(Poisson(), Y, nothing, mask, observed, design, training, sources, fit_poisson)
end

function _count_site_partition(sources)
    all(s -> all(row -> count(!iszero, row) == 1 && isone(sum(row)), eachrow(s.projection)), sources) ||
        return nothing
    return _shared_rank_groups(sources)
end

function _count_training_pc_loadings(Y, mask, sources)
    p = size(Y, 1)
    groups = _count_site_partition(sources)
    groups === nothing && return nothing
    levels = unique(groups)
    length(levels) >= 3 || return nothing
    means = Matrix{Float64}(undef, p, length(levels))
    for (i, group) in enumerate(levels), trait in 1:p
        indices = findall((groups .== group) .& mask[trait, :])
        isempty(indices) && return nothing
        means[trait, i] = mean(log.(Float64.(Y[trait, indices]) .+ 0.5))
    end
    components = eigen(Symmetric(cov(means; dims=2)))
    threshold = 64 * eps(Float64) * max(1.0, abs(last(components.values)))
    leading = components.values[max(1, p-2):p]
    (components.values[end-1] > threshold && all(>(threshold), diff(leading))) || return nothing
    loadings = map(1:2) do direction
        loading = 0.55 .* components.vectors[:, end-direction+1]
        sign_index = findfirst(x -> abs(x) > threshold, loading)
        sign_index === nothing && return nothing
        loading[sign_index] < 0 && (loading .*= -1)
        pack_lambda(reshape(loading, p, 1))
    end
    any(isnothing, loadings) && return nothing
    return Tuple(loadings)
end

function _nb1_training_pc_starts(Y, mask, sources, design)
    loadings = _count_training_pc_loadings(Y, mask, sources)
    loadings === nothing && return nothing
    p = size(Y, 1)
    cells = findall(vec(mask))
    beta = design[cells, :] \ log.(Float64.(vec(Y)[cells]) .+ 0.5)
    sd = fill(log(0.4), p)
    dispersion = fill(log(_rank_initial_dispersion(NB1())), p)
    return (vcat(beta, loadings[1], sd, loadings[2], sd, dispersion),
            vcat(beta, loadings[2], sd, loadings[1], sd, dispersion))
end

function _choose_count_restart(fit_start, check_start, starts, labels, iterations, receipts, fold, family_label; fit_bfgs=nothing)
    if starts === nothing
        for start in labels
            push!(receipts, (; fold, start, budget=0, iterations=0, loglik=missing,
                status=:skipped, message="training traits and groups do not support two PCA directions"))
        end
    end
    proposals = starts === nothing ? ((:native, nothing),) :
        ((:native, nothing), (labels[1], starts[1]), (labels[2], starts[2]))
    if starts !== nothing && fit_bfgs !== nothing && iterations >= 4
        proposals = (proposals..., (:bfgs, nothing))
    end
    nstarts = length(proposals)
    best = nothing
    for (index, (start, coordinates)) in enumerate(proposals)
        budget = div(iterations, nstarts) + (index <= rem(iterations, nstarts))
        remaining = Ref(budget)
        fit, diagnostic = try
            fit = start === :bfgs ? fit_bfgs(budget, remaining) :
                fit_start(coordinates, budget, remaining)
            diagnostic = isfinite(fit.loglik) ? check_start(fit) : "training likelihood is nonfinite"
            (fit, diagnostic)
        catch err
            err isa InterruptException && rethrow()
            (nothing, sprint(showerror, err))
        end
        push!(receipts, (; fold, start, budget, iterations=budget-remaining[],
            loglik=fit === nothing ? missing : fit.loglik,
            status=diagnostic === nothing ? :eligible : :failed, message=diagnostic))
        diagnostic === nothing && (best === nothing || fit.loglik > best.loglik + 1e-8) && (best = fit)
    end
    best === nothing && error("no eligible $family_label training restart")
    return best
end

function _select_masked_canonical_ranks(family, Y, mask, sources; ranks, criterion, site_groups, sites, tie_atol,
                                        folds, N, X, coefficient_names, sigma_eps_fixed, g_tol, iterations,
                                        optimizer, binomial_link=nothing, nb1_restarts=false)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    coefficient_names === nothing || throw(ArgumentError("coefficient names are unavailable for these non-Gaussian fits"))
    sigma_eps_fixed === nothing || throw(ArgumentError("non-Gaussian rank selection has no Gaussian residual SD"))
    label = _masked_canonical_label(family)
    sites >= 2 || throw(ArgumentError("$label requires at least two observed sites"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    observed = if criterion === :blocked_cv && (family isa BetaBinom || binomial_link !== nothing)
        _masked_canonical_rank_data(family, Y, mask, N; require_both_outcomes=false)
    elseif family isa Union{TruncatedPoisson,TruncatedNegBin2} && criterion === :blocked_cv
        _masked_canonical_rank_data(family, Y, mask, N; check_above_one=false)
    elseif family isa CensoredPoisson && criterion === :blocked_cv
        _masked_canonical_rank_data(family, Y, mask, N; check_censored_support=false)
    else
        _masked_canonical_rank_data(family, Y, mask, N)
    end
    p, n = size(Y)
    design = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    warm = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
    fit_observed(data, trials, obs_mask, candidate, mean_design) =
        _fit_laplace_rank_sources(data; sources=candidate, X=mean_design, mask=obs_mask, N=trials,
            family, g_tol, iterations, optimizer, warm_optimizer=warm, allow_roundoff_psd=true,
            beta_predictive=family isa Union{Beta,BetaBinom}, binomial_link)
    restart_attempts = nb1_restarts ? NamedTuple[] : nothing
    function fit_for_rank(data, trials, obs_mask, candidate, mean_design, fold)
        (!nb1_restarts || !all(s -> s.rank == 1, candidate)) &&
            return fit_observed(data, trials, obs_mask, candidate, mean_design)
        starts = _nb1_training_pc_starts(data, obs_mask, candidate, mean_design)
        observed_fit = _masked_canonical_rank_data(family, data, obs_mask, trials)
        fit_start(coordinates, budget, remaining) = _fit_laplace_rank_sources(data;
            sources=candidate, X=mean_design, mask=obs_mask, N=trials, family, g_tol,
            iterations=budget, warm_optimizer=warm, allow_roundoff_psd=true,
            nb1_start=coordinates, nb1_iteration_limit=remaining)
        fit_bfgs(budget, remaining) = _fit_laplace_rank_sources(data;
            sources=candidate, X=mean_design, mask=obs_mask, N=trials, family, g_tol,
            iterations=budget, optimizer=warm, warm_optimizer=warm, allow_roundoff_psd=true,
            nb1_iteration_limit=remaining)
        function check_start(fit)
            diagnostic = _masked_canonical_rank_diagnostic(fit, family, data, observed_fit,
                candidate, mean_design; predictive=true)
            diagnostic === nothing || return diagnostic
            expected = size(mean_design, 2) + sum(s -> _source_nparams(s, p), candidate) + p
            nobs(fit) == length(observed_fit.cells) && dof(fit) == expected ||
                return "NB1 restart returned an invalid observation or parameter count"
            return nothing
        end
        return _choose_count_restart(fit_start, check_start, starts, (:pc12, :pc21),
            iterations, restart_attempts, fold, "NB1"; fit_bfgs)
    end
    refit(candidate) = nb1_restarts ? fit_for_rank(Y, N, mask, candidate, design, :refit) :
        fit_observed(Y, N, mask, candidate, design)
    check_fit(fit, candidate) = _masked_canonical_rank_diagnostic(fit, family, Y, observed, candidate, design;
                                                                 predictive=criterion === :blocked_cv)
    result = if criterion === :blocked_cv
        groups = site_groups === nothing ? (1:n) : site_groups
        function counts(training)
            train = in.(observed.units, Ref(BitSet(training)))
            metadata = (; n_train=count(train), n_held=count(!, train),
                groups_train=length(unique(groups[observed.units[train]])),
                groups_held=length(unique(groups[observed.units[.!train]])))
            family isa Union{Binomial,BetaBinom} || return metadata
            return (; metadata..., trials_train=sum(Int128, observed.trials[train]; init=Int128(0)),
                trials_held=sum(Int128, observed.trials[.!train]; init=Int128(0)),
                successes_train=sum(Int128, observed.y[train]; init=Int128(0)),
                successes_held=sum(Int128, observed.y[.!train]; init=Int128(0)))
        end
        function evaluate(candidate, training)
            counts(training).groups_train >= 2 ||
                error("$label training fold requires at least two observed groups")
            if family isa Union{TruncatedPoisson,TruncatedNegBin2}
                train = in.(observed.units, Ref(BitSet(training)))
                for trait in 1:p
                    units = observed.units[train .& (observed.traits .== trait)]
                    length(unique(groups[units])) >= 2 ||
                        error("$label training fold requires at least two observed groups for trait row $trait")
                end
            end
            callback = if nb1_restarts && all(s -> s.rank == 1, candidate)
                held = first(setdiff(eachindex(folds), training))
                fold_label = folds[held]
                (data, trials, obs_mask, candidate, mean_design) ->
                    fit_for_rank(data, trials, obs_mask, candidate, mean_design, fold_label)
            else
                fit_observed
            end
            point = _masked_canonical_cv_point(family, Y, N, mask, observed, design, training, candidate,
                                                callback; binomial_link)
            return point.held_score
        end
        function refit_cv(candidate)
            fit = refit(candidate)
            diagnostic = check_fit(fit, candidate)
            diagnostic === nothing || error("$label full-data refit: $diagnostic")
            return fit
        end
        _structured_blocked_grid(evaluate, refit_cv, sources, ranks, folds, p, n, tie_atol;
                                  groups=site_groups, fold_counts=counts)
    else
        _select_structured_ranks(refit, sources, ranks;
                                  ntraits=p, cells=length(observed.cells), sites, criterion, tie_atol, check_fit)
    end
    result = merge(result, (; observation_mask=copy(mask)))
    nb1_restarts && return merge(result, (; restart_attempts))
    family isa Union{Binomial,BetaBinom} || return result
    return merge(result, (; observed_trials=sum(Int128, observed.trials), observed_successes=sum(Int128, observed.y)))
end

function _structured_poisson_cv_score(Y, design, training, sources, fit_candidate; family=Poisson())
    fit_poisson(data, _, candidate, mean_design) = fit_candidate(data, candidate, mean_design)
    return _structured_canonical_cv_score(Y, ones(size(Y)), design, training, sources, family, fit_poisson)
end

function _structured_canonical_cv_score(Y, N, design, training, sources, family, fit_candidate)
    p, n = size(Y)
    label = if family isa Binomial
        all(isone, N) ? "Bernoulli" : "Grouped-binomial"
    elseif family isa CensoredPoisson
        "Right-censored Poisson"
    else
        family isa TruncatedPoisson ? "Zero-truncated Poisson" : "Poisson"
    end
    cells = vec(reshape(1:length(Y), p, n)[:, training])
    training_sources = _structured_training_sources(sources, training)
    fit = fit_candidate(Y[:, training], N[:, training], training_sources, design[cells, :])
    fit.converged || error("$label training fit did not converge: gradient $(fit.gradient_norm)")
    covariance = _structured_cv_covariance(sources, fit.trait_covariances, length(Y))
    y = vec(Float64.(Y))
    trials = vec(Float64.(N))
    training_ll = _laplace_rank_point(y[cells], trials[cells], design[cells, :],
                                     covariance[cells, cells], fit.beta; family, allow_roundoff_psd=true)
    isfinite(training_ll) && isapprox(training_ll, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("$label training fit and joint predictive model have different likelihoods")
    full_ll = _laplace_rank_point(y, trials, design, covariance, fit.beta; family, allow_roundoff_psd=true)
    isfinite(full_ll) || error("joint $label Laplace likelihood failed at the training parameters")
    return full_ll - training_ll
end

function _fit_structured_poisson_cv(data, candidate, design, family, g_tol, iterations, optimizer)
    warm_optimizer = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
    return _fit_laplace_rank_sources(data; sources=candidate, X=design,
                                      family, g_tol, iterations, optimizer, warm_optimizer,
                                      allow_roundoff_psd=true)
end

function _fit_structured_dispersed_cv(data, candidate, design, family, g_tol, iterations, optimizer; N=nothing)
    warm = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
    return _fit_laplace_rank_sources(data; sources=candidate, X=design, family, N, g_tol, iterations,
                                     optimizer, warm_optimizer=warm, nb2_predictive=family isa NegativeBinomial,
                                     beta_predictive=family isa Union{Beta,BetaBinom},
                                     allow_roundoff_psd=family isa Exponential)
end

function _structured_dispersed_cv_point(Y, design, sources, fit, family; N=nothing)
    p = size(Y, 1)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = _rank_source_span(sources, projected, p)
    covariance = sum(kron(K, B) for (K, B) in zip(projected, fit.trait_covariances))
    y = vec(Float64.(Y))
    trials = N === nothing ? ones(length(Y)) : vec(Float64.(N))
    if family isa NegativeBinomial
        return _nb2_rank_mode_value(y, trials, design, covariance, fit.beta, log.(fit.sizes), lift; predictive=true)
    elseif family isa NB1
        return _dispersed_rank_mode_value(family, y, trials, design, covariance, fit.beta, log.(fit.nb1_dispersion), lift;
                                          allow_roundoff_psd=_has_crossed_rank_sources(sources))
    elseif family isa Gamma
        return _dispersed_rank_mode_value(family, y, trials, design, covariance, fit.beta, log.(fit.shapes), lift;
                                          allow_roundoff_psd=true)
    elseif family isa Exponential
        return _exponential_rank_mode_value(y, design, covariance, fit.beta, lift; allow_roundoff_psd=true)
    elseif family isa Union{Beta,BetaBinom}
        return _dispersed_rank_mode_value(family, y, trials, design, covariance, fit.beta, log.(fit.precisions), lift;
                                          allow_roundoff_psd=true)
    end
    log_dispersion = log.(_mixed_rank_fit_dispersion(family, fit))
    return _dispersed_rank_mode_value(family, y, trials, design, covariance, fit.beta, log_dispersion, lift)
end

_structured_dispersed_cv_label(::NegativeBinomial) = "NB2"
_structured_dispersed_cv_label(::TruncatedNegBin2) = "zero-truncated NB2"
_structured_dispersed_cv_label(::NB1) = "NB1"
_structured_dispersed_cv_label(::Gamma) = "Gamma"
_structured_dispersed_cv_label(::Exponential) = "Exponential"
_structured_dispersed_cv_label(::Beta) = "Beta"
_structured_dispersed_cv_label(::BetaBinom) = "Beta-binomial"
_structured_dispersed_cv_label(::StudentTFamily) = "Student-t"
function _structured_dispersed_cv_label(family::_MixedRankResponse)
    labels = String[]
    any(family.gaussian) && push!(labels, "Gaussian")
    any(_mixed_rank_counts(family) .& .!family.nb2) && push!(labels, "Poisson")
    any(family.nb2) && push!(labels, "NB2")
    any(family.gamma) && push!(labels, "Gamma")
    any(family.exponential) && push!(labels, "Exponential")
    any(family.bernoulli) && push!(labels, "Bernoulli")
    return "mixed " * join(labels, ", ", " and ")
end

_structured_dispersed_cv_diagnostic(::NegativeBinomial, fit, p) = _nb2_cv_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(::TruncatedNegBin2, fit, p) = _truncnb2_size_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(::NB1, fit, p) = _nb1_rank_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(::Gamma, fit, p) = _gamma_rank_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(::Exponential, fit, p) = nothing
_structured_dispersed_cv_diagnostic(::Beta, fit, p) = _beta_rank_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(::BetaBinom, fit, p) = _betabinomial_rank_diagnostic(fit, p)
_structured_dispersed_cv_diagnostic(family, fit, p, Y) = _structured_dispersed_cv_diagnostic(family, fit, p)
_structured_dispersed_cv_diagnostic(family::StudentTFamily, fit, p, Y) =
    _student_rank_diagnostic(fit, vec(std(Float64.(Y); dims=2)), family)

function _structured_dispersed_cv_diagnostic(family::_MixedRankResponse, fit, p)
    sd = fit.gaussian_sd
    if any(family.gaussian)
        sd !== nothing && isfinite(sd^2) && sd^2 > 0 ||
            return "mixed fit did not retain a finite positive Gaussian residual variance"
    elseif sd !== nothing
        return "mixed fit retained a Gaussian residual SD without a Gaussian trait"
    end
    if any(family.nb2)
        trait_rows = findall(family.nb2)
        diagnostic = _nb2_cv_diagnostic(fit, length(trait_rows); trait_rows, lower_label="lower diagnostic")
        diagnostic === nothing || return diagnostic
    end
    trait_rows = findall(family.gamma)
    return isempty(trait_rows) ? nothing : _gamma_rank_diagnostic(fit, length(trait_rows); trait_rows)
end

_structured_nb2_cv_score(Y, design, training, sources, fit_candidate) =
    _structured_dispersed_cv_score(Y, design, training, sources, fit_candidate, NegativeBinomial(1.0, 0.5))

function _structured_dispersed_cv_point(Y, design, sources, fit, ::TruncatedNegBin2; N=nothing)
    point = _truncnb2_rank_point(Y, design, sources, fit)
    diagnostic = _truncnb2_precision_diagnostic(point)
    diagnostic === nothing || error(diagnostic)
    return point
end

function _structured_dispersed_cv_point(Y, design, sources, fit, family::StudentTFamily;
                                        N=nothing, observed=nothing)
    p = size(Y, 1)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    _, lift = _rank_source_span(sources, projected, p)
    covariance_end = length(fit.parameters) - _rank_dispersion_count(family, p)
    coordinates = view(fit.parameters, length(fit.beta)+1:covariance_end)
    loading = _rank_source_loading(sources, p, coordinates, _rank_kernel_factors(sources, lift, p), lift)
    loading === nothing && error("Student-t covariance factor could not be verified")
    y, trials, traits = if observed === nothing
        y = vec(Float64.(Y))
        (y, ones(length(y)), nothing)
    else
        loading = loading[observed.cells, :]
        design = design[observed.cells, :]
        (observed.y, observed.trials, observed.traits)
    end
    dispersion = view(fit.parameters, covariance_end+1:length(fit.parameters))
    point = _student_rank_loading_value(family, y, trials, loading, y - design * fit.beta, dispersion;
                                        check_predictive_mode=true, traits)
    point === nothing && error("Student-t conditional mode or signed curvature could not be verified")
    return point
end

function _check_nb1_held_score(score)
    isfinite(score) && score <= 0 || error("NB1 held log probability must be finite and nonpositive")
    return score
end

function _structured_dispersed_cv_score(Y, design, training, sources, fit_candidate, family; N=nothing)
    label = _structured_dispersed_cv_label(family)
    p = size(Y, 1)
    columns = vec(reshape(1:length(Y), size(Y))[:, training])
    training_sources = _structured_training_sources(sources, training)
    training_data = Y[:, training]
    if family isa StudentTFamily
        constant = findall(row -> all(==(first(row)), row), eachrow(training_data))
        isempty(constant) || error("Student-t training fold has constant response trait rows " * join(constant, ", "))
    end
    training_design = design[columns, :]
    training_trials = N === nothing ? nothing : N[:, training]
    fit = if training_trials === nothing
        fit_candidate(training_data, training_sources, training_design)
    else
        fit_candidate(training_data, training_sources, training_design; N=training_trials)
    end
    fit.converged || error("$label training fit did not converge: gradient $(fit.gradient_norm)")
    nobs(fit) == length(training_data) || error("$label training fit returned the wrong observation count")
    diagnostic = _structured_dispersed_cv_diagnostic(family, fit, p, training_data)
    diagnostic === nothing || error(diagnostic)
    training_point = _structured_dispersed_cv_point(training_data, training_design, training_sources, fit, family; N=training_trials)
    training_point !== nothing && isapprox(training_point.value, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("$label training fit and joint predictive model have different likelihoods")
    full = _structured_dispersed_cv_point(Y, design, sources, fit, family; N)
    full === nothing && error("joint $label Laplace likelihood failed at the training parameters")
    score = full.value - training_point.value
    family isa NB1 && _check_nb1_held_score(score)
    family isa Exponential && !isfinite(score) && error("Exponential held log density must be finite")
    family isa _MixedRankResponse && _check_mixed_rank_held_score(family, score, label)
    return score
end

function _structured_cv_score(Y, design, training, sources, fit_candidate; lognormal=false)
    p, n = size(Y)
    cells = vec(reshape(1:length(Y), p, n)[:, training])
    training_sources = _structured_training_sources(sources, training)
    train_design = design === nothing ? nothing : design[cells, :]
    fit = fit_candidate(Y[:, training], training_sources, train_design)
    if !fit.converged
        error("training fit did not converge: $(fit.stopping_reason), gradient $(fit.gradient_norm)")
    end
    if lognormal
        diagnostic = _lognormal_rank_diagnostic(fit)
        diagnostic === nothing || error(diagnostic)
    end
    covariance = _structured_cv_covariance(sources, fit.trait_covariances, length(Y);
                                           residual_variance=fit.sigma_eps^2)
    centered = design === nothing ? vec(Y .- fit.beta) : vec(Y) - design * fit.beta
    training_ll = _structured_normal_score(covariance[cells, cells], centered[cells])
    isapprox(training_ll, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("training fit and joint predictive model have different likelihoods")
    score = _structured_normal_score(covariance, centered) - training_ll
    if lognormal
        held = setdiff(axes(Y, 2), training)
        score -= sum(view(Y, :, held))
    end
    return score
end
