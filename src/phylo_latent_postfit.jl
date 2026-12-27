# Post-fit twin of gllvmTMB's `extract_phylo_signal()` for the phylo_latent
# twin (`fit_phylo_latent_gllvm`), at gllvmTMB P1 (R/extract-omega.R:468-640).
# `extract_Sigma(fit; level = :phy)` is served by the existing
# PrecisionMultivariateFit method in `destination_b_postfit.jl`, where `:phy`
# is R's level name and `:phylo` the earlier Julia spelling.

"""
    extract_phylo_signal(fit::PrecisionMultivariateFit; ci = false) -> NamedTuple

Per-trait phylogenetic signal of a [`fit_phylo_latent_gllvm`](@ref) (or any
[`PrecisionMultivariateFit`](@ref)) fit, R's `extract_phylo_signal()` point
estimate: `H2[t] = Sigma_phy[t,t] / V_eta[t]` with
`V_eta[t] = Sigma_phy[t,t] + Sigma_non[t,t] + Psi_non[t,t]`, the
species-level latent variance. The observation residual is not part of this
estimand. This fit has no species-level non-phylogenetic component, so
`Sigma_non = Psi_non = 0`, `H2 = 1` for every trait, `C2_non = Psi = 0`, and
`V_eta = diag(Sigma_phy)` (including the phylogenetic unique variance when
`unique = true`), exactly as R reports for a bare `phylo_latent()` fit.

Returns a column table `(trait, H2, C2_non, Psi, V_eta)`. `ci = true` is
refused: phylogenetic-signal intervals are outside the A14/A15 first-order
scope, and R itself labels their coverage exploratory.
"""
function extract_phylo_signal(fit::PrecisionMultivariateFit; ci::Bool = false)
    ci && throw(ArgumentError("phylogenetic signal intervals are outside the " *
        "A14/A15 first-order scope (GJL-GATE-PHYLO-LATENT-SIGNAL-CI)"))
    total = extract_Sigma(fit; level = :phy, part = :total).Sigma
    v_eta = collect(Float64, diag(total))
    n = length(v_eta)
    h2 = [v > 0 ? v / v : NaN for v in v_eta]
    return (trait = ["trait$(t)" for t in 1:n], H2 = h2, C2_non = zeros(n),
            Psi = zeros(n), V_eta = v_eta)
end

_loadings(fit::PrecisionMultivariateFit) = fit.loading
_loadings(fit::PhyloLatentPoissonFit) = fit.Lambda

function _phylo_latent_conditional_mean(fit::PrecisionMultivariateFit, Y::AbstractMatrix)
    size(Y) == fit.response_shape ||
        throw(DimensionMismatch("Y must have the fitted trait × observation shape"))
    population = destination_b_population_predict(fit)
    result = _multivariate_phylo_precision_evaluate(permutedims(Y - population),
        fit.phy, fit.loading, fit.residual_variance;
        phylo_unique_variance = fit.phylo_unique_variance, species_id = fit.species_id,
        return_fitted = true)
    return population + permutedims(result.fitted)
end

"""
    predict(fit::PrecisionMultivariateFit; type = :response, conditional = false)

Return the fitted trait × observation mean. Set `conditional = true` to
include the Gaussian posterior means of the shared and unique phylogenetic
effects at the training observations. Otherwise return the population mean.
The Gaussian identity link gives the same result for `:link`, `:response`
and `:mean`.
"""
function predict(fit::PrecisionMultivariateFit; type::Symbol = :response,
        conditional::Bool = false)
    type in (:link, :response, :mean) ||
        throw(ArgumentError("type must be :link, :response, or :mean; got :$type"))
    return conditional ? _phylo_latent_conditional_mean(fit, fit.response) :
        destination_b_population_predict(fit; type)
end

StatsAPI.fitted(fit::PrecisionMultivariateFit; conditional::Bool = false) =
    predict(fit; conditional)

"""
    residuals(fit::PrecisionMultivariateFit; conditional = false, type = :response)

Return raw residuals from the population mean or, with `conditional = true`,
from the fitted phylogenetic mean. With `type = :dunnsmyth`, standardize by the
Gaussian observation SD and use the conditional mean, as in gllvmTMB.
"""
function StatsAPI.residuals(fit::PrecisionMultivariateFit; conditional::Bool = false,
        type::Symbol = :response)
    type in (:response, :dunnsmyth) ||
        throw(ArgumentError("type must be :response or :dunnsmyth; got :$type"))
    errors = fit.response - fitted(fit; conditional = conditional || type === :dunnsmyth)
    return type === :dunnsmyth ? errors ./ sqrt.(fit.residual_variance) : errors
end

"""
    getLV(fit::PrecisionMultivariateFit[, Y]; rotate = true)

Return one row of shared phylogenetic posterior mean scores per observation,
in training order. Repeated observations at a tip share a score. If supplied,
`Y` must have the training shape and order. Set `rotate = false` to use the
native loading orientation.
"""
function getLV(fit::PrecisionMultivariateFit, Y::AbstractMatrix = fit.response;
        rotate::Bool = true)
    conditional = _phylo_latent_conditional_mean(fit, Y)
    nodes = fit.phy.species_aug_id[fit.species_id]
    # The posterior normal equation for a shared field is
    # Q * g = S' * R^-1 * (Y - fitted) projected onto its loading column.
    selector = sparse(collect(eachindex(nodes)), nodes, ones(length(nodes)),
        length(nodes), fit.phy.n_aug)
    score = selector' * (permutedims((Y - conditional) ./ fit.residual_variance) *
        fit.loading)
    field = cholesky(Symmetric(fit.phy.Q)) \ score
    scores = field[nodes, :]
    return rotate ? scores * rotation(fit) : scores
end

function _phylo_latent_poisson_nodes(fit::PhyloLatentPoissonFit, tree)
    phy, tips = _phylo_latent_tree_precision(tree)
    Set(tips) == Set(fit.tip_labels) ||
        throw(ArgumentError("tree tip labels must match the fitted phylogeny"))
    tip_position = Dict(label => i for (i, label) in enumerate(tips))
    return phy, [phy.species_aug_id[tip_position[label]] for label in fit.species]
end

function _phylo_latent_poisson_data(fit::PhyloLatentPoissonFit, Y::AbstractMatrix)
    size(Y) == (length(fit.beta), length(fit.species)) ||
        throw(DimensionMismatch("Y must have the fitted trait × observation shape"))
    _check_response_support(:count, Y, nothing; caller = "phylo_latent post-fit")
    return Matrix{Float64}(Y)
end

"""
    getLV(fit::PhyloLatentPoissonFit, Y; tree, rotate = true)

Return observation × rank Laplace modes of the fitted phylogenetic scores.
Supply the original training counts and tree. Repeated observations at a tip
share one score. Set `rotate = false` to use the native loading orientation.
"""
function getLV(fit::PhyloLatentPoissonFit, Y::AbstractMatrix; tree, rotate::Bool = true)
    data = _phylo_latent_poisson_data(fit, Y)
    phy, nodes = _phylo_latent_poisson_nodes(fit, tree)
    QK = kron(phy.Q, sparse(1.0I, fit.d, fit.d))
    modes, _ = _plp_mode(data, fit.beta, fit.Lambda, QK, nodes)
    modes === nothing && throw(ArgumentError("could not recover the fitted phylogenetic modes"))
    scores = permutedims(reshape(modes, fit.d, phy.n_aug)[:, nodes])
    return rotate ? scores * rotation(fit) : scores
end

function _phylo_latent_poisson_prediction(eta, type::Symbol)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    return type === :link ? eta : exp.(_clamp_eta.(eta))
end

"""
    predict(fit::PhyloLatentPoissonFit; type = :response)
    predict(fit::PhyloLatentPoissonFit, Y; tree, type = :response)

Return trait × observation predictions. The first call sets the phylogenetic
effects to zero. The second includes their Laplace modes from the original
counts and tree. Choose `:link` for the linear predictor or `:response` for
the Poisson rate.
"""
predict(fit::PhyloLatentPoissonFit; type::Symbol = :response) =
    _phylo_latent_poisson_prediction(repeat(fit.beta, 1, length(fit.species)), type)

function predict(fit::PhyloLatentPoissonFit, Y::AbstractMatrix; tree, type::Symbol = :response)
    scores = getLV(fit, Y; tree, rotate = false)
    return _phylo_latent_poisson_prediction(fit.beta .+ fit.Lambda * scores', type)
end

StatsAPI.fitted(fit::PhyloLatentPoissonFit) = predict(fit)
StatsAPI.fitted(fit::PhyloLatentPoissonFit, Y::AbstractMatrix; tree) = predict(fit, Y; tree)

"""
    residuals(fit::PhyloLatentPoissonFit, Y; tree, type = :dunnsmyth, rng = default_rng())

Return conditional Dunn–Smyth randomized quantile residuals or, with
`type = :pearson`, `(Y - μ) / sqrt(μ)`. Supply the original counts and tree.
"""
function StatsAPI.residuals(fit::PhyloLatentPoissonFit, Y::AbstractMatrix;
        tree, type::Symbol = :dunnsmyth, rng::AbstractRNG = default_rng())
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    mu = predict(fit, Y; tree)
    type === :pearson && return (Y .- mu) ./ sqrt.(mu)
    return map((y, rate) -> _ds_z_discrete(Poisson(rate), y, rand(rng)), Y, mu)
end

function _phylo_latent_wald_table(result; parm)
    rows = result.intervals
    terms = String[row.name for row in rows]
    selected = _confint_select_indices(parm, terms)
    rows = rows[selected]
    return (term = terms[selected], estimate = getproperty.(rows, :estimate),
        lower = getproperty.(rows, :lower), upper = getproperty.(rows, :upper),
        se_transformed = getproperty.(rows, :se_transformed),
        transform = getproperty.(rows, :transform),
        pd_hessian = result.covariance !== nothing, status = getproperty.(rows, :status),
        method = :wald)
end

"""
    confint(fit::PrecisionMultivariateFit; level = 0.95, parm = nothing, method = :wald)

Return observed-marginal Wald intervals for fixed effects, phylogenetic
covariance entries and residual variances. See
[`precision_multivariate_intervals`](@ref) for the convergence and curvature
checks and the names and scales of the targets.
"""
function confint(fit::PrecisionMultivariateFit; level::Real = 0.95, parm = nothing,
        method::Symbol = :wald)
    method === :wald || throw(ArgumentError("phylo_latent confint supports method = :wald"))
    return _phylo_latent_wald_table(precision_multivariate_intervals(fit; level); parm)
end

"""
    confint(fit::PhyloLatentPoissonFit, Y; tree, level = 0.95, parm = nothing, method = :wald)

Return observed-marginal Wald intervals for the fixed log-rate intercepts
(`beta[i]`) and native loadings (`Lambda[i,j]`). Supply the training counts and
tree. The Laplace likelihood includes uncertainty in all fitted coordinates.
"""
function confint(fit::PhyloLatentPoissonFit, Y::AbstractMatrix; tree,
        level::Real = 0.95, parm = nothing, method::Symbol = :wald)
    method === :wald || throw(ArgumentError("phylo_latent confint supports method = :wald"))
    data = _phylo_latent_poisson_data(fit, Y)
    phy, nodes = _phylo_latent_poisson_nodes(fit, tree)
    t = length(fit.beta)
    logdetQ = logdet(cholesky(Symmetric(phy.Q)))
    objective = function (parameters)
        beta, loading = _plp_unpack(parameters, t, fit.d)
        return -_plp_marginal_loglik(data, beta, loading, phy.Q, logdetQ, nodes)
    end
    names = vcat(["beta[$i]" for i in 1:t], ["Lambda[$j,$j]" for j in 1:fit.d],
        ["Lambda[$i,$j]" for j in 1:fit.d for i in (j + 1):t])
    targets = [(name = name, value = theta -> theta[i], transform = :identity)
        for (i, name) in enumerate(names)]
    result = _marginal_target_intervals(objective, fit.parameters, targets;
        converged = fit.converged, level)
    return _phylo_latent_wald_table(result; parm)
end

"""
    simulate(fit::PrecisionMultivariateFit; nsim = 1, condition_on_RE = false,
             rng = default_rng())
    simulate(fit::PrecisionMultivariateFit, n; condition_on_RE = false, rng = default_rng())

Draw Gaussian responses on the fitted observation-to-tip map. The keyword
form returns one vectorized trait × observation draw per column. The
positional form draws one trait × observation matrix and requires the
original observation count. Unconditional draws share phylogenetic fields at
repeated tips. Conditional draws hold the fitted effects fixed and redraw
only the observation residual.
"""
function simulate(fit::PrecisionMultivariateFit; nsim::Integer = 1,
        condition_on_RE::Bool = false, rng::AbstractRNG = default_rng())
    nsim >= 1 || throw(ArgumentError("nsim must be a positive integer"))
    p, n = fit.response_shape
    simulation = Matrix{Float64}(undef, p * n, nsim)
    mean_response = predict(fit; conditional = condition_on_RE)
    sd_res = sqrt.(fit.residual_variance)
    if condition_on_RE
        for i in 1:nsim
            simulation[:, i] = vec(mean_response .+ sd_res .* randn(rng, p, n))
        end
    else
        phy = fit.phy
        factor = cholesky(Symmetric(phy.Q))
        nodes = phy.species_aug_id[fit.species_id]
        sd_unique = fit.phylo_unique_variance === nothing ? nothing :
            sqrt.(fit.phylo_unique_variance)
        for i in 1:nsim
            g = _simulate_precision_fields(factor, rng, phy.n_aug, fit.rank)
            y = mean_response + fit.loading * transpose(g[nodes, :])
            if sd_unique !== nothing
                h = _simulate_precision_fields(factor, rng, phy.n_aug, p)
                y .+= sd_unique .* transpose(h[nodes, :])
            end
            y .+= sd_res .* randn(rng, p, n)
            simulation[:, i] = vec(y)
        end
    end
    return simulation
end

function simulate(fit::PrecisionMultivariateFit, n::Integer;
        condition_on_RE::Bool = false, rng::AbstractRNG = default_rng())
    n == last(fit.response_shape) ||
        throw(ArgumentError("n must equal the training observation count for a phylo_latent fit"))
    return reshape(simulate(fit; condition_on_RE, rng), fit.response_shape)
end

"""
    simulate(fit::PhyloLatentPoissonFit; tree, nsim = 1, condition_on_RE = false,
             Y = nothing, rng = default_rng())
    simulate(fit::PhyloLatentPoissonFit, n; tree, kwargs...)

Draw Poisson responses from the original tree. The keyword form returns one
vectorized trait × observation draw per column. The positional form draws one
trait × observation matrix and requires the original observation count. Set
`condition_on_RE = true` and supply the training counts as `Y` to redraw only
the counts at the fitted rates.
"""
function simulate(fit::PhyloLatentPoissonFit; tree, nsim::Integer = 1,
        condition_on_RE::Bool = false, Y::Union{Nothing,AbstractMatrix} = nothing,
        rng::AbstractRNG = default_rng())
    nsim >= 1 || throw(ArgumentError("nsim must be a positive integer"))
    simulation = Matrix{Int}(undef, length(fit.beta) * length(fit.species), nsim)
    if condition_on_RE
        Y === nothing && throw(ArgumentError("conditional simulation requires the training counts Y"))
        rate = predict(fit, Y; tree)
        for i in 1:nsim
            simulation[:, i] = vec(map(mu -> rand(rng, Poisson(mu)), rate))
        end
    else
        phy, nodes = _phylo_latent_poisson_nodes(fit, tree)
        factor = cholesky(Symmetric(phy.Q))
        for i in 1:nsim
            g = _simulate_precision_fields(factor, rng, phy.n_aug, fit.d)
            eta = fit.beta .+ fit.Lambda * transpose(g[nodes, :])
            rate = _phylo_latent_poisson_prediction(eta, :response)
            simulation[:, i] = vec(map(mu -> rand(rng, Poisson(mu)), rate))
        end
    end
    return simulation
end

function simulate(fit::PhyloLatentPoissonFit, n::Integer; tree,
        condition_on_RE::Bool = false, Y::Union{Nothing,AbstractMatrix} = nothing,
        rng::AbstractRNG = default_rng())
    n == length(fit.species) ||
        throw(ArgumentError("n must equal the training observation count for a phylo_latent fit"))
    return reshape(simulate(fit; tree, condition_on_RE, Y, rng), length(fit.beta), n)
end
