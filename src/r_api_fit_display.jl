include("va_rank_two.jl")
include("va_gaussian.jl")
include("va_gamma.jl")
include("va_nb2.jl")
include("va_nb1.jl")
include("va_beta.jl")
include("va_grouped_counts.jl")
include("va_truncnb2.jl")
include("va_student.jl")
include("va_tweedie.jl")
include("va_delta.jl")
include("va_ordinal.jl")
include("va_binomial_links.jl")

import .StatsAPI: weights
export weights

struct _VAWaldData{Y<:AbstractMatrix,N,M}
    responses::Y
    trials::N
    observed::M
end

struct _VariationalFit{T<:Union{BinomialFit,PoissonFit,GaussianPerVarFit,_ProfiledWideVAState}, F<:Union{Binomial,Poisson,Normal,Lognormal,Gamma,NB1,NegativeBinomial,Beta,BetaBinom,TruncatedPoisson,TruncatedNegBin2,StudentTFamily,_WideTweedieFamily,_WideDeltaMarker,_VAOrdinalSetup,_VABinomialLink}, D<:Union{Nothing,_VAWaldData}}
    fit::T
    family::F
    responses::Vector{String}
    units::Vector{String}
    measured::Int
    gh_nodes::Int
    elbo::Float64
    means::Matrix{Float64}
    variances::Matrix{Float64}
    cholesky_logdiag::Matrix{Float64}
    cholesky_off::Vector{Float64}
    wald_data::D
end

include("va_wald.jl")

function _wide_va_response_data(::Union{Binomial,BetaBinom}, specs, data, group, unit)
    return _wide_binomial_data(specs, data, group, unit)
end

function _wide_va_response_data(::Union{Poisson,NB1,NegativeBinomial}, specs, data, group, unit)
    names = [term.success for term in specs]
    columns, units = _wide_response_columns(data, names, group, unit; allow_missing = true)
    Y = zeros(Int, length(specs), length(units))
    observed = trues(size(Y))
    for (i, column) in enumerate(columns), (j, count) in enumerate(column)
        observed[i, j] = !ismissing(count)
        ismissing(count) || (Y[i, j] = _wide_whole_count(count, names[i]))
    end
    return Y, nothing, all(observed) ? nothing : observed, units
end

function _check_wide_va_weights(weights, units)
    weights === nothing && return nothing
    weights isa AbstractVector && length(weights) == length(units) ||
        throw(ArgumentError("Supply one weight per row of the wide table."))
    all(w -> w isa Real && isfinite(w) && w >= 0, weights) ||
        throw(ArgumentError("Wide variational weights must be finite nonnegative numbers."))
    # The pinned R allowance is all.equal(weights, ones(...)): equal entries
    # drop out and the remaining absolute errors are scaled by their mean weight.
    nonunit = filter(w -> !isone(w), weights)
    isempty(nonunit) && return nothing
    tolerance = sqrt(eps(Float64))
    scale = mean(nonunit)
    scale = scale > tolerance ? scale : 1
    isfinite(scale) && mean(w -> abs(w - 1), nonunit) <= tolerance * scale ||
        throw(ArgumentError("The variational route has no likelihood-weight channel. Supply unit weights."))
    return nothing
end

function _va_diagonal_posterior(fit::BinomialFit, Y, N, mask, gh_nodes)
    nodes, weights = _gauss_hermite(gh_nodes)
    _, m, v = _va_binomial_solve_all(Y, N, fit.Λ, abs2.(fit.Λ), fit.β, nodes, weights; mask)
    return permutedims(m), permutedims(v)
end

function _va_diagonal_posterior(fit::PoissonFit, Y, N, mask, gh_nodes)
    n, rank = size(Y, 2), size(fit.Λ, 2)
    means, variances = zeros(n, rank), ones(n, rank)
    squares = abs2.(fit.Λ)
    for i in axes(Y, 2)
        observed = mask === nothing ? nothing : view(mask, :, i)
        _, m, v = _va_site_poisson_posterior(view(Y, :, i), fit.Λ, squares, fit.β; obs = observed)
        means[i, :] .= m
        variances[i, :] .= v
    end
    return means, variances
end

function _fit_va_model(family::Union{Binomial,Poisson}, Y, N; rank, mask, gh_nodes)
    if rank == 2
        fit, means, logdiag, off = _fit_va_count_rank_two(family, Y, N; mask, gh_nodes)
        variances = exp.(2 .* logdiag)
        variances[:, 2] .+= abs2.(off)
    else
        fit = _fit_va_count_diagonal(family, Y, N; K = rank, gh_nodes, mask)
        means, variances = _va_diagonal_posterior(fit, Y, N, mask, gh_nodes)
        logdiag, off = log.(sqrt.(variances)), Float64[]
    end
    return fit, means, variances, logdiag, off
end

function _fit_wide_variational(formula, data, unit, family, policy, weights;
                               link = nothing, va_eval_method = :auto)
    family isa Union{Normal,Poisson,Lognormal,Gamma,NB1,NegativeBinomial,Beta,BetaBinom,TruncatedPoisson,TruncatedNegBin2,StudentTFamily,_WideTweedieFamily,_WideDeltaMarker,OrdinalProbit} || (family isa Binomial && first(Distributions.params(family)) == 1) ||
        throw(ArgumentError("this VA route requires Normal(), Lognormal(), Gamma(), Poisson(), truncated_poisson(), nbinom1(), nbinom2(), truncated_nbinom2(), Beta(), Binomial(), betabinomial(), student(), tweedie(), delta_lognormal(), delta_gamma() or ordinal_probit(); use cbind for grouped trials"))
    eval_method = _va_evaluation_option(va_eval_method)
    configured_family = _va_evaluation_family(family, link, eval_method)
    policy isa MissControl && policy.response in ("drop", "include") &&
        policy.predictor == "fail" && policy.engine == "laplace" ||
        throw(ArgumentError("use miss_control() or miss_control(response = \"include\") for this VA route"))
    specs, group, rank, unique = _wide_latent_terms(formula, family)
    1 <= rank <= 2 && !unique ||
        throw(ArgumentError("the wide VA route admits at most two latent variables and requires one latent term with unique = false"))
    labels = [term.label for term in specs]
    length(labels) <= 80 || throw(ArgumentError("the wide VA route admits at most 80 responses"))
    Y, N, mask, units = _wide_va_response_data(family, specs, data, group, unit)
    _check_wide_va_weights(weights, units)
    if mask !== nothing && policy.response == "drop"
        retained = vec(any(mask; dims = 1))
        all(view(mask, :, retained)) ||
            throw(ArgumentError("the unit-by-response grid is incomplete after dropping unmeasured responses. " *
                                "Use missing = miss_control(response = \"include\") to keep their positions."))
        Y, units = Y[:, retained], units[retained]
        N = N === nothing ? nothing : N[:, retained]
        mask = nothing
    end
    length(units) >= 100 || throw(ArgumentError("the wide VA route requires at least 100 units"))
    measured = mask === nothing ? length(Y) : count(mask)
    # Pinned R reports the GH tier even for the families with exact expectations.
    gh_nodes = 7
    family = _va_fit_family(configured_family, Y, mask)
    fit, means, variances, logdiag, off = _fit_va_model(family, Y, N; rank, mask, gh_nodes)
    return _VariationalFit(fit, family, String.(labels), string.(units), measured, gh_nodes,
                           _va_elbo(family, fit, Y), means, variances, logdiag, off,
                           _va_wald_data(family, Y, N, mask))
end

_va_fit_family(family, Y, mask) = family

_va_family_link(::Binomial) = "binomial", "logit"
_va_family_link(::Poisson) = "poisson", "log"
_va_scale_parameters(::Union{Binomial,Poisson,TruncatedPoisson}, fit) = String[], Float64[]
_va_elbo(family, fit, Y) = fit.loglik

StatsAPI.nobs(fit::_VariationalFit) = length(fit.responses) * length(fit.units)

function extract_cutpoints(::_VariationalFit{T,_VAOrdinalSetup}; quiet::Bool = false) where {T}
    throw(ArgumentError("Use summary(fit; format = :table) for the variational ordinal log spacings."))
end

"""
    extract_cutpoints(fit; format = :r, quiet = false)

Return an empty cutpoint table for an ordinary Gaussian or Poisson fit
without active likelihood weights or priors, or a retained ordinary
binomial, NB1, NB2, Beta or Gamma fit. Zero-inflated count fits also
return this empty report. The columns follow the R report:
`trait`, `cutpoint_index`, `cutpoint_label`, `tau_estimate`, and `tau_se`.
No standard errors are calculated, and `quiet` is accepted for the same
call across fit types.
"""
function extract_cutpoints(object::Union{GllvmFit,WideGaussianFit{GllvmFit},
                                         PoissonFit,ZiFit,_RetainedResponseFit};
                           format::Symbol = :native, quiet::Bool = false)
    format === :native && throw(MethodError(extract_cutpoints, (object,)))
    format === :r || throw(ArgumentError("Use format = :r for an empty nonordinal cutpoint table."))
    fit = object isa Union{WideGaussianFit,_RetainedResponseFit} ? object.fit : object
    if fit isa GllvmFit
        haskey(fit.pars, :prior_resolution) && throw(ArgumentError(
            "extract_cutpoints is unavailable for prior-penalized fits."))
    elseif fit isa PoissonFit && fit.weights !== nothing
        tolerance = sqrt(eps(Float64))
        all(weight -> abs(weight - 1) <= tolerance, fit.weights) || throw(ArgumentError(
            "extract_cutpoints requires a Poisson fit without active likelihood weights."))
    end
    return (; trait = String[], cutpoint_index = Int[], cutpoint_label = String[],
            tau_estimate = Float64[], tau_se = Float64[])
end

"""
    extract_cutpoints(fit::OrdinalPerTraitAGHQFit; format = :native,
                      response_names = nothing, quiet = false)

Return the fitted cutpoint matrix and category counts for a per-response
ordinal quadrature fit. Use `format = :table` for the free cutpoints or
`format = :r` for the R column names. These point reports leave standard
errors missing. The report is available for inspecting a finite fit that
did not converge. Check the fit verdict before interpreting its estimates.
"""
function extract_cutpoints(fit::OrdinalPerTraitAGHQFit; format::Symbol = :native,
                           response_names = nothing, quiet::Bool = false)
    if format === :native
        response_names === nothing || throw(ArgumentError("response_names applies to a cutpoint table."))
        return (; τ = copy(fit.τ), C = copy(fit.C))
    end
    table = _ordinal_cutpoint_table(fit, nothing; format, response_names, quiet = true)
    if !quiet && !isempty(table.cutpoint_index)
        @info "Cutpoint standard errors are unavailable for the ordinal quadrature fit."
    end
    return table
end

function _refuse_variational_likelihood(name)
    throw(ArgumentError("$name requires a likelihood fit. Use fit.elbo for the variational lower bound."))
end
StatsAPI.loglikelihood(::_VariationalFit) = _refuse_variational_likelihood("loglikelihood")
StatsAPI.aic(::_VariationalFit) = _refuse_variational_likelihood("aic")
StatsAPI.bic(::_VariationalFit) = _refuse_variational_likelihood("bic")

"""
    sigma(fit)

A multivariate GLLVM has no single residual standard deviation.
This accessor matches the gllvmTMB refusal. For Gaussian covariance
components, use [`extract_Sigma`](@ref).
"""
function sigma(::Union{AnyGllvmFit,WideGaussianFit,_ResponseKernelFit,_VariationalFit})
    throw(ArgumentError("sigma() is not defined for multivariate GLLVM fits. " *
                        "Use extract_Sigma for fitted Gaussian covariance components."))
end

function Base.summary(fit::_ResponseKernelFit)
    return "Gaussian $(fit.term.helper) fit (responses=$(length(fit.labels)), nobs=$(nobs(fit)))"
end

Base.show(io::IO, fit::_ResponseKernelFit) = print(io, summary(fit))

function Base.show(io::IO, ::MIME"text/plain", fit::_ResponseKernelFit)
    println(io, summary(fit))
    if fit.training !== nothing
        key = fit.training.unit_key
        println(io, "  ", key, " = ", length(unique(fit.training.columns[key])))
    end
    println(io, "  Fixed effects: ", length(fit.fixed_names))
    println(io, "  ML log L = ", round(loglikelihood(fit); digits = 3))
    print(io, "  converged = ", fit.converged)
end

"""
    summary(fit::_VariationalFit; format = :native, digits = 3)

Return a short description of a wide variational fit.
Use `format = :table` for all fitted estimates and the objective header,
or `format = :text` to display the fixed intercepts and loading coordinates
at the requested decimal precision. The text reports the Julia optimizer
verdict, the measured response count, the ELBO and the number of estimates
available separately in the full table.
"""
function Base.summary(fit::_VariationalFit; format = :native, digits::Integer = 3)
    family, link = _va_family_link(fit.family)
    if format === :native
        return "$(uppercasefirst(family)) variational GLLVM fit (responses=$(length(fit.responses)), " *
               "units=$(length(fit.units)), ELBO=$(round(fit.elbo; digits = 4)))"
    end
    format in (:table, :text) || throw(ArgumentError("format must be :native, :table, or :text"))
    p, q = size(fit.fit.Λ)
    evaluation = _va_evaluation_name(fit.family)
    header = (; integration = "va", eval_method = evaluation, family, link,
              q, p, n = length(fit.units), measured = fit.measured,
              objective_type = evaluation == "jj" ? "ELBO_JJ" : "ELBO_GH", elbo = fit.elbo,
              converged = fit.fit.converged, calibrated = false)
    scale_names, scale_values = _va_scale_parameters(fit.family, fit.fit)
    estimates = (; parameter = vcat(fill("beta", p), fill("theta_rr", rr_theta_len(p, q)),
                                    fill("m", length(fit.means)), fill("log_L_diag", length(fit.cholesky_logdiag)),
                                    fill("L_off", length(fit.cholesky_off)), scale_names),
                 estimate = vcat(fit.fit.β, pack_lambda(fit.fit.Λ), vec(fit.means),
                                 vec(fit.cholesky_logdiag), fit.cholesky_off, scale_values))
    report = (; header, estimates)
    format === :text && return sprint(_show_va_summary, report, digits)
    return report
end

function _show_va_summary(io::IO, report, digits)
    h = report.header
    println(io, "Variational GLLVModels fit")
    println(io, "  integration = ", h.integration, "   eval_method = ", h.eval_method,
            "   family = ", h.family, " (", h.link, ")")
    println(io, "  q = ", h.q, "   responses (p) = ", h.p, "   units (n) = ", h.n)
    h.measured == h.p * h.n ||
        println(io, "  Measured responses = ", h.measured, " of ", h.p * h.n)
    Printf.@printf(io, "  %s = %.4f [evidence lower bound]\n", h.objective_type, h.elbo)
    println(io, "  Julia optimizer: ", h.converged ? "converged" : "unconverged")
    rows = report.estimates
    shown = findall(p -> p in ("beta", "theta_rr"), rows.parameter)
    if !isempty(shown)
        println(io, "\nModel parameter point estimates:")
        println(io, "  parameter  estimate")
        for i in shown
            value = round(rows.estimate[i]; digits)
            println(io, "  ", rpad(rows.parameter[i], 11), value)
        end
    end
    hidden = length(rows.parameter) - length(shown)
    if hidden > 0
        noun = hidden == 1 ? "estimate" : "estimates"
        println(io, "  ... ", hidden, " additional ", noun,
                " in summary(fit; format = :table).estimates")
    end
    println(io, "\n  calibrated = ", h.calibrated)
    println(io, "  Likelihood-based logLik, AIC and BIC are unavailable for this objective.")
end

Base.show(io::IO, fit::_VariationalFit) = print(io, summary(fit))

function Base.show(io::IO, ::MIME"text/plain", fit::_VariationalFit)
    println(io, summary(fit))
    _, link = _va_family_link(fit.family)
    println(io, "  ", uppercasefirst(link), " link, latent factors = ", size(fit.fit.Λ, 2))
    if fit.family isa Normal
        println(io, "  Evidence lower bound, exact Gaussian marginal objective")
    elseif fit.family isa Lognormal
        println(io, "  Evidence lower bound, exact lognormal marginal objective")
    elseif fit.family isa Poisson
        println(io, "  Evidence lower bound, exact Poisson expectation")
    elseif fit.family isa Gamma
        println(io, "  Evidence lower bound, exact Gamma expectation")
    elseif _va_evaluation_name(fit.family) == "jj"
        println(io, "  Evidence lower bound, Jaakkola–Jordan bound")
    else
        println(io, "  Evidence lower bound, Gauss–Hermite order = ", fit.gh_nodes)
    end
    if fit.measured != nobs(fit)
        println(io, "  Measured responses = ", fit.measured, " of ", nobs(fit))
    end
    print(io, "  converged = ", fit.fit.converged, " (", fit.fit.iterations, " iterations)")
end

function _va_ordination_level(level)
    if level in (:B, "B")
        @warn "The latent score level B is deprecated. Use unit." maxlog = 1
        return :unit
    elseif level in (:W, "W")
        @warn "The latent score level W is deprecated. Use unit_obs." maxlog = 1
        return :unit_obs
    end
    level in (:unit, "unit") && return :unit
    level in (:unit_obs, "unit_obs") && return :unit_obs
    throw(ArgumentError("level must be :unit or :unit_obs"))
end

function _va_ordination_matrix(values, labels, prefix, format)
    format === :native && return copy(values)
    format in (:matrix, :r_matrix) ||
        throw(ArgumentError("format must be :native, :matrix or :r_matrix"))
    rownames = format === :matrix ? copy(labels) : [prefix * string(i) for i in axes(values, 1)]
    colnames = Tuple("LV" * string(j) for j in axes(values, 2))
    return _GaussianNamedMatrix(copy(values), rownames, colnames)
end

"""
    extract_ordination(fit::_VariationalFit; level = :unit,
                       component = :total, format = :matrix)

Return scores, response loadings and row IDs from the fitted variational
posterior. The two nonzero components, `total` and `innovation`, coincide.
`component = :mean` returns zeros because the fitted model has no
predictor-dependent latent mean. `level = :unit_obs` returns `nothing`.
Use `format = :matrix` for training labels, `:r_matrix` for pinned R's
positional labels, or `:native` for plain Julia matrices.
"""
function extract_ordination(fit::_VariationalFit;
                            level = :unit, component = :total, format = :matrix)
    _va_ordination_level(level) === :unit_obs && return nothing
    component in (:total, :innovation, :mean, "total", "innovation", "mean") ||
        throw(ArgumentError("component must be :total, :innovation or :mean"))
    values = component in (:mean, "mean") ? zeros(size(fit.means)) : fit.means
    scores = _va_ordination_matrix(values, fit.units, "unit", format)
    loadings = _va_ordination_matrix(fit.fit.Λ, fit.responses, "trait", format)
    row_id = format === :r_matrix ? copy(scores.rownames) : copy(fit.units)
    return (; scores, loadings, row_id)
end

function extract_latent_scores(fit::_VariationalFit; level = :unit, format = :native)
    _va_ordination_level(level) === :unit_obs && return nothing
    return _va_ordination_matrix(fit.means, fit.units, "unit", format)
end

function _va_check_rotation(rotate)
    rotate in (false, :none, "none") ||
        throw(ArgumentError("this variational route supports rotate = :none"))
end

function getLoadings(fit::_VariationalFit; level = :unit, rotate = :none, format = :matrix)
    _va_check_rotation(rotate)
    _va_ordination_level(level) === :unit_obs && return nothing
    return _va_ordination_matrix(fit.fit.Λ, fit.responses, "trait", format)
end

function extract_loadings(fit::_VariationalFit; level = :unit, rotate = :none, format = :matrix)
    return getLoadings(fit; level, rotate, format)
end

"""
    getLV(fit::_VariationalFit; level = :unit, rotate = :none,
          se = false, format = :matrix)

Return unit-by-axis variational posterior means. For Gauss–Hermite fits,
`se = true` also returns the posterior SD conditional on the fitted point
parameters, with `calibrated = false`. The SDs must vary across units.
The Jaakkola–Jordan fit supplies point scores. Rotation is unavailable
on this variational route. See [`extract_ordination`](@ref) for matrix formats.
"""
function getLV(fit::_VariationalFit; level = :unit, rotate = :none, se::Bool = false, format = :matrix)
    _va_check_rotation(rotate)
    scores = extract_latent_scores(fit; level, format)
    (scores === nothing || !se) && return scores
    _va_evaluation_name(fit.family) == "gh" ||
        throw(ArgumentError("getLV(se = true) requires the Gauss–Hermite evaluation."))
    sd = sqrt.(fit.variances)
    any(values -> !all(isfinite, values) || mean(values) <= 0 ||
                  std(values) / mean(values) < 1e-8, eachcol(sd)) &&
        throw(ArgumentError("getLV(se = true) requires posterior SDs that vary across units"))
    return (; scores, se = _va_ordination_matrix(sd, fit.units, "unit", format),
            uncertainty_basis = "variational posterior, conditional on point estimates of beta and theta_rr",
            calibrated = false)
end

function _refuse_variational_postfit(name, reason)
    throw(ArgumentError("$name is not defined for this variational fit. $reason"))
end

coef(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("coef", "Use summary(fit; format = :table) for point estimates.")
residuals(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("residuals", "No residual definition has been verified for this route.")
fitted(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("fitted", "Use summary(fit; format = :table) for point estimates.")
predict(::_VariationalFit, args...; kwargs...) =
    _refuse_variational_postfit("predict", "No prediction definition has been verified for this route.")
deviance(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("deviance", "The retained objective is a lower bound.")
dof_residual(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("dof_residual", "No residual degrees of freedom are defined for this route.")
weights(::_VariationalFit; kwargs...) =
    _refuse_variational_postfit("weights", "Unit weights leave this variational fit unweighted.")

const _GaussianBridgeDisplayFit = Union{GllvmFit,WideGaussianFit{GllvmFit}}

"""
    print([io], fit::Union{GllvmFit,WideGaussianFit}; rule = :native)

Print the ordinary Gaussian fit. For a complete Gaussian fit with one
latent tier, `rule = :gllvmtmb_julia` prints the quantities reported by
the gllvmTMB Julia-bridge display. The default uses Julia's native display.
"""
function Base.print(io::IO, fit::_GaussianBridgeDisplayFit; rule = :native)
    rule in (:native, "native") && return show(io, fit)
    rule in (:gllvmtmb_julia, "gllvmtmb_julia") ||
        throw(ArgumentError("use rule = :native or :gllvmtmb_julia"))
    core = fit isa GllvmFit ? fit : fit.fit
    model = core.model
    model.K_W == 0 && model.K_phy == 0 ||
        throw(ArgumentError("this bridge display requires one ordinary Gaussian latent tier"))
    units = fit isa GllvmFit ? get(core.pars, :n_sites, nothing) : length(fit.units)
    units isa Integer && nobs(core) == model.p * units ||
        throw(ArgumentError("this bridge display requires complete Gaussian response counts"))
    println(io, "Gaussian GLLVM fit (Julia bridge)")
    println(io, "  family: gaussian | K = ", model.K, " | ", model.p, " responses x ", units, " units")
    print(io, "  logLik = ", round(loglikelihood(core); digits = 4),
          " | AIC = ", round(aic(core); digits = 2), " | BIC = ", round(bic(core, model.p * units); digits = 2),
          " | converged = ", core.converged)
end

Base.print(fit::_GaussianBridgeDisplayFit; rule = :native) = print(stdout, fit; rule)
