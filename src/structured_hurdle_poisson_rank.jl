struct HurdlePoissonRankSourcesFit <: StatsAPI.StatisticalModel
    count_fit::LaplaceRankSourcesFit
    occurrence_logits::Vector{Float64}
    occurrence_loglik::Float64
    observations::Int
    converged::Bool
end

struct HurdleNB2RankSourcesFit <: StatsAPI.StatisticalModel
    count_fit::LaplaceRankSourcesFit
    occurrence_logits::Vector{Float64}
    occurrence_loglik::Float64
    observations::Int
    converged::Bool
end

struct HurdleBetaRankSourcesFit <: StatsAPI.StatisticalModel
    positive_fit::LaplaceRankSourcesFit
    occurrence_logits::Vector{Float64}
    occurrence_loglik::Float64
    observations::Int
    converged::Bool
end

const _HurdleCountRankFamily = Union{HurdlePoisson,HurdleNB}
const _HurdleRankFamily = Union{_HurdleCountRankFamily,BetaHurdle}
const _HurdleCountRankSourcesFit = Union{HurdlePoissonRankSourcesFit,HurdleNB2RankSourcesFit}
const _HurdleRankSourcesFit = Union{_HurdleCountRankSourcesFit,HurdleBetaRankSourcesFit}
_hurdle_positive_fit(fit::_HurdleCountRankSourcesFit) = fit.count_fit
_hurdle_positive_fit(fit::HurdleBetaRankSourcesFit) = fit.positive_fit
loglikelihood(fit::_HurdleRankSourcesFit) = loglikelihood(_hurdle_positive_fit(fit)) + fit.occurrence_loglik
nobs(fit::_HurdleRankSourcesFit) = fit.observations
dof(fit::_HurdleRankSourcesFit) = dof(_hurdle_positive_fit(fit)) + length(fit.occurrence_logits)

# Match the two-part fit coefficient order: occurrence, then positive intercepts.
coef(fit::_HurdleRankSourcesFit) = vcat(fit.occurrence_logits, _hurdle_positive_fit(fit).beta)
isconverged(fit::_HurdleRankSourcesFit) = fit.converged

_hurdle_rank_label(::HurdlePoisson) = "hurdle Poisson"
_hurdle_rank_label(::HurdleNB) = "hurdle NB2"
_hurdle_rank_label(::BetaHurdle) = "hurdle Beta"
_hurdle_rank_count_family(::HurdlePoisson) = TruncatedPoisson()
# Start every count size at one, as in the audited structured component fit.
_hurdle_rank_count_family(::HurdleNB) = TruncatedNegBin2(1.0)
_hurdle_rank_positive_family(hurdle::_HurdleCountRankFamily) = _hurdle_rank_count_family(hurdle)
_hurdle_rank_positive_family(::BetaHurdle) = Beta(12.0, 1.0)
_hurdle_rank_fit_type(::HurdlePoisson) = HurdlePoissonRankSourcesFit
_hurdle_rank_fit_type(::HurdleNB) = HurdleNB2RankSourcesFit
_hurdle_rank_fit_type(::BetaHurdle) = HurdleBetaRankSourcesFit

_hurdle_rank_label(::HurdlePoissonRankSourcesFit) = _hurdle_rank_label(HurdlePoisson())
_hurdle_rank_label(::HurdleNB2RankSourcesFit) = _hurdle_rank_label(HurdleNB())
_hurdle_rank_label(::HurdleBetaRankSourcesFit) = _hurdle_rank_label(BetaHurdle())

function Base.show(io::IO, fit::_HurdleRankSourcesFit)
    amount = fit isa HurdleBetaRankSourcesFit ? "proportions" : "counts"
    print(io, uppercasefirst(_hurdle_rank_label(fit)), " rank fit (", nobs(fit),
          " measured cells, ", nobs(_hurdle_positive_fit(fit)), " positive ", amount,
          ", logLik=", loglikelihood(fit), ", converged=", isconverged(fit), ")")
end

function _hurdle_rank_logits(hurdle, Y, measured)
    kind = hurdle isa BetaHurdle ? "response" : "count"
    return map(axes(Y, 1)) do trait
        cells = view(Y, trait, :)[view(measured, trait, :)]
        positives = count(>(0), cells)
        zeros = length(cells) - positives
        positives > 0 && zeros > 0 || throw(ArgumentError(
            "$(_hurdle_rank_label(hurdle)) requires a measured zero and positive $kind in trait row $trait"))
        log(positives) - log(zeros)
    end
end

function _hurdle_occurrence_loglik(Y, measured, logits)
    return sum(_mixed_rank_bernoulli_terms(Y[cell] > 0, logits[cell[1]]).density
               for cell in findall(measured); init=0.0)
end

function _hurdle_rank_result(hurdle, positive_fit, logits, Y, measured)
    expected = count(i -> measured[i] && Y[i] > 0, eachindex(measured, Y))
    nobs(positive_fit) == expected || throw(ArgumentError(
        "$(_hurdle_rank_label(hurdle)) expected $expected positive cells, fit retained $(nobs(positive_fit))"))
    occurrence = _hurdle_occurrence_loglik(Y, measured, logits)
    Fit = _hurdle_rank_fit_type(hurdle)
    return Fit(positive_fit, logits, occurrence, count(measured), positive_fit.converged)
end

function _hurdle_rank_cv_point(hurdle, Y, measured, positive, observed, design, training, sources, fit_positive)
    Y_train, measured_train = view(Y, :, training), view(measured, :, training)
    logits = _hurdle_rank_logits(hurdle, Y_train, measured_train)
    point = _masked_canonical_cv_point(_hurdle_rank_positive_family(hurdle), Y, nothing,
        positive, observed, design, training, sources, fit_positive; allow_empty_held=true)
    fit = _hurdle_rank_result(hurdle, point.fit, logits, Y_train, measured_train)
    held = setdiff(axes(Y, 2), training)
    held_occurrence = _hurdle_occurrence_loglik(view(Y, :, held), view(measured, :, held), logits)
    held_score = point.held_score + held_occurrence
    return hurdle isa BetaHurdle ? (; fit, positive_point=point, held_occurrence, held_score) :
                                  (; fit, count_point=point, held_occurrence, held_score)
end

function _select_hurdle_ranks(hurdle, Y, measured, sources; ranks, criterion, site_groups, sites, tie_atol,
                             folds, g_tol, iterations, optimizer)
    label = _hurdle_rank_label(hurdle)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    sites >= 2 || throw(ArgumentError("$label requires at least two measured sites"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    beta = hurdle isa BetaHurdle
    if beta
        all(y -> y isa Real && 0 <= y < 1, Y[measured]) ||
            throw(ArgumentError("structured $label requires a measured zero or value strictly between zero and one"))
    else
        _check_response_support(:count, Y, measured; caller="structured $label ranks")
    end
    logits = _hurdle_rank_logits(hurdle, Y, measured)
    positive = falses(size(measured))
    positive[measured] = Y[measured] .> 0
    family = _hurdle_rank_positive_family(hurdle)
    observed = _masked_canonical_rank_data(family, Y, positive; check_above_one=criterion !== :blocked_cv)
    p, n = size(Y)
    design = _trait_mean_design(p, n)
    warm = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
    fit_positive(data, _, mask, candidate, mean_design) =
        _fit_laplace_rank_sources(data; sources=candidate, X=mean_design, family, mask,
            g_tol, iterations, optimizer, warm_optimizer=warm, allow_roundoff_psd=true, beta_predictive=beta)
    function refit(candidate)
        positive_fit = fit_positive(Y, nothing, positive, candidate, design)
        return _hurdle_rank_result(hurdle, positive_fit, logits, Y, measured)
    end
    function check_fit(fit, candidate)
        family isa Union{TruncatedNegBin2,Beta} || return nothing
        return _masked_canonical_rank_diagnostic(_hurdle_positive_fit(fit), family, Y, observed, candidate, design;
                                                  predictive=criterion === :blocked_cv)
    end
    result = if criterion === :blocked_cv
        function counts(training)
            held = setdiff(axes(Y, 2), training)
            train_mask, held_mask = view(measured, :, training), view(measured, :, held)
            train_groups = site_groups[training[vec(any(train_mask; dims=1))]]
            held_groups = site_groups[held[vec(any(held_mask; dims=1))]]
            return (; n_train=count(train_mask), n_held=count(held_mask),
                groups_train=length(unique(train_groups)), groups_held=length(unique(held_groups)),
                positive_train=count(view(positive, :, training)), positive_held=count(view(positive, :, held)))
        end
        function evaluate(candidate, training)
            counts(training).n_held > 0 || error("$label fold has no measured held responses")
            train_groups = site_groups[training]
            if beta
                units = vec(any(view(positive, :, training); dims=1))
                length(unique(train_groups[units])) >= 2 ||
                    error("$label training requires positive responses in at least two groups")
            else
                for trait in axes(Y, 1)
                    units = view(positive, trait, training)
                    length(unique(train_groups[units])) >= 2 ||
                        error("$label training requires positive counts in at least two groups for trait row $trait")
                end
            end
            return _hurdle_rank_cv_point(hurdle, Y, measured, positive, observed, design, training,
                                         candidate, fit_positive).held_score
        end
        _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
            groups=site_groups, fold_counts=counts, check_refit=check_fit)
    else
        _select_structured_ranks(refit, sources, ranks;
            ntraits=p, cells=count(measured), sites, criterion, tie_atol, check_fit)
    end
    # Full-data occurrence summary, shared by all ranks. CV uses training logits above.
    occurrence = map(axes(Y, 1)) do trait
        total = count(view(measured, trait, :))
        hits = count(view(positive, trait, :))
        probability = hits / total
        loglik = hits * log(probability) + (total - hits) * log1p(-probability)
        (; trait, measured=total, positive=hits, probability, logit=logits[trait], loglik)
    end
    component = beta ? (; positive_observed=positive) : (; count_observed=positive)
    return merge(result, (; observation_mask=copy(measured), positive_observations=count(positive),
                           occurrence, n_groups=sites), component)
end
