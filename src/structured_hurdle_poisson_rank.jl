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

const _HurdleRankFamily = Union{HurdlePoisson,HurdleNB}
const _HurdleRankSourcesFit = Union{HurdlePoissonRankSourcesFit,HurdleNB2RankSourcesFit}
loglikelihood(fit::_HurdleRankSourcesFit) = loglikelihood(fit.count_fit) + fit.occurrence_loglik
nobs(fit::_HurdleRankSourcesFit) = fit.observations
dof(fit::_HurdleRankSourcesFit) = dof(fit.count_fit) + length(fit.occurrence_logits)

_hurdle_rank_label(::HurdlePoisson) = "hurdle Poisson"
_hurdle_rank_label(::HurdleNB) = "hurdle NB2"
_hurdle_rank_count_family(::HurdlePoisson) = TruncatedPoisson()
# Start every count size at one, as in the audited structured component fit.
_hurdle_rank_count_family(::HurdleNB) = TruncatedNegBin2(1.0)

function _hurdle_rank_logits(hurdle, Y, measured)
    return map(axes(Y, 1)) do trait
        cells = view(Y, trait, :)[view(measured, trait, :)]
        positives = count(>(0), cells)
        zeros = length(cells) - positives
        positives > 0 && zeros > 0 || throw(ArgumentError(
            "$(_hurdle_rank_label(hurdle)) requires a measured zero and positive count in trait row $trait"))
        log(positives) - log(zeros)
    end
end

function _hurdle_occurrence_loglik(Y, measured, logits)
    return sum(_mixed_rank_bernoulli_terms(Y[cell] > 0, logits[cell[1]]).density
               for cell in findall(measured); init=0.0)
end

function _hurdle_rank_result(hurdle, count_fit, logits, Y, measured)
    occurrence = _hurdle_occurrence_loglik(Y, measured, logits)
    Fit = hurdle isa HurdlePoisson ? HurdlePoissonRankSourcesFit : HurdleNB2RankSourcesFit
    return Fit(count_fit, logits, occurrence, count(measured), count_fit.converged)
end

function _hurdle_rank_cv_point(hurdle, Y, measured, positive, observed, design, training, sources, fit_count)
    Y_train, measured_train = view(Y, :, training), view(measured, :, training)
    logits = _hurdle_rank_logits(hurdle, Y_train, measured_train)
    count_point = _masked_canonical_cv_point(_hurdle_rank_count_family(hurdle), Y, nothing,
        positive, observed, design, training, sources, fit_count; allow_empty_held=true)
    fit = _hurdle_rank_result(hurdle, count_point.fit, logits, Y_train, measured_train)
    held = setdiff(axes(Y, 2), training)
    held_occurrence = _hurdle_occurrence_loglik(view(Y, :, held), view(measured, :, held), logits)
    return (; fit, count_point, held_occurrence, held_score=count_point.held_score + held_occurrence)
end

function _select_hurdle_ranks(hurdle, Y, measured, sources; ranks, criterion, site_groups, sites, tie_atol,
                             folds, g_tol, iterations, optimizer)
    label = _hurdle_rank_label(hurdle)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    sites >= 2 || throw(ArgumentError("$label requires at least two measured sites"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    _check_response_support(:count, Y, measured; caller="structured $label ranks")
    logits = _hurdle_rank_logits(hurdle, Y, measured)
    positive = falses(size(measured))
    positive[measured] = Y[measured] .> 0
    family = _hurdle_rank_count_family(hurdle)
    observed = _masked_canonical_rank_data(family, Y, positive; check_above_one=criterion !== :blocked_cv)
    p, n = size(Y)
    design = _trait_mean_design(p, n)
    warm = Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang())
    fit_count(data, _, mask, candidate, mean_design) =
        _fit_laplace_rank_sources(data; sources=candidate, X=mean_design, family, mask,
            g_tol, iterations, optimizer, warm_optimizer=warm, allow_roundoff_psd=true)
    function refit(candidate)
        count_fit = fit_count(Y, nothing, positive, candidate, design)
        return _hurdle_rank_result(hurdle, count_fit, logits, Y, measured)
    end
    function check_fit(fit, candidate)
        family isa TruncatedNegBin2 || return nothing
        return _masked_canonical_rank_diagnostic(fit.count_fit, family, Y, observed, candidate, design;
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
            for trait in axes(Y, 1)
                units = view(positive, trait, training)
                length(unique(train_groups[units])) >= 2 ||
                    error("$label training requires positive counts in at least two groups for trait row $trait")
            end
            return _hurdle_rank_cv_point(hurdle, Y, measured, positive, observed, design, training,
                                         candidate, fit_count).held_score
        end
        _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
            groups=site_groups, fold_counts=counts, check_refit=check_fit)
    else
        _select_structured_ranks(refit, sources, ranks;
            ntraits=p, cells=count(measured), sites, criterion, tie_atol, check_fit)
    end
    return merge(result, (; observation_mask=copy(measured), positive_observations=count(positive)))
end
