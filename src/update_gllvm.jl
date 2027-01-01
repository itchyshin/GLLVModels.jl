# Refit / replay `update(fit::GllvmFit, ...)` matching gllvmTMB's
# `update.gllvmTMB_multi` contract:
#   - Prior-table `GllvmFit` objects retain their public call, response data,
#     resolved prior rows, and optimizer options in `fit.pars.update_call`, so
#     `update(fit)` replays the exact fit, keyword overrides replace named
#     arguments and refit, and `evaluate = false` returns the reconstructed call
#     specification without fitting.
#   - Ordinary `GllvmFit` objects do not store the training response matrix `Y`.
#     Calling `update(fit)` without `Y` throws an informative `ArgumentError`
#     (never a `MethodError`). Supplying `Y` (via `update(fit; Y = Y, ...)` or
#     `update(fit, Y; ...)`) refits via `fit_gaussian_gllvm` or `fit_gllvm`
#     using `fit.model.K` and any overridden keyword arguments.

const _UPDATE_FIT_GLLVM_KWARGS = (
    :family, :priors, :fixed_effect_priors, :control, :response_names,
    :num_lv, :Kmax, :row_eff, :disp_group, :pervar,
    :grouping, :unit, :unit_obs, :cluster, :cluster2,
    :phylo, :phylo_rank, :phylo_mode, :species_id, :weights,
)

_has_update_call(fit::GllvmFit) =
    haskey(fit.pars, :update_call) && fit.pars.update_call !== nothing

function _default_response_names(n::Integer)
    return ["trait_$i" for i in 1:n]
end

function _update_prior_table_spec(fit::GllvmFit, overrides::NamedTuple)
    saved = fit.pars.update_call
    Y_use = if haskey(overrides, :Y)
        overrides.Y === nothing && throw(ArgumentError(
            "update: `Y` must be an AbstractMatrix, not `nothing`"))
        overrides.Y isa AbstractMatrix || throw(ArgumentError(
            "update: `Y` must be an AbstractMatrix; got $(typeof(overrides.Y))"))
        overrides.Y
    else
        copy(saved.Y)
    end

    rest = Base.structdiff(overrides, NamedTuple{(:Y,)})
    target_family = get(rest, :family, saved.family)

    replaces_priors = haskey(rest, :priors) ||
                      haskey(rest, :fixed_effect_priors) ||
                      haskey(rest, :control)
    effective_has_priors = if haskey(rest, :priors) && rest.priors !== nothing
        true
    elseif haskey(rest, :fixed_effect_priors) && rest.fixed_effect_priors !== nothing
        true
    elseif haskey(rest, :control) && rest.control isa GllvmTMBControl &&
           (rest.control.priors !== nothing || rest.control.fixed_effect_priors !== nothing)
        true
    elseif !replaces_priors
        true
    else
        false
    end

    pairs_out = Pair{Symbol, Any}[]
    push!(pairs_out, :family => target_family)

    if haskey(rest, :K)
        push!(pairs_out, :K => rest.K)
    elseif !haskey(rest, :num_lv) && !haskey(rest, :Kmax) &&
           !haskey(rest, :grouping) && !haskey(rest, :phylo) &&
           !(target_family isa Multinomial)
        push!(pairs_out, :K => saved.K)
    end

    if haskey(rest, :priors)
        rest.priors === nothing || push!(pairs_out, :priors => rest.priors)
    elseif !replaces_priors
        push!(pairs_out, :priors => saved.priors)
    end

    if haskey(rest, :response_names)
        rest.response_names === nothing || push!(pairs_out, :response_names => rest.response_names)
    elseif effective_has_priors
        same_p = size(Y_use, 1) == length(saved.response_names)
        is_default_names = saved.response_names == _default_response_names(length(saved.response_names))
        if same_p || !is_default_names
            push!(pairs_out, :response_names => copy(saved.response_names))
        end
    end

    push!(pairs_out, :g_tol => get(rest, :g_tol, saved.g_tol))
    push!(pairs_out, :iterations => get(rest, :iterations, saved.iterations))

    if haskey(rest, :optimizer)
        push!(pairs_out, :optimizer => rest.optimizer)
    elseif saved.optimizer !== nothing && target_family isa Normal
        push!(pairs_out, :optimizer => saved.optimizer)
    end

    handled = (:family, :K, :priors, :response_names, :g_tol, :iterations, :optimizer)
    for (k, v) in pairs(rest)
        k in handled && continue
        push!(pairs_out, k => v)
    end

    kw = NamedTuple{Tuple(first.(pairs_out))}(Tuple(last.(pairs_out)))
    return (fn = fit_gllvm, Y = Y_use, kwargs = kw)
end

# An ordinary fit keeps no call, so a refit without an input the fit was made with would
# silently be a different model. Refuse it for the inputs the fit shows it had. Passing
# the keyword as `nothing` drops that input on purpose.
function _update_require_inputs(fit::GllvmFit, Y, rest::NamedTuple)
    need = Symbol[]
    !isempty(fit.pars.β) && !_has_intercept_design(fit) && !haskey(rest, :X) && push!(need, :X)
    get(fit.pars, :alpha_lv, nothing) !== nothing && !haskey(rest, :X_lv) && push!(need, :X_lv)
    if _has_gaussian_record(fit)
        d = fit.integration.data
        any(!iszero, d.offset) && !haskey(rest, :offset) && push!(need, :offset)
        !all(d.mask) && !haskey(rest, :mask) && !any(ismissing, Y) && push!(need, :mask)
    end
    isempty(need) || throw(ArgumentError(
        "update: this fit was made with " * join(("`$k`" for k in need), ", ") * ", which " *
        "an ordinary GllvmFit cannot replay. Pass it again as a keyword argument " *
        "(or pass it as `nothing` to refit without it)."))
    return nothing
end

function _update_ordinary_spec(fit::GllvmFit, overrides::NamedTuple)
    if !haskey(overrides, :Y) || overrides.Y === nothing
        throw(ArgumentError(
            "update: ordinary GllvmFit objects do not store the training data matrix `Y` " *
            "(ordinary fits without a prior table cannot replay without data). " *
            "Pass the response matrix explicitly, e.g. `update(fit; Y = Y)` or `update(fit, Y; K = ...)`."))
    end
    Y_use = overrides.Y
    Y_use isa AbstractMatrix || throw(ArgumentError(
        "update: `Y` must be an AbstractMatrix; got $(typeof(Y_use))"))

    rest = Base.structdiff(overrides, NamedTuple{(:Y,)})
    _update_require_inputs(fit, Y_use, rest)

    use_fit_gllvm = _has_intercept_design(fit) ||
                    any(k -> haskey(rest, k), _UPDATE_FIT_GLLVM_KWARGS)
    target_family = get(rest, :family, Normal())
    is_gaussian_target = target_family isa Normal
    has_prior_target = (haskey(rest, :priors) && rest.priors !== nothing) ||
                       (haskey(rest, :fixed_effect_priors) && rest.fixed_effect_priors !== nothing) ||
                       (haskey(rest, :control) && rest.control !== nothing)

    pairs_out = Pair{Symbol, Any}[]

    if use_fit_gllvm
        push!(pairs_out, :family => target_family)
    end

    if haskey(rest, :K)
        push!(pairs_out, :K => rest.K)
    elseif !haskey(rest, :num_lv) && !haskey(rest, :Kmax) &&
           !haskey(rest, :grouping) && !haskey(rest, :phylo) &&
           !(target_family isa Multinomial)
        push!(pairs_out, :K => fit.model.K)
    end

    if is_gaussian_target && !has_prior_target &&
       !haskey(rest, :grouping) && !haskey(rest, :phylo) && !get(rest, :pervar, false)
        m = fit.model
        if m.K_W > 0 && !haskey(rest, :K_W)
            push!(pairs_out, :K_W => m.K_W)
        end
        if m.has_diag && !haskey(rest, :has_diag)
            push!(pairs_out, :has_diag => true)
        end
        if m.K_phy > 0 && !haskey(rest, :K_phy)
            push!(pairs_out, :K_phy => m.K_phy)
        end
        if m.has_phy_unique && !haskey(rest, :has_phy_unique)
            push!(pairs_out, :has_phy_unique => true)
        end
        if (m.K_phy > 0 || m.has_phy_unique) && !haskey(rest, :Σ_phy) &&
           haskey(fit.pars, :Σ_phy) && fit.pars.Σ_phy !== nothing
            push!(pairs_out, :Σ_phy => fit.pars.Σ_phy)
        end
    end

    info = optimizer_info(fit)
    if info !== nothing
        ctrls = info.controls
        if !haskey(rest, :g_tol) && haskey(ctrls, :g_tol) && ctrls.g_tol != 1e-6
            push!(pairs_out, :g_tol => ctrls.g_tol)
        end
        if !haskey(rest, :iterations) && haskey(ctrls, :iterations) && ctrls.iterations != 500
            push!(pairs_out, :iterations => ctrls.iterations)
        end
        if is_gaussian_target && !has_prior_target &&
           !haskey(rest, :grouping) && !haskey(rest, :phylo) && !get(rest, :pervar, false)
            if !haskey(rest, :x_tol) && haskey(ctrls, :x_abstol) && ctrls.x_abstol != 1e-8
                push!(pairs_out, :x_tol => ctrls.x_abstol)
            end
            if !haskey(rest, :f_tol) && haskey(ctrls, :f_reltol) && ctrls.f_reltol != 0.0
                push!(pairs_out, :f_tol => ctrls.f_reltol)
            end
        end
        if is_gaussian_target && !haskey(rest, :optimizer) &&
           !haskey(rest, :lambda_constraint) &&
           _aghq_request(get(rest, :aghq, false)) === :off &&
           !haskey(rest, :grouping) && !haskey(rest, :phylo) && !get(rest, :pervar, false) &&
           info.requested !== nothing
            push!(pairs_out, :optimizer => info.requested)
        end
    end

    handled = (:family, :K)
    for (k, v) in pairs(rest)
        k in handled && continue
        push!(pairs_out, k => v)
    end

    fn = use_fit_gllvm ? fit_gllvm : fit_gaussian_gllvm
    kw = NamedTuple{Tuple(first.(pairs_out))}(Tuple(last.(pairs_out)))
    return (fn = fn, Y = Y_use, kwargs = kw)
end

"""
    update(fit::GllvmFit; evaluate = true, kwargs...)
    update(fit::GllvmFit, Y::AbstractMatrix; evaluate = true, kwargs...)

Refit or reconstruct the call for a `GllvmFit`, twin of gllvmTMB's
`update.gllvmTMB_multi()`.

- **Prior-table fits** (built via `fit_gllvm(Y; family = Normal(), K = 0, priors = ...)`
  or `control = gllvmTMBcontrol(...)`) retain their public call, training data `Y`,
  resolved prior rows, `response_names`, and optimizer options. `update(fit)` replays
  the exact fit; named keyword overrides (`priors`, `fixed_effect_priors`, `control`,
  `Y`, `K`, `g_tol`, `iterations`, `optimizer`, `family`, …) replace the corresponding
  arguments and refit. With `evaluate = false`, returns the reconstructed call
  specification `(fn, Y, kwargs)` without fitting; calling `spec.fn(spec.Y; spec.kwargs...)`
  reproduces the refit.
- **Ordinary `GllvmFit` objects** do not store the training response matrix `Y`.
  Calling `update(fit)` without `Y` throws an `ArgumentError` (matching gllvmTMB's
  refusal of ordinary fits without a prior table). Passing `Y` (`update(fit; Y = Y, ...)`
  or `update(fit, Y; ...)`) refits via `fit_gaussian_gllvm` (or `fit_gllvm` for
  trait-intercept fits or when `family` / `priors` / other `fit_gllvm` options are
  supplied), inheriting `fit.model.K` and any non-default structural blocks unless
  overridden. Other inputs of the original call are not stored: pass `X`, `X_lv`,
  `mask` and `offset` again (an `ArgumentError` names one the fit shows it had), and
  any other option that was not a default. Passing `evaluate = false` alongside `Y` returns the reconstructed
  call specification without fitting.
"""
function update(fit::GllvmFit; evaluate = true, kwargs...)
    evaluate isa Bool || throw(ArgumentError(
        "update: `evaluate` must be `true` or `false`; got $(repr(evaluate))"))
    overrides = NamedTuple(kwargs)
    spec = _has_update_call(fit) ?
        _update_prior_table_spec(fit, overrides) :
        _update_ordinary_spec(fit, overrides)
    evaluate || return spec
    return spec.fn(spec.Y; spec.kwargs...)
end

function update(fit::GllvmFit, Y::AbstractMatrix; evaluate = true, kwargs...)
    haskey(kwargs, :Y) && throw(ArgumentError(
        "update: response matrix `Y` was passed both positionally and as a keyword argument"))
    return update(fit; Y = Y, evaluate = evaluate, kwargs...)
end
