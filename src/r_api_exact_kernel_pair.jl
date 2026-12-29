struct _ExactKernelPairFit{D,T,R}
    frame::D
    design::Matrix{Float64}
    prediction_frame::T
    prediction_design::Matrix{Float64}
    fixed_names::Vector{String}
    response_labels::Vector{String}
    unit_key::Symbol
    response_key::Symbol
    rhs::R
    kernel_names::NTuple{2,Symbol}
    ranks::NTuple{2,Int}
    shared::NTuple{2,Matrix{Float64}}
    unique_variances::NTuple{2,Vector{Float64}}
    estimates::Vector{Float64}
    fixed_covariance::Matrix{Float64}
    objective::Float64
    optimizer_converged::Bool
    convergence_status::Symbol
end

function _exact_pair_provider(spec, units, kernel_env, kernel_labels)
    labels = kernel_labels isa NamedTuple ? get(kernel_labels, spec.name, nothing) : kernel_labels
    labels = labels === nothing ? sort(unique(units)) : collect(labels)
    allunique(labels) && all(!ismissing, labels) ||
        throw(ArgumentError("kernel_labels must be distinct and nonmissing."))
    K = _resolve_kernel(spec.K, kernel_env)
    size(K) == (length(labels), length(labels)) ||
        throw(DimensionMismatch("kernel_labels must match the supplied square kernel dimensions."))
    all(x -> x isa Real && isfinite(x), K) ||
        throw(ArgumentError("Kernel matrices must have finite numeric entries."))
    maximum(abs, K - K') <= 1e-8 ||
        throw(ArgumentError("Kernel matrices must be symmetric."))
    lookup = Dict(label => i for (i,label) in enumerate(labels))
    order = [get(lookup, label, 0) for label in units]
    all(!iszero, order) ||
        throw(ArgumentError("kernel_labels must include all observed units."))
    raw = Matrix{Float64}(K[order,order])
    raw = (raw + raw') ./ 2
    eigmin(Symmetric(raw)) >= -1e-8 ||
        throw(ArgumentError("Kernel matrices must be positive semidefinite."))
    return raw
end

function _exact_pair_shared(estimate, p, ranks, ranges)
    return ntuple(2) do i
        loadings = unpack_lambda(view(estimate, ranges[i]), p, ranks[i])
        loadings * loadings'
    end
end

function _exact_pair_at_bound(objective, estimate, positives)
    value = objective(estimate)
    gradient = ForwardDiff.gradient(objective, estimate)
    bounded = copy(estimate)
    for i in positives
        if estimate[i] <= sqrt(eps(Float64)) && gradient[i] > 0
            bounded[i] = 0
        end
    end
    estimate == bounded && return estimate, value
    bounded_value = objective(bounded)
    tolerance = sqrt(eps(Float64)) * max(1.0, abs(value))
    if isfinite(bounded_value) && bounded_value < 1e20 &&
            abs(bounded_value - value) <= tolerance
        return bounded, bounded_value
    end
    return estimate, value
end

function _exact_pair_box_fit(y, X, ui, ti, K1, K2, V, ranks; response_masked=false)
    _, q, p, _, _ = _exact_pair_layout(y, X, ui, ti, K1, K2, V)
    all(d -> 1 <= d <= p, ranks) ||
        throw(ArgumentError("Each kernel rank must lie between one and the fitted response count."))
    d1, d2 = rr_theta_len.(p, ranks)
    first_end = q + d1
    unconstrained = first_end + d2
    ranges = (q+1:first_end, first_end+1:unconstrained)
    positives = unconstrained+1:unconstrained+2p
    lower = vcat(fill(-Inf, unconstrained), zeros(2p))
    upper = fill(Inf, length(lower))
    beta_start = X \ y
    psi_start = fill(0.1, 2p)
    objective = function (a)
        psi = view(a, positives)
        any(x -> x < 0, psi) && return eltype(a)(1e20)
        S1, S2 = _exact_pair_shared(a, p, ranks, ranges)
        C = _chol_pd(_exact_pair_covariance(ui, ti, S1 + Diagonal(view(psi, 1:p)),
            S2 + Diagonal(view(psi, p+1:2p)), K1, K2, V))
        C === nothing && return eltype(a)(1e20)
        residual = y - X * view(a, 1:q)
        return 0.5 * (length(y)*log(2pi) + logdet(C) + dot(residual, C \ residual))
    end
    function optimize_from(lower_loading)
        loadings = ntuple(i -> vcat(fill(0.5, ranks[i]),
            fill(lower_loading[i], length(ranges[i])-ranks[i])), 2)
        initial = vcat(beta_start, loadings..., psi_start)
        return Optim.optimize(objective, lower, upper, initial,
            Optim.Fminbox(Optim.LBFGS()),
            Optim.Options(g_tol=1e-8, iterations=600, outer_iterations=14);
            autodiff=:forward)
    end
    opt = optimize_from((0.0, 0.0))
    higher_rank = maximum(ranks) > 1
    if higher_rank || response_masked
        # Zero lower entries can select a poorer optimum after masking, or
        # converge to the rank-one solution in a higher-rank fit.
        alternative = optimize_from(higher_rank ? (0.1, -0.1) : (0.1, 0.1))
        function priority(result)
            value = Optim.minimum(result)
            valid = isfinite(value) && value < 1e20
            return (valid, valid && Optim.converged(result), valid ? -value : -Inf)
        end
        if priority(alternative) > priority(opt)
            opt = alternative
        end
    end
    minimum = Optim.minimum(opt)
    isfinite(minimum) && minimum < 1e20 ||
        throw(ArgumentError("No finite marginal fit was found for the exact two-kernel model."))
    # Snap active variances only if the observed likelihood remains feasible.
    estimate, value = _exact_pair_at_bound(objective, copy(Optim.minimizer(opt)), positives)
    H = ForwardDiff.hessian(objective, estimate)
    C = _chol_pd(H)
    covariance = C === nothing ? fill(NaN, q, q) : inv(C)[1:q,1:q]
    optimizer_converged = Optim.converged(opt) && isfinite(value) && value < 1e20
    status = !optimizer_converged ? :optimizer_failed :
             any(iszero, view(estimate, positives)) ? :boundary :
             C === nothing ? :non_positive_definite : :converged
    shared = _exact_pair_shared(estimate, p, ranks, ranges)
    psi = (estimate[unconstrained+1:unconstrained+p], estimate[unconstrained+p+1:end])
    return (; estimate, covariance, value, optimizer_converged, status, shared, psi)
end

function _check_exact_pair_weights(weights, units, wide, keep; include_responses=false)
    weights === nothing && return nothing
    n_input = wide ? length(unique(units)) : length(units)
    weights isa AbstractVector{<:Real} && !(eltype(weights) <: Bool) &&
        length(weights) == n_input ||
        throw(ArgumentError("Supply a numeric weights vector with one value per input row ($n_input)."))
    row_weights = wide ? repeat(weights; inner=div(length(units), n_input)) : weights
    retained = view(row_weights, keep)
    all(w -> isfinite(w) && w >= 0, retained) ||
        throw(ArgumentError("Weights for retained observations must be finite and nonnegative."))
    policy_weights = include_responses ? row_weights : retained
    # Nonfinite weights on missing positions are replaced by one in R's
    # include policy. Finite nonunit weights there still fail admission.
    all(w -> !isfinite(w) || isone(w), policy_weights) ||
        throw(ArgumentError("The exact two-kernel formula requires unit weights on retained observations."))
    return nothing
end

function _check_exact_pair_patterns(K1, K2, unit_ids, response_ids, labels)
    for response in eachindex(labels)
        units = unit_ids[findall(==(response), response_ids)]
        a = vec(K1[units, units])
        b = vec(K2[units, units])
        norm_a, norm_b = norm(a), norm(b)
        if length(units) >= 2 && norm_a > 0 && norm_b > 0
            a ./= norm_a
            b ./= norm_b
            norm(b - dot(a, b) * a) > 1e-8 && continue
        end
        throw(ArgumentError("The exact two-kernel formula requires distinct covariance patterns on the measurements for response $(labels[response])."))
    end
    return nothing
end

function _exact_pair_sampling_covariance(known_V, include_responses, n_input, keep)
    known_V === nothing && return nothing
    V = Matrix{Float64}(known_V)
    n = include_responses ? n_input : length(keep)
    positions = include_responses ? "input response position" : "retained measurement"
    size(V) == (n, n) ||
        throw(ArgumentError("known_V must have one row and column per $positions."))
    if n == length(keep)
        return V
    end
    # The include policy validates the supplied matrix before taking its
    # measured principal submatrix, including covariance at missing positions.
    all(isfinite, V) && isapprox(V, V'; rtol=1e-10, atol=0) ||
        throw(ArgumentError("known_V must be finite and symmetric for the exact Gaussian route."))
    tolerance = 1e-10 * max(1.0, maximum(abs, diag(V)))
    eigmin(Symmetric(V)) >= -tolerance ||
        throw(ArgumentError("known_V must be positive semidefinite for the exact Gaussian route."))
    return V[keep, keep]
end

function _fit_quoted_exact_pair(formula, data; unit, response, kernel_env, kernel_labels,
                                trait=nothing, cluster=nothing, known_V=nothing,
                                contrasts=Dict{Symbol,Any}(), integration=:laplace,
                                estimator=:ml, REML=false, missing=nothing, weights=nothing)
    integration in (:laplace, "laplace") && estimator in (:ml, "ml") && REML === false ||
        throw(ArgumentError("The exact two-kernel formula uses unpenalized Laplace ML."))
    (missing === nothing || (missing isa MissControl && missing.response in ("drop", "include") &&
      missing.predictor == "fail" && missing.engine == "laplace")) ||
        throw(ArgumentError("Use the drop or include response policy for this exact two-kernel formula."))
    include_responses = missing !== nothing && missing.response == "include"
    _, lhs, rhs = formula.args
    terms = _flatten_plus(rhs)
    kernels = filter(t -> _is_gaussian_unit_covariance_term(t, :kernel_latent), terms)
    length(kernels) == 2 ||
        throw(ArgumentError("An observation SD of zero requires two named kernel_latent terms."))
    specs = map(kernels) do term
        spec, rho = _quoted_kernel_spec(term)
        spec.unique === true && isone(rho) ||
            throw(ArgumentError("Use named kernels with unique = true and rho = 1."))
        return spec
    end
    names = (specs[1].name, specs[2].name)
    allunique(names) || throw(ArgumentError("The two kernel names must differ."))
    if kernel_labels isa NamedTuple
        all(in(names), keys(kernel_labels)) ||
            throw(ArgumentError("kernel_labels must use names present in the formula."))
    end
    unit_key = Symbol(something(unit, first(specs).group))
    all(spec -> spec.group === unit_key, specs) &&
        (cluster === nothing || Symbol(cluster) === unit_key) ||
        throw(ArgumentError("Use the same unit column in both kernel terms."))
    markers = filter(_is_known_sampling_term, terms)
    if known_V === nothing
        isempty(markers) || throw(ArgumentError("Supply known_V with meta_V."))
    else
        length(markers) == 1 && known_V isa AbstractMatrix{<:Real} ||
            throw(ArgumentError("Supply a real known_V matrix and one meta_V term."))
        _known_sampling_marker(only(markers))
    end
    fixed = filter(t -> !_is_known_sampling_term(t) &&
        !_is_gaussian_unit_covariance_term(t, :kernel_latent), terms)
    frame, measured, group, _, wide = _known_sampling_frame(lhs, data, unit_key, response, trait)
    has_intercept = isempty(fixed) || fixed == [1]
    response_means = !wide && length(fixed) == 2 && 0 in fixed && group in fixed
    has_intercept || response_means ||
        throw(ArgumentError("Use trait intercepts only in the exact two-kernel formula."))
    keep = findall(!ismissing, frame[measured])
    isempty(keep) && throw(ArgumentError("The exact two-kernel formula needs measured responses."))
    n_input = length(frame[measured])
    n_declared_responses = length(unique(frame[group]))
    _check_exact_pair_weights(weights, frame[unit_key], wide, keep; include_responses)
    prediction_frame = include_responses ? frame : map(col -> col[keep], frame)
    frame = include_responses && length(keep) != n_input ? map(col -> col[keep], frame) : prediction_frame
    values = frame[measured]
    all(v -> v isa Real && isfinite(v), values) ||
        throw(ArgumentError("Use finite measurements or missing."))
    prediction_design, fixed_names, fitted_rhs =
        _response_kernel_design(fixed, prediction_frame, (), group, wide; contrasts)
    X = frame === prediction_frame ? prediction_design : prediction_design[keep, :]
    unit_levels = sort(unique(prediction_frame[unit_key]))
    labels = sort(unique(frame[group]))
    length(labels) == n_declared_responses ||
        throw(ArgumentError("Measure each response at least once for the exact two-kernel formula."))
    unit_lookup = Dict(label => i for (i,label) in enumerate(unit_levels))
    response_lookup = Dict(label => i for (i,label) in enumerate(labels))
    ui = [unit_lookup[label] for label in frame[unit_key]]
    ti = [response_lookup[label] for label in frame[group]]
    K1, K2 = [_exact_pair_provider(spec, unit_levels, kernel_env, kernel_labels) for spec in specs]
    _check_exact_pair_patterns(K1, K2, ui, ti, labels)
    V = _exact_pair_sampling_covariance(known_V, include_responses, n_input, keep)
    ranks = (Int(specs[1].d), Int(specs[2].d))
    # Keep floating-point operations consistent across wide and long input.
    # The fitted frame and prediction keys retain their original order.
    order = sortperm(collect(zip(ui, ti)))
    ordered_V = V === nothing ? nothing : V[order, order]
    result = _exact_pair_box_fit(Float64.(values[order]), X[order, :],
        ui[order], ti[order], K1, K2, ordered_V, ranks;
        response_masked=length(keep) != n_input)
    return _ExactKernelPairFit(frame, X, prediction_frame, prediction_design,
        fixed_names, labels, unit_key, group,
        fitted_rhs, names, ranks, result.shared, result.psi, result.estimate,
        result.covariance, result.value, result.optimizer_converged, result.status)
end

modelframe(fit::_ExactKernelPairFit) = map(copy, fit.frame)
modelmatrix(fit::_ExactKernelPairFit) = copy(fit.design)
StatsAPI.coefnames(fit::_ExactKernelPairFit) = copy(fit.fixed_names)
coef(fit::_ExactKernelPairFit) =
    _GaussianNamedVector(fit.estimates[1:length(fit.fixed_names)], coefnames(fit))
stderror(fit::_ExactKernelPairFit) =
    _GaussianNamedVector(sqrt.(diag(fit.fixed_covariance)), coefnames(fit))
vcov(fit::_ExactKernelPairFit) =
    _GaussianNamedMatrix(copy(fit.fixed_covariance), coefnames(fit), Tuple(fit.fixed_names))
loglikelihood(fit::_ExactKernelPairFit) = -fit.objective
nobs(fit::_ExactKernelPairFit) = size(fit.design, 1)
dof(fit::_ExactKernelPairFit) = length(fit.estimates)
dof_residual(fit::_ExactKernelPairFit) = nobs(fit) - dof(fit)
aic(fit::_ExactKernelPairFit) = -2loglikelihood(fit) + 2dof(fit)
bic(fit::_ExactKernelPairFit) = -2loglikelihood(fit) + log(nobs(fit))*dof(fit)

"""
    extract_Sigma(fit::_ExactKernelPairFit; level, part=:total)

Report the named trait covariance for a fitted exact Gaussian kernel.
Use `part = :shared` for the loading contribution or `part = :unique`
for the unique diagonal. The separate sampling covariance is outside
the named components.
"""
function extract_Sigma(fit::_ExactKernelPairFit; level=:unit, part=:total, link_residual=:auto)
    part in (:total, "total", :shared, "shared", :unique, "unique", :psi, "psi") ||
        throw(ArgumentError("Use part = :total, :shared, or :unique."))
    link_residual in (:auto, "auto", :none, "none") ||
        throw(ArgumentError("Use link_residual = :auto or :none."))
    level in (:unit, "unit", :B, "B") && return nothing
    index = findfirst(==(Symbol(level)), fit.kernel_names)
    index === nothing && throw(ArgumentError("Use a fitted kernel name for level."))
    part = Symbol(part) === :psi ? :unique : Symbol(part)
    labels = fit.response_labels
    metadata = (; level=String(level), part=String(part),
        note=["Kernel tier '$(level)' uses the fixed dense multi-kernel engine path."])
    part === :unique &&
        return (; s=_GaussianNamedVector(copy(fit.unique_variances[index]), copy(labels)), metadata...)
    shared = fit.shared[index]
    covariance = part === :shared ? copy(shared) : shared + Diagonal(fit.unique_variances[index])
    named = _GaussianNamedMatrix(covariance, copy(labels), Tuple(labels))
    part === :shared && return (; Sigma=named, metadata...)
    correlation = _GaussianNamedMatrix(_cov2cor(covariance), copy(labels), Tuple(labels))
    return (; Sigma=named, R=correlation, metadata...)
end

"""
    predict(fit::_ExactKernelPairFit, [newdata]; type=:link, re_form=:all, format=:native)

Report the training fixed means used by the pinned exact-kernel prediction.
For fresh long rows, request `re_form = :zero` to use the fitted fixed design.
Use `format = :table` to include row keys. With
`missing = miss_control(response = "include")` on the fit, training
predictions include positions with missing responses.
"""
function predict(fit::_ExactKernelPairFit, data=nothing; newdata=nothing,
                 type=:link, re_form=:all, format=:native)
    type in (:response, "response", :link, "link") ||
        throw(ArgumentError("Use response or link scale."))
    format in (:native, :table) || throw(ArgumentError("Use format = :native or :table."))
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    fixed = _response_predict_fixed_only(re_form)
    fresh = data === nothing ? newdata : data
    unit, group = fit.unit_key, fit.response_key
    beta = collect(coef(fit))
    if fresh !== nothing
        fixed || throw(ArgumentError("Conditional prediction with new data for two named kernels is unavailable. Use re_form = :zero."))
        cols = Tables.columntable(fresh)
        haskey(cols, group) || throw(ArgumentError("newdata needs the fitted response label column."))
        labels = string.(cols[group])
        all(in(fit.response_labels), labels) ||
            throw(ArgumentError("newdata contains an unknown response label."))
        design = merge(cols, NamedTuple{(group,)}((labels,)))
        values = StatsModels.modelmatrix(fit.rhs, design) * beta
        return format === :native ? values : merge(map(collect, cols), (; est=values))
    end
    values = fit.prediction_design * beta
    format === :native && return values
    return NamedTuple{(unit, group, :est)}((copy(fit.prediction_frame[unit]),
        copy(fit.prediction_frame[group]), values))
end

fitted(fit::_ExactKernelPairFit; type=:response) = predict(fit; type)
