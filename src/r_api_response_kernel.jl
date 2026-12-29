# A dense kernel couples response columns. An IID source leaves them
# independent, with the same fitted coefficient covariance for each one.
struct _ResponseKernelFit
    beta::Vector{Float64}
    fixed_names::Vector{String}
    sigma_eps::Float64
    Sigma::Matrix{Float64}
    term::ColumnCoefTerm
    labels::Vector{String}
    K_rho::Union{Nothing,Matrix{Float64}}
    rho::Union{Nothing,Float64}
    kappa::Union{Nothing,Float64}
    nobs::Int
    loglik::Float64
    converged::Bool
    gradient_norm::Float64
    training::Union{Nothing,NamedTuple}
end

StatsAPI.coef(fit::_ResponseKernelFit) = copy(fit.beta)
StatsAPI.coefnames(fit::_ResponseKernelFit) = copy(fit.fixed_names)

"""
    vcov(fit::_ResponseKernelFit; corr = false)

Return the fitted fixed-effect covariance with both axes in
`coefnames(fit)` order. Fit with `se = true` to retain the relevant block
of the inverse joint observed information. Set `corr = true` for its
correlation matrix. An unusable information matrix gives missing
entries and a warning.
"""
function StatsAPI.vcov(fit::_ResponseKernelFit; corr::Bool = false)
    names = coefnames(fit)
    n = length(names)
    if n == 0
        return _GaussianNamedMatrix(zeros(0, 0), names, ())
    end
    covariance = fit.training === nothing ? nothing : get(fit.training, :fixed_covariance, nothing)
    covariance === nothing && throw(ArgumentError("fit with se = true to compute fixed-effect covariance"))
    values = if eltype(covariance) === Missing
        @warn "Fixed-effect covariance is unavailable because the fitted information is not positive definite."
        copy(covariance)
    else
        corr ? _cov2cor(covariance) : copy(covariance)
    end
    return _GaussianNamedMatrix(values, names, Tuple(names))
end

"""
    stderror(fit::_ResponseKernelFit)

Return the fixed-effect standard errors in `coefnames(fit)` order.
Uses the same retained covariance as `vcov(fit)`.
"""
StatsAPI.stderror(fit::_ResponseKernelFit) = sqrt.(diag(vcov(fit)))

"""
    confint(fit::_ResponseKernelFit; parm = nothing, level = 0.95, method = :wald)
    confint(fit::_ResponseKernelFit, parm; level = 0.95, method = :wald)

Fixed-effect Wald intervals for a Gaussian response-coefficient fit
computed with `se = true`. Select terms by name or one-based index. An
R-style selection such as `"b_fix[2]"` reports the selected fixed-effect
coordinates in fitted order. The same covariance supplies `vcov` and
`stderror`. The result is a matrix with named rows and percentage columns.
"""
function StatsAPI.confint(fit::_ResponseKernelFit; parm = nothing, kwargs...)
    return confint(fit, parm; kwargs...)
end

function StatsAPI.confint(fit::_ResponseKernelFit, parm; level::Real = 0.95, method = :wald)
    0 < level < 1 || throw(ArgumentError("level must be strictly between zero and one."))
    method isa Union{Symbol,AbstractString} && method in (:wald, "wald") ||
        throw(ArgumentError("Gaussian response coefficients support fixed-effect Wald intervals."))
    errors = coalesce.(stderror(fit), NaN)
    terms = coefnames(fit)
    selectors = parm isa AbstractVector ? parm : [parm]
    aliases = ["b_fix[$i]" for i in eachindex(terms)]
    if !isempty(selectors) && all(x -> x isa AbstractString && x in aliases, selectors)
        indices = findall(in(selectors), aliases)
        terms = aliases
    else
        indices = _julia_bridge_ci_indices(parm, terms)
    end
    center = fit.beta[indices]
    halfwidth = -quantile(Normal(), (1 - level) / 2) .* errors[indices]
    return _confidence_matrix((lower = center .- halfwidth, upper = center .+ halfwidth),
                              terms[indices], level)
end

StatsAPI.loglikelihood(fit::_ResponseKernelFit) = fit.loglik
StatsAPI.nobs(fit::_ResponseKernelFit) = fit.nobs
function StatsAPI.fitted(fit::_ResponseKernelFit; type = :response)
    type in (:response, :link, "response", "link") ||
        throw(ArgumentError("fitted type must be response or link for Gaussian coefficients"))
    return copy(fit.training.fitted)
end
modelframe(fit::_ResponseKernelFit) = map(copy, fit.training.frame)
modelmatrix(fit::_ResponseKernelFit) = copy(fit.training.matrix)
function StatsAPI.dof(fit::_ResponseKernelFit)
    q = length(fit.term.basis)
    covariance_parameters = fit.term.correlated ? _chol_cov_npar(q) : q
    return length(fit.beta) + 1 + covariance_parameters + (fit.term.rho_mode === :estimated || fit.term.source === :spatial)
end

StatsAPI.dof_residual(fit::_ResponseKernelFit) = nobs(fit) - dof(fit)

function StatsAPI.aic(fit::_ResponseKernelFit; k::Real = 2)
    _warn_ic_not_converged!(fit)
    return k * dof(fit) - 2 * loglikelihood(fit)
end

function StatsAPI.bic(fit::_ResponseKernelFit)
    _warn_ic_not_converged!(fit)
    return log(nobs(fit)) * dof(fit) - 2 * loglikelihood(fit)
end

function extract_Sigma(fit::_ResponseKernelFit; level = nothing, part = :total)
    term = fit.term
    expected = term.helper in _RESPONSE_COLUMN_SLOPES ? :column_slope : :column_coef
    level === nothing && (level = expected)
    level in (expected, String(expected)) ||
        throw(ArgumentError("use level = :$expected for this response kernel"))
    mode = term.correlated || (expected === :column_slope && length(term.basis) == 1) ? :dep : :indep
    part in (:total, "total", mode, String(mode)) ||
        throw(ArgumentError("use part = :total or :$mode for the fitted bar"))
    labels = copy(fit.labels)
    iid = term.source === :iid
    source_type = term.helper === :slope ? "ordinary" :
                  term.helper === :phylo_slope ? "phylo" : String(term.source)
    source = (type = source_type, grouping = term.group, labels)
    if term.source === :kernel
        source = (; source..., name = term.payload.name, scale = "as_supplied")
    elseif term.source === :spatial
        mesh = term.payload.mesh
        order = _response_source_order(labels, mesh.row_labels)
        source = (; source..., coordinates = mesh.loc_xy[order, :],
                  coordinate_columns = copy(mesh.xy_cols), coordinate_units = "as_supplied",
                  kappa = fit.kappa, practical_range = sqrt(8) / fit.kappa,
                  normalization = "exact_projected_unit_diagonal", K_column = copy(fit.K_rho))
    end
    covariance = copy(fit.Sigma)
    common = (Sigma = covariance, R = _cov2cor(covariance), level = expected, part = mode, source)
    if expected === :column_slope
        return (; common..., predictors = copy(term.basis), column_labels = copy(labels))
    end
    return (; common..., basis = copy(term.basis), rho = fit.rho,
             rho_status = iid ? "not_applicable" : String(term.rho_mode),
             K_rho = iid ? nothing : copy(fit.K_rho))
end

function _response_kernel_spec(term, kernel_env)
    kind = first(term.args)
    slots = if kind in (:column_coef, :slope)
        (:formula,)
    elseif kind === :kernel_slope
        (:formula, :K, :name)
    elseif kind === :phylo_coef
        (:formula, :tree, :vcv, :rho)
    elseif kind === :phylo_slope
        (:formula, :tree, :vcv, :A, :Ainv)
    elseif kind === :animal_coef
        (:formula, :pedigree, :A, :Ainv, :rho)
    elseif kind === :animal_slope
        (:formula, :pedigree, :A, :Ainv)
    elseif kind === :spatial_coef
        (:formula, :mesh, :rho)
    elseif kind === :spatial_slope
        (:formula, :mesh)
    else
        (:formula, :K, :name, :rho)
    end
    required = kind === :kernel_slope ? :K : kind === :spatial_slope ? :mesh : nothing
    options = _quoted_kernel_options(term, slots; required_keyword = required)
    formula = get(options, :formula, nothing)
    formula isa Expr || throw(ArgumentError("$kind requires a coefficient bar formula"))
    kind === :column_coef && return column_coef(formula)
    kind === :slope && return slope(formula)
    rho = get(options, :rho, kind in (:animal_coef, :spatial_coef) ? 1 : nothing)
    (rho === :nothing || rho === QuoteNode(:nothing)) && (rho = nothing)
    if kind in (:phylo_coef, :animal_coef, :phylo_slope, :animal_slope)
        return _response_relationship_term(kind, formula, options, kernel_env, rho)
    elseif kind in (:spatial_coef, :spatial_slope)
        mesh = _resolve_response_source(:mesh, get(options, :mesh, nothing), kernel_env)
        mesh isa GllvmTMBMesh || throw(ArgumentError("$kind requires a mesh built by make_mesh"))
        kind === :spatial_slope && return spatial_slope(formula; mesh)
        rho === nothing || rho isa Real || throw(ArgumentError("rho must be numeric or nothing"))
        return spatial_coef(formula, mesh; rho)
    end
    K = _resolve_kernel(get(options, :K, nothing), kernel_env)
    K isa AbstractSparseMatrix && throw(ArgumentError("$kind requires a dense kernel"))
    name = get(options, :name, "kernel")
    name isa AbstractString && !isempty(strip(name)) || throw(ArgumentError("name must be nonempty"))
    if kind === :kernel_slope
        formula = _column_slope_formula(formula, kind)
        return _column_coef_term(kind, :kernel, formula; rho = 1.0, rho_mode = :fixed,
                                 payload = (; K, name = String(name)))
    end
    return kernel_coef(formula, K; name, rho)
end

function _response_kernel_matrix(term::ColumnCoefTerm, labels, kernel_labels)
    if term.source in (:phylo, :animal)
        return _response_relationship_matrix(term, labels, kernel_labels)
    end
    K = term.payload.K
    supplied = kernel_labels === nothing ? labels : string.(collect(kernel_labels))
    order = _response_source_order(labels, supplied)
    size(K) == (length(supplied), length(supplied)) ||
        throw(DimensionMismatch("matrix size must match the number of kernel labels"))
    all(x -> x isa Real && isfinite(x), K) ||
        throw(ArgumentError("the response covariance must contain finite real entries"))
    ordered = Matrix{Float64}(K[order, order])
    all(isfinite, ordered) && issymmetric(ordered) && isposdef(Symmetric(ordered)) ||
        throw(ArgumentError("the response kernel must be finite, symmetric and positive definite"))
    return ordered
end

include("r_api_response_relationship.jl")
include("r_api_response_spatial.jl")
include("r_api_response_kernel_design.jl")
include("r_api_response_kernel_projection.jl")
include("r_api_response_kernel_predict.jl")
include("r_api_response_kernel_simulate.jl")

function _fit_quoted_response_kernel(lhs, parts, data; unit, response, kernel_env, kernel_labels,
                                    column_data = nothing, contrasts = Dict{Symbol,Any}(),
                                    missing::MissControl = miss_control(), se::Bool = false,
                                    iterations::Integer = 400, g_tol::Real = 1e-7)
    term_expr, fixed = parts
    term = _response_kernel_spec(term_expr, kernel_env)
    term.helper in _RESPONSE_COLUMN_SLOPES && !(lhs isa Symbol) &&
        throw(ArgumentError("$(term.helper) requires long-format data"))
    missing.predictor == "fail" && missing.engine == "laplace" ||
        throw(ArgumentError("response-column coefficient formulas require predictor = \"fail\" and engine = \"laplace\""))
    missing.response in ("drop", "include") ||
        throw(ArgumentError("response must be \"drop\" or \"include\" in miss_control"))
    group = Symbol(term.group)
    labels, frame, measured, wide = _response_kernel_frame(lhs, data, unit, response, group)
    frame, metadata = _response_kernel_metadata(frame, column_data, group, labels)
    if missing.response == "drop"
        include_rows = .!ismissing.(frame[measured])
        frame = map(column -> column[include_rows], frame)
    end
    observed = .!ismissing.(frame[measured])
    any(observed) || throw(ArgumentError("at least one measurement must be observed"))
    K = if term.source === :iid
        isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("column_coef is IID and does not take kernel_env or kernel_labels"))
        nothing
    elseif term.source === :spatial
        kernel_labels === nothing ||
            throw(ArgumentError("the labelled mesh supplies spatial response labels"))
        _response_spatial_source(term, labels)
    else
        _response_kernel_matrix(term, labels, kernel_labels)
    end
    Z = _response_kernel_basis(term, frame)
    X, names, rhs = _response_kernel_design(fixed, frame, metadata, group, wide; contrasts)
    index = Dict(label => i for (i, label) in enumerate(labels))
    ids = [index[label] for label in frame[group]]
    used_X = X[observed, :]
    unit_key = unit === nothing ? (haskey(frame, :unit) ? :unit : :site) : Symbol(unit)
    training = (columns = frame, frame = _response_kernel_model_frame(frame, measured, fixed, metadata, group, wide, observed),
                matrix = used_X, X, Z, ids, rhs, unit_key, wide, measured)
    # Give equivalent wide and long tables the same summation order while
    # leaving the training frame and fitted values in caller-facing order.
    rows = findall(observed)
    order = rows[sortperm(collect(zip(ids[rows], frame[unit_key][rows])))]
    return _fit_response_kernel(Float64.(frame[measured][order]), X[order, :], names,
                                Z[order, :], ids[order], K, labels, term; g_tol, iterations, training, se)
end

# Matrix helpers use a common basis and response-major stacking.
function _fit_response_kernel(Y::AbstractMatrix, X, names, Z, K, labels, term; g_tol, iterations)
    n, p = size(Y)
    return _fit_response_kernel(vec(Y), X, names, repeat(Z, p, 1),
                                repeat(1:p; inner = n), K, labels, term; g_tol, iterations)
end

function _fit_response_kernel(y, X, fixed_names, Z, ids, K, labels, term;
                              g_tol, iterations, training = nothing, se::Bool = false)
    p, q, k = length(labels), size(Z, 2), size(X, 2)
    projection = _response_kernel_project(y, X, Z, ids, p)
    m = size(projection.projected, 1)
    Xp, yp = projection.Xp, projection.yp
    XpXp, Xpyp = Xp' * Xp, Xp' * yp
    iid = K === nothing
    spatial = K isa _ResponseSpatialSource
    Kdiag = iid || spatial ? nothing : Diagonal(diag(K))
    Koff = iid || spatial ? nothing : K - Kdiag
    estimate = term.rho_mode === :estimated
    estimate && iszero(Koff) && throw(ArgumentError("a diagonal kernel cannot identify rho; fix rho explicitly"))
    qpar = term.correlated ? _chol_cov_npar(q) : q
    function parameters(theta)
        sigma = exp(theta[1])
        L = _column_coef_factor(view(theta, 2:(qpar + 1)), q, term.correlated)
        rho = estimate ? inv(1 + exp(-theta[end])) : term.rho
        return sigma, L, rho
    end
    function evaluate(theta; conditional = false, coefficients = nothing)
        sigma, L, rho = parameters(theta)
        s2 = sigma^2
        if !isfinite(s2) || s2 <= 0 || !all(isfinite, L)
            return oftype(sigma, Inf), nothing, nothing
        end
        source = if spatial
            _response_spatial_kernel(K, theta[end])
        else
            iid ? nothing : Kdiag + rho * Koff
        end
        spatial && source === nothing && return oftype(sigma, Inf), nothing, nothing
        whitening = _response_kernel_whiten(projection, L, source, s2; conditional)
        whitening === nothing && return oftype(sigma, Inf), nothing, nothing
        whitened, logdet_v, score = whitening
        wx, wy = view(whitened, :, 1:k), view(whitened, :, k + 1)
        beta = if coefficients === nothing
            fixed_factor = cholesky(Symmetric(wx' * wx + XpXp / s2); check = false)
            issuccess(fixed_factor) || return oftype(sigma, Inf), nothing, nothing
            fixed_factor \ (wx' * wy + Xpyp / s2)
        else
            coefficients
        end
        remainder = wy - wx * beta
        nll = (length(y) * log(2π) + logdet_v + (length(y) - m) * log(s2) +
               sum(abs2, remainder) + sum(abs2, yp - Xp * beta) / s2) / 2
        return nll, beta, conditional ? score(remainder) : nothing
    end
    scale = max(std(y - X * (X \ y)), 0.01)
    theta = zeros(qpar + 1 + (estimate || spatial))
    theta[1] = log(scale)
    index = 2
    for j in 1:q
        theta[index] = log(scale / 2)
        index += term.correlated ? q - j + 1 : 1
    end
    objective = first ∘ evaluate
    result = optimize(objective, theta, LBFGS(),
                      Optim.Options(; iterations = Int(iterations), g_tol); autodiff = :forward)
    best = Optim.minimizer(result)
    minimum_nll, fitted_beta, fitted_score = evaluate(best; conditional = training !== nothing)
    isfinite(minimum_nll) || throw(ArgumentError("the response coefficient fit found no finite solution"))
    fitted_sigma, fitted_factor, fitted_rho = parameters(best)
    fitted_covariance = fitted_factor * fitted_factor'
    fitted_kernel = if spatial
        _response_spatial_kernel(K, best[end])
    else
        iid ? nothing : Matrix(Kdiag + fitted_rho * Koff)
    end
    kappa = spatial ? exp(best[end]) : nothing
    gradient = maximum(abs, ForwardDiff.gradient(objective, best))
    retained = if training === nothing
        nothing
    else
        scores = hcat([R' * fitted_score[rows] for (R, rows) in zip(projection.factors, projection.ranges)]...)
        effects = fitted_covariance * scores
        fitted_kernel === nothing || (effects = effects * fitted_kernel)
        fixed = training.X * fitted_beta
        means = fixed + vec(sum(training.Z .* effects[:, training.ids]'; dims = 2))
        prediction_se, fixed_covariance = if se
            # The fixed block of the inverse joint information accounts for
            # fitted covariance parameters. The profiled Hessian alone drops it.
            joint_nll(pars) = first(evaluate(view(pars, (k + 1):length(pars));
                                             coefficients = view(pars, 1:k)))
            joint_pars = vcat(fitted_beta, best)
            information = if spatial
                # The sparse mesh supplies first derivatives through CHOLMOD.
                _fit_fd_hessian_from_gradient(x -> ForwardDiff.gradient(joint_nll, x), joint_pars)
            else
                ForwardDiff.hessian(joint_nll, joint_pars)
            end
            factor = all(isfinite, information) ?
                     cholesky(Symmetric(information); check = false) : nothing
            if factor === nothing || !issuccess(factor)
                fill(missing, length(fixed)), fill(missing, k, k)
            else
                # Select the fixed-effect columns of the inverse factor.
                basis = Matrix{Float64}(I, length(joint_pars), k)
                solved = factor.L \ basis
                errors = vec(sqrt.(sum(abs2, solved * training.X'; dims = 1)))
                errors, solved' * solved
            end
        else
            nothing, nothing
        end
        (; columns = training.columns, frame = training.frame, matrix = training.matrix,
           fitted = means, fixed, rhs = training.rhs, unit_key = training.unit_key,
           wide = training.wide, measured = training.measured, prediction_se, fixed_covariance)
    end
    return _ResponseKernelFit(fitted_beta, fixed_names, fitted_sigma, fitted_covariance,
                              term, labels, fitted_kernel, fitted_rho, kappa, length(y), -minimum_nll,
                              Optim.converged(result) && gradient <= g_tol, gradient, retained)
end
