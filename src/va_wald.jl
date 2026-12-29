_va_wald_data(family, Y, N, mask) = nothing
_va_wald_data(family::Union{Normal,Lognormal,Poisson,Binomial,_VABinomialLink,Gamma,NegativeBinomial}, Y, N, mask) =
    _VAWaldData(Y, N, mask)

# At the optimum of the Gaussian variational posterior, the profiled
# objective is the exact marginal likelihood. Group units by observed
# responses so each covariance factorization is used for the whole group.
function _va_gaussian_wald_information(fit, data)
    Y, observed = data.responses, data.observed
    p, n = size(Y)
    rank = size(fit.fit.Λ, 2)
    cutoff = p + rr_theta_len(p, rank)
    groups = Dict{Tuple{Vararg{Int}},Vector{Int}}()
    for i in axes(Y, 2)
        rows = observed === nothing ? Tuple(axes(Y, 1)) : Tuple(findall(view(observed, :, i)))
        isempty(rows) || push!(get!(Vector{Int}, groups, rows), i)
    end
    θ = vcat(fit.fit.β, pack_lambda(fit.fit.Λ), log.(sqrt.(fit.fit.φ²)))
    function objective(a)
        beta = view(a, 1:p)
        loadings = unpack_lambda(view(a, (p+1):cutoff), p, rank)
        covariance = loadings * loadings' + Diagonal(exp.(2 .* view(a, (cutoff+1):length(a))))
        value = zero(eltype(a))
        for (key, cols) in groups
            rows = collect(key)
            factor = cholesky(Symmetric(covariance[rows, rows]))
            residuals = Y[rows, cols] .- beta[rows]
            value += (length(cols) * logdet(factor) + sum(abs2, factor.L \ residuals)) / 2
        end
        return value
    end
    return ForwardDiff.hessian(objective, θ)
end

_va_wald_count_value(family::Union{Binomial,Poisson}, y, n, μ, v, nodes, weights) =
    first(_va_count_cell(family, y, n, μ, v, nodes, weights))
_va_wald_count_value(family::_VABinomialLink, y, n, μ, v, nodes, weights) =
    first(_va_link_cell(family.link, y, n, μ, v, nodes, weights))

_va_wald_cell(family, shape, y, n, μ, v, nodes, weights) =
    _va_wald_count_value(family, y, n, μ, v, nodes, weights)
_va_wald_cell(::Gamma, logshape, y, n, μ, v, nodes, weights) =
    first(_va_gamma_cell(logshape, log(y), μ, v))
_va_wald_cell(::NegativeBinomial, logsize, y, n, μ, v, nodes, weights) =
    first(_va_nb2_cell(logsize, y, μ, v, nodes, weights))

# Build only one unit block at a time. The posterior coordinates have
# disjoint supports across units, so the sum of these Schur complements
# is the profiled information without constructing the full joint matrix.
function _va_posterior_wald_information(fit, data)
    Y, N, observed = data.responses, data.trials, data.observed
    p, n = size(Y)
    rank = size(fit.fit.Λ, 2)
    loading_stop = p + rr_theta_len(p, rank)
    has_shape = fit.family isa Union{Gamma,NegativeBinomial}
    main = vcat(fit.fit.β, pack_lambda(fit.fit.Λ))
    has_shape && append!(main, fit.fit.logshape)
    k = length(main)
    info = zeros(k, k)
    nodes, weights = _gauss_hermite(fit.gh_nodes)
    for i in axes(Y, 2)
        rows = observed === nothing ? axes(Y, 1) : findall(view(observed, :, i))
        isempty(rows) && continue
        post = vcat(view(fit.means, i, :), view(fit.cholesky_logdiag, i, :))
        rank == 2 && push!(post, fit.cholesky_off[i])
        function objective(a)
            beta = view(a, 1:p)
            loadings = unpack_lambda(view(a, (p+1):loading_stop), p, rank)
            mean = view(a, (k+1):(k+rank))
            logdiag = view(a, (k+rank+1):(k+2rank))
            factor = Matrix(Diagonal(exp.(logdiag)))
            rank == 2 && (factor[2, 1] = a[end])
            value = (sum(abs2, mean) + sum(abs2, factor) - rank) / 2 - sum(logdiag)
            for j in rows
                loading = view(loadings, j, :)
                location = beta[j] + dot(loading, mean)
                variance = sum(abs2, transpose(factor) * loading)
                trials = N === nothing ? 1 : N[j, i]
                shape = has_shape ? a[loading_stop + j] : nothing
                value -= _va_wald_cell(fit.family, shape, Y[j, i], trials, location,
                                       variance, nodes, weights)
            end
            return value
        end
        H = ForwardDiff.hessian(objective, vcat(main, post))
        all(isfinite, H) || throw(ArgumentError("The variational Hessian contains nonfinite values."))
        rest = (k+1):size(H, 1)
        local_factor = lu(view(H, rest, rest); check = false)
        issuccess(local_factor) || throw(ArgumentError("A unit's variational information block is singular."))
        cross = view(H, rest, 1:k)
        info .+= view(H, 1:k, 1:k) - transpose(cross) * (local_factor \ cross)
    end
    return info
end

function _va_wald_covariance(fit::_VariationalFit)
    data = fit.wald_data
    fit.fit.converged && data !== nothing || throw(ArgumentError(
        "Fixed-effect VA-Wald inference requires a converged supported variational fit with its retained data."))
    info = fit.family isa Union{Normal,Lognormal} ?
        _va_gaussian_wald_information(fit, data) : _va_posterior_wald_information(fit, data)
    all(isfinite, info) || throw(ArgumentError("The profiled variational information contains nonfinite values."))
    factor = cholesky(Symmetric((info + transpose(info)) / 2); check = false)
    issuccess(factor) || throw(ArgumentError("The profiled variational information is not positive definite."))
    p = length(fit.responses)
    beta = factor \ Matrix{Float64}(I, size(info, 1), p)
    covariance = Matrix(Symmetric(view(beta, 1:p, :)))
    all(isfinite, covariance) || throw(ArgumentError("The fixed-effect covariance contains nonfinite values."))
    return covariance
end

_va_wald_names(fit) = string.("trait", fit.responses)
function _va_wald_selection(parm, labels)
    parm === nothing && return eachindex(labels)
    requested = parm isa Union{AbstractVector,Tuple} ? parm : (parm,)
    if all(i -> i isa Real && !(i isa Bool), requested)
        all(i -> isfinite(i) && 1 <= i < length(labels) + 1, requested) ||
            throw(ArgumentError("Numeric parm indices are outside the fixed-effect block."))
        return [trunc(Int, i) for i in requested]
    end
    all(i -> i isa AbstractString, requested) ||
        throw(ArgumentError("Use fixed-effect labels or numeric indices for parm."))
    indices = [findfirst(==(name), labels) for name in requested]
    any(isnothing, indices) && throw(ArgumentError("Unknown fixed-effect label in parm."))
    return Int[index for index in indices]
end

function _va_wald_format(value, format, field)
    format === :matrix && return value
    format === :report || throw(ArgumentError("Set format to :matrix or :report."))
    return merge(NamedTuple{(field,)}((value,)),
                 (; route = "va_wald_profile_schur", calibrated = false,
                    uncertainty_basis = "VA-Wald profiled Schur information"))
end

"""
    vcov(fit::_VariationalFit; format = :matrix)

Return the fixed-effect covariance from the profiled variational information
for a converged wide Gaussian, Lognormal, Poisson, binomial, Gamma or NB2
variational fit.
The covariance includes the effect of fitting the other global parameters
and each unit's variational posterior. Use `format = :report` to return the
labeled covariance with its inference route and `calibrated = false`.
"""
function vcov(fit::_VariationalFit; format::Symbol = :matrix)
    covariance = _va_wald_covariance(fit)
    labels = _va_wald_names(fit)
    return _va_wald_format(_GaussianNamedMatrix(covariance, labels, Tuple(labels)), format, :covariance)
end

"""
    confint(fit::_VariationalFit; parm = nothing, level = 0.95, method = :wald, format = :matrix)
    confint(fit::_VariationalFit, parm; kwargs...)

Compute fixed-effect VA-Wald intervals at the requested confidence level.
Use coefficient indices or the fitted labels in `parm`. The result keeps
their requested order and repetitions. The covariance and intervals are
uncalibrated. Use `format = :report` for the inference metadata.
"""
confint(fit::_VariationalFit; parm = nothing, kwargs...) = confint(fit, parm; kwargs...)

function confint(fit::_VariationalFit, parm; level = 0.95, method = :wald, format::Symbol = :matrix)
    (method === :wald || isequal(method, "wald")) ||
        throw(ArgumentError("Fixed-effect variational intervals use method = :wald."))
    level isa Real && !(level isa Bool) && isfinite(level) && 0 < level < 1 ||
        throw(ArgumentError("level must be a finite number strictly between zero and one."))
    labels = _va_wald_names(fit)
    indices = _va_wald_selection(parm, labels)
    covariance = _va_wald_covariance(fit)
    center = fit.fit.β[indices]
    critical = Distributions.cquantile(Normal(), (1 - level) / 2)
    radius = critical .* sqrt.(diag(covariance)[indices])
    columns = (@sprintf("%.15g%%", 50 * (1 - level)), @sprintf("%.15g%%", 50 * (1 + level)))
    intervals = _GaussianNamedMatrix(hcat(center - radius, center + radius), labels[indices], columns)
    return _va_wald_format(intervals, format, :intervals)
end
