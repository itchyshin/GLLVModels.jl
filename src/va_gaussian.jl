function _wide_va_response_data(::Normal, specs, data, group, unit)
    columns, units = _wide_response_columns(data, [term.success for term in specs], group, unit;
                                            allow_missing = true)
    values = _wide_gaussian_responses(columns)
    observed = .!ismissing.(values)
    return coalesce.(values, 0.0), nothing, all(observed) ? nothing : observed, units
end

function _wide_va_response_data(::Lognormal, specs, data, group, unit)
    columns, units = _wide_response_columns(data, [term.success for term in specs], group, unit;
                                            allow_missing = true)
    values = _wide_gaussian_responses(columns)
    observed = .!ismissing.(values)
    # A placeholder of one becomes zero on the log scale and contributes
    # neither a fitted log response nor a Jacobian term.
    positive = coalesce.(values, 1.0)
    all(>(0), positive) || throw(ArgumentError("Lognormal VA requires strictly positive measured responses."))
    return log.(positive), nothing, all(observed) ? nothing : observed, units
end

function _gaussian_va_conditional(loadings, variances, centered)
    weighted = loadings ./ variances
    precision = cholesky(Symmetric(I + transpose(loadings) * weighted))
    covariance = Symmetric(inv(precision))
    return precision \ (transpose(weighted) * centered), covariance
end

function _fit_va_model(::Union{Normal,Lognormal}, Y, N; rank, mask, gh_nodes)
    p, n = size(Y)
    _ledermann_pervar_k_admissible(p, rank) ||
        throw(ArgumentError("Gaussian and Lognormal variational fitting requires the Ledermann bound " *
                            "(p - d)^2 >= p + d for identifiable loadings and response variances."))
    fit = fit_gaussian_pervar_gllvm(Y; K = rank, mask, method = :lbfgs, g_tol = 1e-8)
    means, variances = zeros(n, rank), ones(n, rank)
    logdiag = zeros(n, rank)
    off = rank == 2 ? zeros(n) : Float64[]

    function record!(units, responses)
        centered = view(Y, responses, units) .- view(fit.β, responses)
        m, covariance = _gaussian_va_conditional(view(fit.Λ, responses, :), view(fit.φ², responses), centered)
        factor = cholesky(covariance).L
        means[units, :] .= transpose(m)
        variances[units, :] .= transpose(diag(covariance))
        logdiag[units, :] .= transpose(log.(diag(factor)))
        rank == 2 && (off[units] .= factor[2, 1])
        return nothing
    end

    # The Gaussian variational optimum is the exact Gaussian conditional.
    # Complete rows share one factorization. A wholly unmeasured retained
    # unit keeps the initialized standard-normal prior.
    if mask === nothing
        record!(axes(Y, 2), axes(Y, 1))
    else
        for i in axes(Y, 2)
            rows = view(mask, :, i)
            any(rows) && record!(i:i, rows)
        end
    end
    return fit, means, variances, logdiag, off
end

_va_family_link(::Normal) = "gaussian", "identity"
_va_family_link(::Lognormal) = "lognormal", "log"
_va_scale_parameters(::Normal, fit) = fill("log_sigma", length(fit.φ²)), log.(sqrt.(fit.φ²))
_va_scale_parameters(::Lognormal, fit) = fill("log_sigma_lognormal", length(fit.φ²)), log.(sqrt.(fit.φ²))
_va_elbo(::Lognormal, fit, logged) = fit.loglik - sum(logged)
