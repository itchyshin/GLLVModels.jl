# Rank-two count VA for the quoted wide API. The low-level Binomial
# and Poisson solvers still use a diagonal variational covariance.
_va_softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
function _va_logistic(x)
    x >= 0 && return inv(1 + exp(-x))
    e = exp(x)
    return e / (1 + e)
end

# Match the pinned evaluator's Taylor branch near zero variance. Its
# derivatives avoid division by the projected standard deviation at zero.
function _va_rank_two_softplus(μ, v, nodes, weights)
    if v <= 1e-6
        p = _va_logistic(μ)
        pq = p * (1 - p)
        p2, p3 = p^2, p^3
        a = 1 - 6p + 6p2
        b = 1 - 30p + 150p2 - 240p3 + 120p^4
        f4, f6 = pq * a, pq * b
        f3 = pq * (1 - 2p)
        f5 = f3 * a + pq^2 * (-6 + 12p)
        f7 = f3 * b + pq^2 * (-30 + 300p - 720p2 + 480p3)
        return (_va_softplus(μ) + v * pq / 2 + v^2 * f4 / 8 + v^3 * f6 / 48,
                p + v * f3 / 2 + v^2 * f5 / 8 + v^3 * f7 / 48,
                pq / 2 + v * f4 / 4 + v^2 * f6 / 16)
    end
    scale = sqrt(2v)
    expected, dμ, dscale = zero(μ), zero(μ), zero(μ)
    for (node, weight) in zip(nodes, weights)
        η = μ + scale * node
        slope = _va_logistic(η)
        expected += weight * _va_softplus(η)
        dμ += weight * slope
        dscale += weight * slope * node
    end
    normalizer = inv(sqrt(π))
    return normalizer * expected, normalizer * dμ, normalizer * dscale / scale
end

function _va_count_cell(::Binomial, y, trials, μ, v, nodes, weights)
    expectation, dμ, dv = _va_rank_two_softplus(μ, v, nodes, weights)
    return _logbinom(trials, y) + y * μ - trials * expectation, y - trials * dμ, -trials * dv
end

function _va_count_cell(::Poisson, y, trials, μ, v, nodes, weights)
    rate = exp(μ + v / 2)
    return y * μ - rate - loggamma(y + 1), y - rate, -rate / 2
end

# φ = (posterior means, log Cholesky diagonal, strict lower entry).
# For a row λ, the GH variance is ‖L'λ‖². The KL term uses tr(LL')
# and logdet(LL'), with the point-model gradient evaluated at fixed φ.
function _va_rank_two_site!(G, φ, y, trials, observed, β, Λ, nodes, weights,
                           gβ = nothing, gΛ = nothing; family = Binomial())
    m1, m2, logd1, logd2, off = φ
    d1, d2 = exp(logd1), exp(logd2)
    penalty = (d1^2 + d2^2 + off^2 + m1^2 + m2^2) / 2
    if !isfinite(penalty)
        G === nothing || fill!(G, zero(eltype(G)))
        return oftype(penalty, Inf)
    end
    elbo = 1 + logd1 + logd2 - penalty
    G === nothing || (G .= (m1, m2, d1^2 - 1, d2^2 - 1, off))
    for t in eachindex(y)
        observed !== nothing && !observed[t] && continue
        λ1, λ2 = Λ[t, 1], Λ[t, 2]
        μ = β[t] + λ1 * m1 + λ2 * m2
        proj1, proj2 = λ1 * d1 + λ2 * off, λ2 * d2
        trial_count = trials === nothing ? nothing : trials[t]
        value, dmean, dv = _va_count_cell(family, y[t], trial_count, μ, proj1^2 + proj2^2, nodes, weights)
        if !isfinite(value)
            G === nothing || fill!(G, zero(eltype(G)))
            return oftype(value, Inf)
        end
        elbo += value
        dproj1, dproj2 = 2dv * proj1, 2dv * proj2
        if G !== nothing
            G[1] -= dmean * λ1
            G[2] -= dmean * λ2
            G[3] -= dproj1 * λ1 * d1
            G[4] -= dproj2 * λ2 * d2
            G[5] -= dproj1 * λ2
        end
        if gβ !== nothing
            gβ[t] -= dmean
            gΛ[t, 1] -= dmean * m1 + dproj1 * d1
            gΛ[t, 2] -= dmean * m2 + dproj1 * off + dproj2 * d2
        end
    end
    return -elbo
end

_fit_va_count_diagonal(::Binomial, Y, N; K, gh_nodes, mask) =
    fit_binomial_gllvm_va(Y; N, K, gh_nodes, mask)
_fit_va_count_diagonal(::Poisson, Y, N; K, gh_nodes, mask) =
    fit_poisson_gllvm_va(Y; K, mask)

function _fit_va_count_rank_two(family, Y, N; mask, gh_nodes)
    start = _fit_va_count_diagonal(family, Y, N; K = 2, gh_nodes, mask)
    p, n = size(Y)
    θ0 = vcat(start.β, pack_lambda(start.Λ))
    nodes, gh_weights = _gauss_hermite(gh_nodes)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    inner_options = Optim.Options(g_tol = 1e-8, iterations = 100)

    function profile!(F, G, θ, posterior = nothing)
        β = view(θ, 1:p)
        Λ = unpack_lambda(view(θ, (p + 1):length(θ)), p, 2)
        gβ = G === nothing ? nothing : zeros(p)
        gΛ = G === nothing ? nothing : zeros(p, 2)
        value = 0.0
        for unit in axes(Y, 2)
            observed = mask === nothing ? nothing : view(mask, :, unit)
            if observed !== nothing && !any(observed)
                posterior === nothing || fill!(view(posterior, unit, :), 0)
                continue
            end
            y = view(Y, :, unit)
            trials = N === nothing ? nothing : view(N, :, unit)
            function unit_fg!(F, G, φ)
                objective = _va_rank_two_site!(G, φ, y, trials, observed, β, Λ, nodes, gh_weights; family)
                return F === nothing ? nothing : objective
            end
            result = Optim.optimize(Optim.only_fg!(unit_fg!), zeros(5), method, inner_options)
            φ = Optim.minimizer(result)
            value += Optim.minimum(result)
            posterior === nothing || (posterior[unit, :] .= φ)
            # Envelope theorem: φ is held fixed at its per-unit optimum.
            G === nothing || _va_rank_two_site!(nothing, φ, y, trials, observed, β, Λ,
                                               nodes, gh_weights, gβ, gΛ; family)
        end
        if G !== nothing
            G[1:p] .= gβ
            G[(p + 1):end] .= pack_lambda(gΛ)
        end
        return F === nothing ? nothing : value
    end

    result = Optim.optimize(Optim.only_fg!(profile!), θ0, method,
                            Optim.Options(g_tol = 1e-7, iterations = 225))
    θ = Optim.minimizer(result)
    posterior = Matrix{Float64}(undef, n, 5)
    nll = profile!(true, nothing, θ, posterior)
    β, Λ = θ[1:p], unpack_lambda(view(θ, (p + 1):length(θ)), p, 2)
    elbo, converged, iterations = _fit_verdict(nll, Optim.converged(result), Optim.iterations(result))
    fit = typeof(start)(β, Λ, start.link, elbo, converged, iterations)
    return fit, posterior[:, 1:2], posterior[:, 3:4], posterior[:, 5]
end
