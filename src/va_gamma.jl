struct _ProfiledWideVAState
    β::Vector{Float64}
    Λ::Matrix{Float64}
    logshape::Vector{Float64}
    elbo::Float64
    converged::Bool
    iterations::Int
end

function _wide_va_response_data(::Gamma, specs, data, group, unit)
    Y, _, mask, units = _wide_va_response_data(Normal(), specs, data, group, unit)
    _check_response_support(:positive, Y, mask; caller = "Gamma variational fitting")
    return Y, nothing, mask, units
end

# E[ℓ(y | η)] with η ~ N(μ, v), Gamma mean exp(η) and log shape a.
# Express the exponential term as a deviance. For large shapes the
# Stirling correction keeps the same stable normalization as the
# native Gamma density and avoids subtracting two large log-Gammas.
function _va_gamma_cell(logshape, logy, μ, v)
    shape = exp(logshape)
    r = logy - μ + v / 2
    relative = expm1(r)
    deviance = relative - r + v / 2
    if shape >= _GAMMA_STIRLING_FROM
        a = inv(12shape)
        b = inv(shape)^3 / 360
        c = inv(shape)^5 / 1260
        normalizer = (logshape - log(2π)) / 2 - a + b - c
        dnormalizer = 0.5 + a - 3b + 5c
    else
        normalizer = shape * (logshape - 1) - loggamma(shape)
        dnormalizer = shape * (logshape - digamma(shape))
    end
    return (normalizer - logy - shape * deviance,
            shape * relative, -shape * exp(r) / 2, dnormalizer - shape * deviance)
end

_va_scale_coordinate(a::AbstractVector, i) = isempty(a) ? nothing : a[i]
_va_scale_coordinate(a::AbstractMatrix, i) = (a[i, 1], a[i, 2])
_va_finite_scale_score(score::Real) = isfinite(score)
_va_finite_scale_score(score::Tuple) = all(isfinite, score)

struct _VARaggedShape{V<:AbstractVector}
    values::V
    offsets::Vector{Int}
end

_va_shape_layout(values, ::Nothing) = values
_va_shape_layout(values, offsets::Vector{Int}) = _VARaggedShape(values, offsets)
_va_scale_coordinate(a::_VARaggedShape, i) = view(a.values, (a.offsets[i]+1):a.offsets[i+1])
_va_finite_scale_score(score::AbstractVector) = all(isfinite, score)

function _va_accumulate_scale_score!(G::_VARaggedShape, i, score::AbstractVector)
    _va_scale_coordinate(G, i) .-= score
    return nothing
end

function _va_accumulate_scale_score!(G::AbstractVector, i, score)
    isempty(G) || (G[i] -= score)
    return nothing
end

function _va_accumulate_scale_score!(G::AbstractMatrix, i, score::Tuple)
    G[i, 1] -= score[1]
    G[i, 2] -= score[2]
    return nothing
end

# φ packs the posterior mean, log Cholesky diagonal, and a lower entry
# for rank two. For the model gradient, keep this site optimum fixed.
function _va_response_scale_site!(cell, G, φ, response, observed, β, Λ, logshape,
                        gβ = nothing, gΛ = nothing, gshape = nothing)
    rank = size(Λ, 2)
    m, logdiag = view(φ, 1:rank), view(φ, (rank+1):2rank)
    diagonal = exp.(logdiag)
    factor = Matrix(Diagonal(diagonal))
    rank == 2 && (factor[2, 1] = φ[5])
    loss = (sum(abs2, factor) + sum(abs2, m) - rank) / 2 - sum(logdiag)
    if G !== nothing
        view(G, 1:rank) .= m
        view(G, (rank+1):2rank) .= abs2.(diagonal) .- 1
        rank == 2 && (G[5] = φ[5])
    end
    for t in eachindex(response)
        observed !== nothing && !observed[t] && continue
        λ = view(Λ, t, :)
        projected = transpose(factor) * λ
        μ = β[t] + dot(λ, m)
        value, dμ, dv, dshape = cell(_va_scale_coordinate(logshape, t), response[t], μ, sum(abs2, projected))
        if !(isfinite(value) && isfinite(dμ) && isfinite(dv) && _va_finite_scale_score(dshape))
            G === nothing || fill!(G, 0)
            return oftype(loss, Inf)
        end
        loss -= value
        dprojected = (2dv) .* projected
        if G !== nothing
            view(G, 1:rank) .-= dμ .* λ
            view(G, (rank+1):2rank) .-= dprojected .* λ .* diagonal
            rank == 2 && (G[5] -= dprojected[1] * λ[2])
        end
        if gβ !== nothing
            gβ[t] -= dμ
            view(gΛ, t, :) .-= dμ .* m .+ factor * dprojected
            _va_accumulate_scale_score!(gshape, t, dshape)
        end
    end
    return loss
end

function _fit_va_model(::Gamma, Y, N; rank, mask, gh_nodes)
    logY = log.(mask === nothing ? Y : ifelse.(mask, Y, 1.0))
    return _fit_response_scale_va(_va_gamma_cell, "Gamma", logY, logY, 2.0; rank, mask)
end

function _fit_response_scale_va(cell, family, Y, empirical, initial_shape; rank, mask)
    shape_start = initial_shape === nothing ? Float64[] : fill(log(initial_shape), size(Y, 1))
    return _fit_response_profile_va(cell, family, Y, empirical, shape_start; rank, mask)
end

function _fit_response_profile_va(cell, family, Y, empirical, shape_start;
                                  rank, mask, initial_beta = nothing, shape_offsets = nothing)
    p, n = size(Y)
    rr = rr_theta_len(p, rank)
    measured = mask === nothing ? fill(n, p) : vec(sum(mask; dims = 2))
    all(>(0), measured) ||
        throw(ArgumentError("$family variational fitting requires at least one measured value per response."))
    β0 = initial_beta === nothing ? vec(sum(empirical; dims = 2)) ./ measured : initial_beta
    centered = empirical .- β0
    mask === nothing || (centered[.!mask] .= 0)
    sv = svd(centered)
    Λ0 = _lower_triangular_loadings(sv.U[:, 1:rank] * Diagonal(sv.S[1:rank] / sqrt(2n)))
    θ0 = vcat(β0, pack_lambda(Λ0), vec(shape_start))
    posterior_length = 2rank + (rank == 2)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    inner_options = Optim.Options(g_tol = 1e-8, iterations = 100)

    function profile!(F, G, θ, posterior = nothing)
        β = view(θ, 1:p)
        Λ = unpack_lambda(view(θ, (p+1):(p+rr)), p, rank)
        logshape = reshape(view(θ, (p+rr+1):length(θ)), size(shape_start))
        coordinates = _va_shape_layout(logshape, shape_offsets)
        gβ = G === nothing ? nothing : zeros(p)
        gΛ = G === nothing ? nothing : zeros(p, rank)
        gshape = G === nothing ? nothing : zeros(size(shape_start))
        shape_gradient = G === nothing ? nothing : _va_shape_layout(gshape, shape_offsets)
        value = 0.0
        for i in axes(Y, 2)
            observed = mask === nothing ? nothing : view(mask, :, i)
            if observed !== nothing && !any(observed)
                posterior === nothing || fill!(view(posterior, i, :), 0)
                continue
            end
            response = view(Y, :, i)
            function site!(F, G, φ)
                loss = _va_response_scale_site!(cell, G, φ, response, observed, β, Λ, coordinates)
                return F === nothing ? nothing : loss
            end
            result = Optim.optimize(Optim.only_fg!(site!), zeros(posterior_length), method, inner_options)
            φ = Optim.minimizer(result)
            value += Optim.minimum(result)
            posterior === nothing || (posterior[i, :] .= φ)
            G === nothing || _va_response_scale_site!(cell, nothing, φ, response, observed, β, Λ, coordinates, gβ, gΛ, shape_gradient)
        end
        if G !== nothing
            G[1:p] .= gβ
            G[(p+1):(p+rr)] .= pack_lambda(gΛ)
            G[(p+rr+1):end] .= vec(gshape)
        end
        return F === nothing ? nothing : value
    end

    result = Optim.optimize(Optim.only_fg!(profile!), θ0, method,
                            Optim.Options(g_tol = 1e-7, iterations = 250))
    θ = Optim.minimizer(result)
    posterior = Matrix{Float64}(undef, n, posterior_length)
    nll = profile!(true, nothing, θ, posterior)
    elbo, converged, iterations = _fit_verdict(nll, Optim.converged(result), Optim.iterations(result))
    fit = _ProfiledWideVAState(θ[1:p], unpack_lambda(view(θ, (p+1):(p+rr)), p, rank),
                        θ[(p+rr+1):end], elbo, converged, iterations)
    logdiag = posterior[:, (rank+1):2rank]
    off = rank == 2 ? posterior[:, 5] : Float64[]
    variances = exp.(2 .* logdiag)
    rank == 2 && (variances[:, 2] .+= abs2.(off))
    return fit, posterior[:, 1:rank], variances, logdiag, off
end

_va_family_link(::Gamma) = "Gamma", "log"
_va_scale_parameters(::Gamma, fit::_ProfiledWideVAState) = fill("log_phi_gamma", length(fit.logshape)), copy(fit.logshape)
_va_elbo(::Union{Gamma,NegativeBinomial,Beta,BetaBinom,TruncatedPoisson,TruncatedNegBin2,StudentTFamily}, fit::_ProfiledWideVAState, Y) = fit.elbo
