struct _SpatialGaussianUniqueFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    ψ::Vector{Float64}
    κ::Float64
    σ2::Float64
    loglik::Float64
    converged::Bool
    nodes::Matrix{Float64}
    tris::Matrix{Int}
end

function Base.show(io::IO, fit::_SpatialGaussianUniqueFit)
    p, d = size(fit.Λ)
    print(io, "Gaussian spatial fit with unique fields (", p, " responses, rank ", d,
          ", log likelihood ", fit.loglik, ")")
end

_spatial_formula_covariance_dof(fit::_SpatialGaussianUniqueFit) =
    rr_theta_len(size(fit.Λ)...) + length(fit.ψ)

function _spatial_unique_parameters(θ, p, d)
    κ, σ² = exp(θ[1]), exp(2 * θ[2])
    ψ = exp.(2 .* view(θ, 3:p + 2))
    Λ = unpack_lambda(view(θ, p + 3:length(θ)), p, d)
    return (; κ, σ², ψ, Λ)
end

# With a common observation variance the p×p response covariance diagonalizes
# the likelihood into independent scalar spatial axes. Each marginal solve
# stays in mesh coordinates. A positive observation variance keeps the
# marginal problem defined even if one response-axis variance is zero.
function _spatial_unique_evaluate(Y, A, AtA, Q, B, σ²; β=nothing, target=nothing)
    all(isfinite, B) && isfinite(σ²) && σ² > 0 || return nothing
    axis = eigen(Symmetric(B))
    rotated = axis.vectors' * Y
    means = β === nothing ? zeros(size(Y, 1)) : axis.vectors' * β
    values = target === nothing ? nothing : similar(Y, size(Y, 1), size(target, 1))
    Atone = vec(sum(A; dims=1))
    base_logdet = logdet(cholesky(Symmetric(Q)))
    nll = length(Y) * (log(2π) + log(σ²)) / 2
    for i in axes(rotated, 1)
        λ = max(0.0, axis.values[i])
        c = λ / σ²
        isfinite(c) || return nothing
        factor = cholesky(Symmetric(Q + c * AtA))
        y = view(rotated, i, :)
        if β === nothing
            weighted_one = 1 .- A * (factor \ (c .* Atone))
            weight = sum(weighted_one)
            isfinite(weight) && weight > 0 || return nothing
            means[i] = dot(weighted_one, y) / weight
        end
        residual = y .- means[i]
        w = factor \ Vector(A' * residual)
        mode = c .* w
        quad = (sum(abs2, residual .- A * mode) + c * dot(w, Q * w)) / σ²
        nll += (logdet(factor) - base_logdet + quad) / 2
        values === nothing || (values[i, :] .= means[i] .+ target * mode)
    end
    isfinite(nll) || return nothing
    projected = values === nothing ? nothing : axis.vectors * values
    return (; nll, β=axis.vectors * means, projected)
end

function _spatial_unique_problem(Y, A, Cdiag, G, d)
    AtA = A' * A
    p = size(Y, 1)
    return function (θ; β=nothing, target=nothing)
        (; κ, σ², ψ, Λ) = _spatial_unique_parameters(θ, p, d)
        isfinite(κ^4) && κ > 0 && all(x -> isfinite(x) && x > 0, ψ) &&
            all(isfinite, Λ) || return nothing
        B = Λ * Λ' + Diagonal(ψ)
        try
            Q = spde_precision(Cdiag, G, κ, 1.0)
            return _spatial_unique_evaluate(Y, A, AtA, Q, B, σ²; β, target)
        catch err
            _spde_infeasible(err) || rethrow()
            return nothing
        end
    end
end

function _fit_spatial_gaussian_unique(Y, nodes, tris, locations;
        d::Integer=1, κ_init::Real=1.0, τ_init::Real=1.0, iterations::Integer=500, g_tol::Real=1e-5)
    p, n = size(Y)
    !(d isa Bool) && 1 <= d <= p ||
        throw(ArgumentError("spatial latent rank must be between 1 and the number of responses."))
    _spde_check_start_scale("Gaussian spatial fit", "κ_init", κ_init)
    _spde_check_start_scale("Gaussian spatial fit", "τ_init", τ_init)
    A = spde_projector(nodes, tris, locations)
    Cdiag, G = spde_fem(nodes, tris)
    evaluate = _spatial_unique_problem(Y, A, Cdiag, G, d)
    function objective(θ)
        result = evaluate(θ)
        return result === nothing ? Inf : result.nll
    end

    centered = Y .- sum(Y; dims=2) ./ n
    empirical = Symmetric(centered * centered' / n)
    decomposition = eigen(empirical)
    eigen_indices = p:-1:p-d+1
    diagonal = max.(diag(empirical), eps(Float64))
    σ²_start = 0.2 * minimum(diagonal)
    preliminary = 0.8 .* decomposition.vectors[:, eigen_indices] *
                  Diagonal(sqrt.(max.(decomposition.values[eigen_indices] .- σ²_start, eps(Float64))))
    Λ_start = _lower_triangular_loadings(preliminary)
    ψ_start = max.(diagonal .- vec(sum(abs2, Λ_start; dims=2)) .- σ²_start, 0.1 .* diagonal)

    results = map((κ_init, 4 * κ_init, 12 * κ_init)) do κ
        scale = sqrt(4π) * κ / τ_init
        start = vcat(log(κ), log(sqrt(σ²_start)), log.(scale .* sqrt.(ψ_start)),
                     pack_lambda(scale .* Λ_start))
        isfinite(objective(start)) || return nothing
        algorithm = Optim.BFGS(linesearch=Optim.LineSearches.BackTracking(order=3))
        result = Optim.optimize(objective, start, algorithm,
            Optim.Options(; iterations, g_tol, f_reltol=1e-12); autodiff=:finite)
        return (; result, start)
    end
    usable = filter(!isnothing, results)
    isempty(usable) && throw(ArgumentError("Could not start the Gaussian spatial fit."))
    selected = argmin(trial -> Optim.minimum(trial.result), usable)
    (; result, start) = selected
    parameters = Optim.minimizer(result)
    (_, converged, _) = _spde_fit_verdict(result, start)
    fitted = evaluate(parameters)
    fitted === nothing && throw(ArgumentError("The Gaussian spatial fit selected an infeasible point."))
    (; κ, σ², ψ, Λ) = _spatial_unique_parameters(parameters, p, d)
    return _SpatialGaussianUniqueFit(fitted.β, Λ, ψ, κ, σ², -fitted.nll, converged,
                                     Matrix{Float64}(nodes), Matrix{Int}(tris))
end

function _spatial_formula_fitted(fit::_SpatialGaussianUniqueFit, Y, locations, target=nothing)
    A = spde_projector(fit.nodes, fit.tris, locations)
    Cdiag, G = spde_fem(fit.nodes, fit.tris)
    Q = spde_precision(Cdiag, G, fit.κ, 1.0)
    B = fit.Λ * fit.Λ' + Diagonal(fit.ψ)
    projection = target === nothing ? A : target
    result = _spatial_unique_evaluate(Y, A, A' * A, Q, B, fit.σ2; β=fit.β, target=projection)
    result === nothing && throw(ArgumentError("Could not evaluate the fitted Gaussian spatial modes."))
    return result.projected
end

function _spatial_unique_identified(fit::_SpatialGaussianUniqueFit)
    p, d = size(fit.Λ)
    coordinates = vcat(log.(sqrt.(fit.ψ)), pack_lambda(fit.Λ))
    length(coordinates) <= p * (p + 1) ÷ 2 || return false
    jacobian = ForwardDiff.jacobian(coordinates) do x
        Λ = unpack_lambda(view(x, p + 1:length(x)), p, d)
        ψ = exp.(2 .* view(x, 1:p))
        return vec(Λ * Λ' + Diagonal(ψ))
    end
    return rank(jacobian) == length(coordinates)
end

function _spatial_inference_problem(fit::_SpatialGaussianUniqueFit, Y, A, Cdiag, G; profile=false)
    p, d = size(fit.Λ)
    parameters = vcat(log(fit.κ), log(sqrt(fit.σ2)), log.(sqrt.(fit.ψ)), pack_lambda(fit.Λ))
    evaluate = _spatial_unique_problem(Y, A, Cdiag, G, d)
    objective = function (x)
        result = evaluate(view(x, p + 1:length(x)); β=view(x, 1:p))
        return result === nothing ? Inf : result.nll
    end
    return vcat(fit.β, parameters), objective
end
