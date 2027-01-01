# Is AI-REML safe as the default of `fit_gaussian_reml`? Fits N random designs with both searches.
#   julia -t 1 --project=. bench/reml_default/compare.jl [N] [first seed]
# Rules, fixed before the first run: (1) at least 99% of AI-REML fits finish without L-BFGS; (2) none that is
# called converged is lower than a converged L-BFGS fit by more than 1e-6; (3) the slope, by automatic
# differentiation of `gaussian_reml_loglik` and not the analytic gradient of either search, predicts a gain
# below 1e-6 at every converged AI-REML fit.
using GLLVModels, LinearAlgebra, Random, Statistics, Printf, ForwardDiff
const GM = GLLVModels
BLAS.set_num_threads(1)

function design(seed)
    r = MersenneTwister(seed)
    p = rand(r, 3:15); K = rand(r, 1:min(3, p - 1)); n = rand(r, (p + 5):150)
    kind = rand(r, (:intercepts, :shared, :traitwise, :dense, :none))
    x = randn(r, n)
    X = if kind === :none
        zeros(p, n, 0)
    elseif kind === :dense                      # covariates that differ by trait and site
        cat(ones(p, n), randn(r, p, n, rand(r, 1:3)); dims = 3)
    else
        A = zeros(p, n, p); for t in 1:p; A[t, :, t] .= 1; end
        if kind === :shared                     # one slope for all traits
            A = cat(A, repeat(x', p); dims = 3)
        elseif kind === :traitwise              # a slope for some traits only
            B = zeros(p, n, max(1, p ÷ 2)); for t in axes(B, 3); B[t, :, t] .= x; end
            A = cat(A, B; dims = 3)
        end
        A
    end
    load = rand(r, (0.05, 0.3, 1.0, 3.0)); sd = rand(r, (0.05, 0.3, 1.0)); unit = rand(r, (1e-3, 1.0, 1e3))
    Y = load .* randn(r, p, K) * randn(r, K, n) .+ sd .* randn(r, p, n)
    for j in axes(X, 3); Y .+= randn(r) .* X[:, :, j]; end
    return (; Y = unit .* Y, X, K, kind, p, n, load, sd, unit)
end

# Predicted gain in restricted log-likelihood of one more Newton step (infinite at a saddle). Loadings are
# in units of the residual SD, so the units of Y do not matter.
function gain(d, f)
    p, K = size(f.Λ); m = GM.rr_theta_len(p, K); s = f.σ_eps
    obj(θ) = -GM.gaussian_reml_loglik(d.Y ./ s, d.X, GM.unpack_lambda(θ[1:m], p, K), exp(θ[m + 1]))
    θ = vcat(GM.pack_lambda(f.Λ ./ s), 0.0)
    g = ForwardDiff.gradient(obj, θ); e = eigen(Symmetric(ForwardDiff.hessian(obj, θ)))
    e.values[1] < -1e-5 * e.values[end] && return Inf
    return 0.5 * sum(abs2.(e.vectors' * g) ./ max.(e.values, 1e-6 * e.values[end]))
end

function main(N, first)
    ta = Float64[]; tl = Float64[]; fallback = 0; lower = 0; higher = 0; slope = 0; conv = zeros(Int, 2, 2); worst = 0.0
    warm = design(0); fit_gaussian_reml(warm.Y, warm.X; warm.K, algorithm = :ai_reml); fit_gaussian_reml(warm.Y, warm.X; warm.K, algorithm = :lbfgs)
    for seed in first:(first + N - 1)
        d = design(seed)
        push!(ta, @elapsed a = fit_gaussian_reml(d.Y, d.X; d.K, algorithm = :ai_reml))
        push!(tl, @elapsed l = fit_gaussian_reml(d.Y, d.X; d.K, algorithm = :lbfgs))
        conv[1 + a.converged, 1 + l.converged] += 1
        fallback += a.fallback_used
        δ = a.reml_loglik - l.reml_loglik
        tag = @sprintf("seed %d %s p=%d n=%d K=%d load=%g sd=%g unit=%g", seed, d.kind, d.p, d.n, d.K, d.load, d.sd, d.unit)
        a.fallback_used && println("fallback      ", tag, " converged=", a.converged)
        if a.converged && l.converged && δ < -1e-6
            lower += 1; worst = min(worst, δ); println("AI-REML lower ", tag, " by ", -δ)
        end
        higher += l.converged && a.converged && δ > 1e-6
        if a.converged && (g = gain(d, a)) > 1e-6
            slope += 1; println("slope         ", tag, " gain=", g)
        end
    end
    println("designs ", N, "; both converged ", conv[2, 2], "; only AI-REML ", conv[2, 1], "; only L-BFGS ", conv[1, 2], "; neither ", conv[1, 1])
    println("fell back to L-BFGS ", fallback, "; AI-REML lower ", lower, " (worst ", worst, "); AI-REML higher ", higher, "; slope not zero ", slope)
    @printf("median ms: AI-REML %.3f, L-BFGS %.3f; median ratio %.1f; AI-REML slower in %d; slowest ms %.1f and %.1f\n",
        1e3median(ta), 1e3median(tl), median(tl ./ ta), count(ta .> tl), 1e3maximum(ta), 1e3maximum(tl))
    println(fallback <= 0.01N && lower == 0 && slope == 0 ? "ALL-THREE-RULES-PASS" : "RULES-FAIL")
end
main(length(ARGS) > 0 ? parse(Int, ARGS[1]) : 1000, length(ARGS) > 1 ? parse(Int, ARGS[2]) : 1)
