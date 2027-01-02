# `reml = true` in the Gaussian fitters: AI-REML against L-BFGS on the same criterion, and the
# time of both against the maximum likelihood fit. Simulated data; nothing is written to disk.
#   julia --project=<env> bench/gaussian_reml_models/compare.jl [part] [seconds]
using GLLVModels, Printf, Random
using Logging: with_logger, NullLogger

function simulate(rng, p, L, m, K)
    unit = repeat(1:L; inner = m)
    between = 0.8 .* randn(rng, p, K) * randn(rng, K, L) .+ 0.5 .* randn(rng, p, L)
    Y = between[:, unit] .+ 0.6 .* randn(rng, p, 1) * randn(rng, 1, L * m) .+ 0.5 .* randn(rng, p, L * m)
    return Y .+ (1:p), unit
end
const FITTERS = (
    pervar = (Y, u, K; kw...) -> fit_gaussian_pervar_gllvm(Y; K, kw...),
    latent_unique = (Y, u, K; kw...) -> fit_latent_unique_unit_gaussian(Y, u; K, kw...),
    dep = (Y, u, K; kw...) -> fit_dep_gllvm(Y, u; kw...),
    indep = (Y, u, K; kw...) -> fit_indep_gllvm(Y, u; kw...),
    twolevel = (Y, u, K; kw...) -> fit_twolevel_gaussian(Y, u; K_B = K, K_W = 1, kw...))
const SIZES = ((4, 20, 3, 1), (6, 40, 3, 2), (10, 100, 3, 2))

part = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 1
seconds = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 60.0
quietly(f) = with_logger(f, NullLogger())
# Automatic differentiation in the maximum likelihood fits compiles again for each size.
for (p, _, _, K) in SIZES, fit in FITTERS, kw in ((;), (; reml = true), (; reml = true, algorithm = :lbfgs))
    quietly(() -> fit(simulate(Xoshiro(1), p, 20, 3, K)..., K; kw...))
end
println("model,p,units,reps,K,ml_s,ai_s,lbfgs_s,ai_minus_lbfgs,ai_status,lbfgs_status,fallback")
start = time()
for seed in part:100:10^6, (p, L, m, K) in SIZES, (name, fit) in pairs(FITTERS)
    time() - start > seconds && break
    Y, u = simulate(Xoshiro(seed), p, L, m, K)
    quietly() do
        t_ml = @elapsed fit(Y, u, K)
        t_ai = @elapsed a = fit(Y, u, K; reml = true)
        t_lb = @elapsed b = fit(Y, u, K; reml = true, algorithm = :lbfgs)
        @printf("%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.3e,%s,%s,%s\n", name, p, L, m, K, t_ml, t_ai, t_lb,
            a.reml_loglik - b.reml_loglik, a.status, b.status, a.fallback_used)
    end
    flush(stdout)
end
