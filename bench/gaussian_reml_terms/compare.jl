# `reml = true` for groupings, per-trait slopes and column coefficients: AI-REML against L-BFGS on
# the same criterion, and the time of both against maximum likelihood. Simulated data; nothing is
# written to disk.
#   julia --project=<env> bench/gaussian_reml_terms/compare.jl [part] [seconds]
using GLLVModels, Printf, Random
using Logging: with_logger, NullLogger

const TERMS = [GroupingTerm(:unit; rank = 1, unique = true), GroupingTerm(:cluster; mode = :indep)]
function simulate(rng, p, L)
    m = 4; n = L * m
    unit, cluster = repeat(1:L; inner = m), rand(rng, 1:max(6, L ÷ 3), n)
    x = randn(rng, n)
    noise = 0.5 .* randn(rng, p, n)
    grouped = (0.8 .* randn(rng, p) * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L))[:, unit] .+
        0.5 .* randn(rng, p, maximum(cluster))[:, cluster] .+ noise
    slope = 0.7 .* randn(rng, p, L)[:, unit] .+ (0.5 .* randn(rng, p, L))[:, unit] .* x' .+ noise
    coefs = randn(rng, p, 2) * [0.8 0.3; 0 0.5] * [ones(n) x]' .+ noise
    return (; unit, cluster, x, grouped, slope, coefs)
end
const FITTERS = (
    grouped = (d; kw...) -> fit_gllvm(d.grouped; grouping = TERMS, unit = d.unit, cluster = d.cluster, kw...),
    slope = (d; kw...) -> fit_per_trait_random_slope_gaussian(d.slope, d.unit, [ones(length(d.x)) d.x]; kw...),
    coefs = (d; kw...) -> fit_gaussian_column_coef(d.coefs, d.x, column_coef(:(1 + x | trait));
        fixed = [ones(length(d.x)) d.x], kw...))
const SIZES = ((4, 20), (6, 40), (10, 60))

part = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 1
seconds = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 60.0
quietly(f) = with_logger(f, NullLogger())
for (p, _) in SIZES, fit in FITTERS, kw in ((;), (; reml = true), (; reml = true, algorithm = :lbfgs))
    quietly(() -> fit(simulate(Xoshiro(1), p, 20); kw...))          # compile
end
println("model,p,units,ml_s,ai_s,lbfgs_s,ai_minus_lbfgs,ai_status,lbfgs_status,fallback")
start = time()
for seed in part:100:10^6, (p, L) in SIZES, (name, fit) in pairs(FITTERS)
    time() - start > seconds && break
    d = simulate(Xoshiro(seed), p, L)
    quietly() do
        t_ml = @elapsed fit(d)
        t_ai = @elapsed a = fit(d; reml = true)
        t_lb = @elapsed b = fit(d; reml = true, algorithm = :lbfgs)
        @printf("%s,%d,%d,%.4f,%.4f,%.4f,%.3e,%s,%s,%s\n", name, p, L, t_ml, t_ai, t_lb,
            a.reml_loglik - b.reml_loglik, a.status, b.status, a.fallback_used)
    end
    flush(stdout)
end
