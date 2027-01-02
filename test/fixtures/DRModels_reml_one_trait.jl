## DRModels.jl one-trait Gaussian REML reference values, for GLLVModels.jl tests: (a) a random
## intercept with a known relatedness matrix, (b) known sampling variances (meta-analysis).
## Run in an environment with DRModels, JSON3 and StableRNGs:
##   julia --project=<env> DRModels_reml_one_trait.jl <output directory>
## DRModels takes only diagonal sampling variances, and not both (a) and (b) in one REML fit.
using DRModels, JSON3, LinearAlgebra, Random, StableRNGs

# Relatedness of `n` animals: founders, then offspring of two earlier animals.
function pedigree_A(rng, n; founders = 12)
    A = Matrix(1.0I, n, n)
    for i in (founders + 1):n
        s, d = rand(rng, 1:(i - 1)), rand(rng, 1:(i - 1))
        for j in 1:(i - 1)
            A[i, j] = A[j, i] = (A[j, s] + A[j, d]) / 2
        end
        A[i, i] = 1 + A[s, d] / 2
    end
    return A
end

function relmat_case(seed, n, reps, sd_u, sd_e)
    rng = StableRNG(seed)
    A = pedigree_A(rng, n)
    id = repeat(1:n; inner = reps)
    x = round.(randn(rng, n * reps); digits = 3)
    u = sd_u .* (cholesky(Symmetric(A)).L * randn(rng, n))
    y = 0.7 .+ 0.4 .* x .+ u[id] .+ sd_e .* randn(rng, n * reps)
    data = (; y, x, id = string.("a", id))
    f = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1))
    out = Dict{String, Any}("y" => y, "x" => x, "id" => id, "A" => vec(A))
    for algorithm in (:auto, :lbfgs)
        fit = drm(f, Gaussian(); data, K = A, method = :REML, algorithm, g_tol = 1e-10)
        out[String(algorithm)] = Dict("loglik" => loglik(fit), "beta" => coef(fit, :mu),
            "sigma" => exp(only(coef(fit, :sigma))), "sd_u" => exp(only(coef(fit, :resd))),
            "se_beta" => stderror(fit)[1:2], "converged" => is_converged(fit))
    end
    return out
end

function meta_case(seed, n, tau, covariate)
    rng = StableRNG(seed)
    x = round.(randn(rng, n); digits = 3)
    v = round.(exp.(2 .* randn(rng, n) .- 3); sigdigits = 4)
    y = 0.3 .+ (covariate ? 0.5 .* x : 0 .* x) .+ tau .* randn(rng, n) .+ sqrt.(v) .* randn(rng, n)
    data = (; y, x, v)
    f = covariate ? bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ 1)) :
        bf(@formula(y ~ meta_V(v)), @formula(sigma ~ 1))
    fit = drm(f, Gaussian(); data, method = :REML, g_tol = 1e-10)
    return Dict("y" => y, "x" => x, "v" => v, "covariate" => covariate, "loglik" => loglik(fit),
        "beta" => coef(fit, :mu), "sigma" => exp(only(coef(fit, :sigma))),
        "se_beta" => stderror(fit)[1:(covariate ? 2 : 1)], "converged" => is_converged(fit))
end

result = Dict(
    "provenance" => Dict("julia" => string(VERSION), "DRModels" => string(pkgversion(DRModels)),
        "branch" => "claude/aireml-general", "commit" => "2c96b9ad34d11b41651477a910e8571ffd820a17"),
    "relmat" => Dict("single" => relmat_case(7101, 80, 1, 0.8, 0.6),
        "repeated" => relmat_case(7102, 40, 3, 0.7, 0.5)),
    "meta" => Dict("mean" => meta_case(7201, 30, 0.4, false),
        "regression" => meta_case(7202, 40, 0.3, true),
        "small_heterogeneity" => meta_case(7203, 25, 0.0, true)))
open(io -> JSON3.write(io, result), joinpath(ARGS[1], "DRModels_reml_one_trait.json"), "w")
for (k, r) in result["relmat"], a in ("auto", "lbfgs")
    println(k, " ", a, " ", (; (Symbol(n) => v for (n, v) in r[a])...))
end
for (k, r) in result["meta"]
    println(k, " loglik=", r["loglik"], " sigma=", r["sigma"], " beta=", r["beta"], " converged=", r["converged"])
end
