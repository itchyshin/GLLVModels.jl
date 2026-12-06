using GLLVModels, Test, LinearAlgebra, Statistics
using DelimitedFiles
using Distributions: Poisson
using StatsModels: @formula

# Scorecard row miss_miss_control. miss_control / impute_model are the gllvmTMB
# names. The Gaussian fixed-effect path is a front end over fit_gaussian_mi_fiml.
# Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).

const _FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_miss_control")

_close_enough(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

@testset "miss_control and impute_model" begin
    ctrl = miss_control()
    @test ctrl.response == "drop"
    @test ctrl.predictor == "fail"
    @test ctrl.engine == "laplace"
    modelled = miss_control(response = "include", predictor = "model")
    @test modelled.response == "include"
    @test modelled.predictor == "model"
    @test_throws ArgumentError miss_control(estimator = "REML")
    @test_throws ArgumentError miss_control(response = "keep")
    @test_throws ArgumentError miss_control(predictor = "drop")
    @test_throws ArgumentError miss_control(engine = "em")
    @test_throws ArgumentError miss_control(engine = "profile")
    @test_throws ArgumentError miss_control(engine = "aghq")

    imp = impute_model(@formula(x ~ z))
    @test imp.lhs === :x
    @test imp.rhs == [:z]
    @test imp.intercept
    @test imp.family === :gaussian
    intercept_only = impute_model(@formula(x ~ 1))
    @test intercept_only.rhs == Symbol[]
    @test intercept_only.intercept
    two = impute_model(@formula(x ~ z + w))
    @test two.rhs == [:z, :w]
    @test impute_model(@formula(score ~ 0 + z)).intercept == false
    @test_throws ArgumentError impute_model(@formula(x ~ z * w))
    @test_throws ArgumentError impute_model(@formula(x ~ log(z)))
    @test_throws ArgumentError impute_model(@formula(x ~ z); family = Poisson())

    p, n, K = 3, 12, 1
    Y = randn(p, n)
    x = Vector{Union{Missing,Float64}}(randn(n))
    x[2] = missing
    Z = randn(n, 1)
    @test_throws ArgumentError fit_gaussian_mi_fiml(Y, x; K = K,
        missing = miss_control(predictor = "fail"))
    @test_throws ArgumentError fit_gaussian_mi_fiml(Y, x; K = K, impute = imp)
    @test_throws ArgumentError fit_gaussian_mi_fiml(Y, x; K = K, Z = Z,
        missing = modelled, impute = intercept_only)
    @test_throws ArgumentError fit_gaussian_mi_fiml(Y, x; K = K,
        missing = modelled, impute = imp)
    complete = randn(n)
    @test_throws ArgumentError fit_gaussian_mi_fiml(Y, complete; K = K,
        missing = modelled, impute = intercept_only)

    # The front end reaches the same fit as the historical keyword-free call.
    fit_hist = fit_gaussian_mi_fiml(Y, x; K = K, Z = Z)
    fit_front = fit_gaussian_mi_fiml(Y, x; K = K, Z = Z,
        missing = miss_control(predictor = "model"),
        impute = @formula(x ~ z))
    @test fit_front.b_x ≈ fit_hist.b_x
    @test fit_front.a ≈ fit_hist.a
    @test fit_front.μ_x ≈ fit_hist.μ_x
    @test fit_front.γ ≈ fit_hist.γ
    @test fit_front.σ_x ≈ fit_hist.σ_x
    @test fit_front.σ_eps ≈ fit_hist.σ_eps
    @test fit_front.logLik ≈ fit_hist.logLik
end

@testset "miss_miss_control Gaussian pin against gllvmTMB" begin
    est = readdlm(joinpath(_FIXTURE, "r_estimates.csv"), ',', header = true)[1]
    function rvalue(component, name)
        hit = findfirst(i -> string(est[i, 1]) == component && string(est[i, 2]) == name,
                        1:size(est, 1))
        hit === nothing && error("missing R quantity $component / $name")
        return Float64(est[hit, 3])
    end
    y_sites = readdlm(joinpath(_FIXTURE, "y_sites.csv"), ',', header = true)[1]
    xz = readdlm(joinpath(_FIXTURE, "xz.csv"), ',', header = true)[1]
    Y = Matrix{Float64}(permutedims(Float64.(y_sites)))
    x = Vector{Union{Missing,Float64}}(undef, size(xz, 1))
    for i in 1:size(xz, 1)
        xi = xz[i, 1]
        x[i] = xi isa AbstractString ? missing : Float64(xi)
    end
    Z = reshape(Float64.(xz[:, 2]), :, 1)

    fit = fit_gaussian_mi_fiml(Y, x; K = 1, Z = Z,
        missing = miss_control(predictor = "model"),
        impute = impute_model(@formula(x ~ z)))
    @test fit.converged

    # |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Loadings are sign-aligned on trait 1
    # (Λ is identified only up to sign).
    checks = Pair{String,Tuple{Float64,Float64}}[
        "a.t1" => (fit.a[1], rvalue("coef", "traitt1")),
        "a.t2" => (fit.a[2], rvalue("coef", "traitt2")),
        "a.t3" => (fit.a[3], rvalue("coef", "traitt3")),
        "b_x" => (fit.b_x, rvalue("coef", "x")),
        "mu_x" => (fit.μ_x, rvalue("beta_mi", "(Intercept)")),
        "gamma_z" => (fit.γ[1], rvalue("beta_mi", "z")),
        "sigma_x" => (fit.σ_x, rvalue("sigma_mi", "sigma_mi")),
        "sigma_eps" => (fit.σ_eps, rvalue("sigma_eps", "sigma_eps")),
        "logLik" => (fit.logLik, rvalue("logLik", "logLik")),
    ]
    Lj = vec(fit.Λ)
    Lr = [rvalue("loading", "L$k") for k in 1:3]
    if Lj[1] * Lr[1] < 0
        Lj = .- Lj
    end
    for k in 1:3
        push!(checks, "L.$k" => (Lj[k], Lr[k]))
    end
    for (name, (a, b)) in checks
        within = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
        @test within && !isempty(name)
    end
end
