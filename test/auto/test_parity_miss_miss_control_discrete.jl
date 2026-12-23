using GLLVModels, Test, LinearAlgebra
using DelimitedFiles
using Distributions: Poisson, Binomial

# Scorecard row miss_miss_control, discrete-response cells.
# R: gllvmTMB(..., family = poisson() or binomial(),
#      missing = miss_control(predictor = "model"),
#      impute = list(x = impute_model(x ~ 1))).
# Julia: the existing fit_gllvm_mi fitter (intercept-only Gaussian predictor).
# fit_gllvm_mi has no miss_control keyword; this file does not add one.
# Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).

const _FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_miss_control")

function _rvalue(est, component, name)
    hit = findfirst(i -> string(est[i, 1]) == component && string(est[i, 2]) == name,
                    1:size(est, 1))
    hit === nothing && error("missing R quantity $component / $name")
    return Float64(est[hit, 3])
end

function _load_predictor(path)
    xz = readdlm(path, ',', header = true)[1]
    x = Vector{Union{Missing,Float64}}(undef, size(xz, 1))
    for i in 1:size(xz, 1)
        xi = xz[i, 1]
        x[i] = xi isa AbstractString ? missing : Float64(xi)
    end
    return x
end

# Sign-align loadings on trait 1. Λ is identified only up to sign.
function _aligned_loadings(fit, est)
    Lj = vec(fit.Λ)
    Lr = [_rvalue(est, "loading", "L$k") for k in eachindex(Lj)]
    if Lj[1] * Lr[1] < 0
        Lj = .-Lj
    end
    return Lj, Lr
end

function _within(a, b)
    return abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
end

@testset "miss_miss_control Poisson response pin against gllvmTMB" begin
    est = readdlm(joinpath(_FIXTURE, "pois_r_estimates.csv"), ',', header = true)[1]
    y_sites = readdlm(joinpath(_FIXTURE, "pois_y.csv"), ',', header = true)[1]
    Y = Matrix{Float64}(permutedims(Float64.(y_sites)))
    x = _load_predictor(joinpath(_FIXTURE, "pois_x.csv"))

    fit = fit_gllvm_mi(Poisson(), Y, x; K = 1)
    @test fit.converged
    @test fit.n_missing == 8

    Lj, Lr = _aligned_loadings(fit, est)
    checks = Pair{String,Tuple{Float64,Float64}}[
        "b.t1" => (fit.β[1], _rvalue(est, "coef", "traitt1")),
        "b.t2" => (fit.β[2], _rvalue(est, "coef", "traitt2")),
        "b.t3" => (fit.β[3], _rvalue(est, "coef", "traitt3")),
        "b_x" => (fit.b_x, _rvalue(est, "coef", "x")),
        "mu_x" => (fit.μ_x, _rvalue(est, "beta_mi", "(Intercept)")),
        "sigma_x" => (fit.σ_x, _rvalue(est, "sigma_mi", "sigma_mi")),
        "logLik" => (fit.logLik, _rvalue(est, "logLik", "logLik")),
    ]
    for k in eachindex(Lj)
        push!(checks, "L.$k" => (Lj[k], Lr[k]))
    end
    for (name, (a, b)) in checks
        @test _within(a, b) && !isempty(name)
    end
end

@testset "miss_miss_control binomial response pin against gllvmTMB" begin
    est = readdlm(joinpath(_FIXTURE, "binom_r_estimates.csv"), ',', header = true)[1]
    y_sites = readdlm(joinpath(_FIXTURE, "binom_y.csv"), ',', header = true)[1]
    xmeta = readdlm(joinpath(_FIXTURE, "binom_x.csv"), ',', header = true)[1]
    Y = Matrix{Float64}(permutedims(Float64.(y_sites)))
    x = Vector{Union{Missing,Float64}}(undef, size(xmeta, 1))
    for i in 1:size(xmeta, 1)
        xi = xmeta[i, 1]
        x[i] = xi isa AbstractString ? missing : Float64(xi)
    end
    Ntri = Int(xmeta[1, 2])
    @test all(==(Ntri), Int.(xmeta[:, 2]))

    fit = fit_gllvm_mi(Binomial(), Y, x; K = 1, N = fill(Ntri, size(Y)))
    @test fit.converged
    @test fit.n_missing == 7

    Lj, Lr = _aligned_loadings(fit, est)
    checks = Pair{String,Tuple{Float64,Float64}}[
        "b.t1" => (fit.β[1], _rvalue(est, "coef", "traitt1")),
        "b.t2" => (fit.β[2], _rvalue(est, "coef", "traitt2")),
        "b.t3" => (fit.β[3], _rvalue(est, "coef", "traitt3")),
        "b_x" => (fit.b_x, _rvalue(est, "coef", "x")),
        "mu_x" => (fit.μ_x, _rvalue(est, "beta_mi", "(Intercept)")),
        "sigma_x" => (fit.σ_x, _rvalue(est, "sigma_mi", "sigma_mi")),
        "logLik" => (fit.logLik, _rvalue(est, "logLik", "logLik")),
    ]
    for k in eachindex(Lj)
        push!(checks, "L.$k" => (Lj[k], Lr[k]))
    end
    for (name, (a, b)) in checks
        @test _within(a, b) && !isempty(name)
    end
end
