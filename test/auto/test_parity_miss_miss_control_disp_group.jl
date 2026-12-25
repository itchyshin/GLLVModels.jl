using GLLVModels, Test, LinearAlgebra, Random, Statistics
using DelimitedFiles
using Distributions: NegativeBinomial, Gamma, Beta, Poisson
using ForwardDiff

# Scorecard row miss_miss_control. gllvmTMB fits one log-dispersion per trait
# on mi(x) for nbinom2, Gamma(log), and Beta(logit). fit_gllvm_mi's default
# is one shared dispersion. disp_group = :species is the opt-in per-trait fit.
#
#   R: gllvmTMB(value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1,
#        unique = FALSE), family = ..., unit = "site",
#        missing = miss_control(predictor = "model"),
#        impute = list(x = impute_model(x ~ 1)))
#   Julia: fit_gllvm_mi(family, Y, x; K = 1, disp_group = :species)
#
# Comparator |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Laplace vs Laplace.
# Loadings are sign-aligned on trait 1. Standard errors are Wald square roots
# of the inverse observed Hessian of the same marginal, on the estimation
# scale (log σ and log φ). NB2 phi.t1 is at the Poisson limit and is not
# asserted (see the test comment on that quantity).

const _FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_miss_control_disp_group")

_within(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _rvalue(est, component, name; col = 3)
    hit = findfirst(i -> string(est[i, 1]) == component && string(est[i, 2]) == name,
                    1:size(est, 1))
    hit === nothing && error("missing R quantity $component / $name")
    return Float64(est[hit, col])
end

function _load_yx(tag)
    raw = readdlm(joinpath(_FIXTURE, tag * "_data.csv"), ',', header = true)[1]
    n = size(raw, 1)
    Y = Matrix{Float64}(undef, 3, n)
    x = Vector{Union{Missing,Float64}}(undef, n)
    for s in 1:n
        for t in 1:3
            Y[t, s] = Float64(raw[s, t])
        end
        xi = raw[s, 4]
        x[s] = xi isa AbstractString ? missing : Float64(xi)
    end
    return Y, x
end

# Wald SEs of [β; vec(Λ); b_x; μ_x; log(σ²); log φ]. log(σ) SE is half the
# log(σ²) SE. Loadings are not sign-flipped: a global sign flip does not
# change these standard errors.
function _species_se(fit, family, link, Y, x)
    p, n = size(Y)
    K = size(fit.Λ, 2)
    N = ones(Int, p, n)
    θhat = vcat(fit.β, vec(fit.Λ), fit.b_x, fit.μ_x, 2 * log(fit.σ_x), log.(fit.dispersion))
    function nll(θ)
        β = θ[1:p]
        Λ = reshape(θ[(p + 1):(p + p * K)], p, K)
        bx = θ[p + p * K + 1]
        mx = θ[p + p * K + 2]
        sx2 = exp(θ[p + p * K + 3])
        disp = exp.(θ[(p + p * K + 4):end])
        fam = GLLVModels._MiTraitDisp(family, disp)
        return -GLLVModels.marginal_loglik_laplace_xs(fam, Y, N, Λ, β, link;
                                                     x = x, b_x = bx, μ_x = mx, σ_x2 = sx2)
    end
    H = ForwardDiff.hessian(nll, θhat)
    return sqrt.(diag(inv(Symmetric(H))))
end

function _pin_species(tag, family, link; skip = String[])
    Y, x = _load_yx(tag)
    est = readdlm(joinpath(_FIXTURE, tag * "_r_estimates.csv"), ',', header = true)[1]
    plain = fit_gllvm_mi(family, Y, x; K = 1)
    shared = fit_gllvm_mi(family, Y, x; K = 1, disp_group = :shared)
    @test plain.β == shared.β
    @test plain.Λ == shared.Λ
    @test plain.b_x == shared.b_x
    @test plain.μ_x == shared.μ_x
    @test plain.σ_x == shared.σ_x
    @test plain.dispersion == shared.dispersion
    @test plain.logLik == shared.logLik
    @test plain.converged
    @test plain.dispersion isa Float64
    # One group through the per-trait code is the same model as the shared fit.
    one = fit_gllvm_mi(family, Y, x; K = 1, disp_group = [1, 1, 1])
    @test one.converged
    @test _within(one.logLik, plain.logLik)
    @test all(_within.(one.dispersion, plain.dispersion))
    @test all(_within.(one.β, plain.β))
    @test _within(one.b_x, plain.b_x)
    @test _within(one.σ_x, plain.σ_x)

    fit = fit_gllvm_mi(family, Y, x; K = 1, disp_group = :species)
    @test fit.converged
    @test length(fit.dispersion) == 3
    Lj = vec(fit.Λ)
    Lr = [_rvalue(est, "loading", "L$k") for k in 1:3]
    if Lj[1] * Lr[1] < 0
        Lj = .-Lj
    end
    se = _species_se(fit, family, link, Y, x)
    checks = Pair{String,Tuple{Float64,Float64}}[
        "traitt1" => (fit.β[1], _rvalue(est, "coef", "traitt1")),
        "traitt2" => (fit.β[2], _rvalue(est, "coef", "traitt2")),
        "traitt3" => (fit.β[3], _rvalue(est, "coef", "traitt3")),
        "x" => (fit.b_x, _rvalue(est, "coef", "x")),
        "mu_x" => (fit.μ_x, _rvalue(est, "beta_mi", "(Intercept)")),
        "sigma_mi" => (fit.σ_x, _rvalue(est, "sigma_mi", "sigma_mi")),
        "phi.t1" => (fit.dispersion[1], _rvalue(est, "phi", "phi.t1")),
        "phi.t2" => (fit.dispersion[2], _rvalue(est, "phi", "phi.t2")),
        "phi.t3" => (fit.dispersion[3], _rvalue(est, "phi", "phi.t3")),
        "L.1" => (Lj[1], Lr[1]),
        "L.2" => (Lj[2], Lr[2]),
        "L.3" => (Lj[3], Lr[3]),
        "logLik" => (fit.logLik, _rvalue(est, "logLik", "logLik")),
        "se.traitt1" => (se[1], _rvalue(est, "coef", "traitt1"; col = 4)),
        "se.traitt2" => (se[2], _rvalue(est, "coef", "traitt2"; col = 4)),
        "se.traitt3" => (se[3], _rvalue(est, "coef", "traitt3"; col = 4)),
        "se.L.1" => (se[4], _rvalue(est, "loading", "L1"; col = 4)),
        "se.L.2" => (se[5], _rvalue(est, "loading", "L2"; col = 4)),
        "se.L.3" => (se[6], _rvalue(est, "loading", "L3"; col = 4)),
        "se.x" => (se[7], _rvalue(est, "coef", "x"; col = 4)),
        "se.mu_x" => (se[8], _rvalue(est, "beta_mi", "(Intercept)"; col = 4)),
        "se.log_sigma" => (se[9] / 2, _rvalue(est, "log_sigma_mi", "log_sigma_mi"; col = 4)),
        "se.log_phi.t1" => (se[10], _rvalue(est, "log_phi", "phi.t1"; col = 4)),
        "se.log_phi.t2" => (se[11], _rvalue(est, "log_phi", "phi.t2"; col = 4)),
        "se.log_phi.t3" => (se[12], _rvalue(est, "log_phi", "phi.t3"; col = 4)),
    ]
    for (name, (a, b)) in checks
        name in skip && continue
        @test _within(a, b)
    end
end

@testset "miss_miss_control disp_group" begin
    @testset "keyword guards" begin
        Y, x = _load_yx("nb2")
        @test_throws ArgumentError fit_gllvm_mi(Poisson(), Y, x; K = 1, disp_group = :species)
        @test_throws ArgumentError fit_gllvm_mi(NegativeBinomial(), Y, x; K = 1, disp_group = :nope)
        @test_throws ArgumentError fit_gllvm_mi(NegativeBinomial(), Y, x; K = 1, disp_group = [1, 2])
        @test GLLVModels._mi_group_index(:species, 3) == [1, 2, 3]
        @test GLLVModels._mi_group_index([2, 2, 5], 3) == [1, 1, 2]
    end

    @testset "Gamma per-trait mi()" begin
        _pin_species("gamma", Gamma(), GLLVModels.LogLink())
    end

    @testset "Beta per-trait mi()" begin
        _pin_species("beta", Beta(), GLLVModels.LogitLink())
    end

    # The Hessian behind the standard errors, against central differences of the marginal.
    # The Beta weight once lost one derivative level here (standard errors up to 2% off).
    @testset "Beta second derivatives, shared and per trait" begin
        y = [0.3, 0.6, 0.8]
        θs = [0.08, -0.28, 0.35, 0.33, -0.47, 0.2, log(10.0)]
        θt = [θs[1:6]; log(6.5); log(19.5); log(15.8)]
        shared(θ) = Beta(exp(θ[7]), 1.0)
        trait(θ) = GLLVModels._MiTraitDisp(Beta(), exp.(θ[7:9]))
        for (θ0, fam) in ((θs, shared), (θt, trait)), x_obs in (0.4, nothing)
            f(θ) = GLLVModels._site_xs_diffable(fam(θ), y, ones(Int, 3), reshape(θ[4:6], 3, 1),
                                                θ[1:3], GLLVModels.LogitLink(), x_obs, 0.5, 0.1, 0.6)
            h = 1e-4
            e(i) = [l == i ? h : 0.0 for l in eachindex(θ0)]
            H = [(f(θ0 + e(i) + e(j)) - f(θ0 + e(i) - e(j)) - f(θ0 - e(i) + e(j)) +
                  f(θ0 - e(i) - e(j))) / (4h^2) for i in eachindex(θ0), j in eachindex(θ0)]
            @test maximum(abs, ForwardDiff.hessian(f, θ0) - H) < 1e-5
        end
    end

    # phi.t1 and its log-scale SE sit on the Poisson boundary. Julia reports
    # r ≈ 7.9e13 and R reports φ ≈ 1.11e8. The mean parameters, the other two
    # dispersions, and the Laplace logLik meet the comparator. Not asserted.
    @testset "NB2 per-trait mi() (Poisson-limit draw)" begin
        _pin_species("nb2", NegativeBinomial(), GLLVModels.LogLink();
                     skip = ["phi.t1", "se.log_phi.t1"])
    end

    # Second NB2 draw (nb2b, seed 1717): larger counts and moderate
    # overdispersion so every per-trait dispersion is identified and finite
    # (R φ ≈ 2.53, 3.86, 5.05, all far from the Poisson limit). All three phi
    # and their SEs are pinned here; nothing is skipped.
    @testset "NB2 per-trait mi() (finite dispersions)" begin
        _pin_species("nb2b", NegativeBinomial(), GLLVModels.LogLink())
    end

    @testset "integer disp_group shares a dispersion" begin
        rng = MersenneTwister(1704)
        n, p = 24, 3
        x = Vector{Union{Missing,Float64}}(randn(rng, n))
        x[[3, 9, 16]] .= missing
        z = randn(rng, n)
        Y = zeros(p, n)
        r = [1.7, 1.7, 3.1]
        β = [-0.2, 0.1, 0.4]
        Λ = [0.5, -0.3, 0.2]
        for t in 1:p, s in 1:n
            μ = exp(β[t] + 0.4 * (ismissing(x[s]) ? 0.0 : x[s]) + Λ[t] * z[s])
            Y[t, s] = rand(rng, NegativeBinomial(r[t], r[t] / (r[t] + μ)))
        end
        fit = fit_gllvm_mi(NegativeBinomial(), Y, x; K = 1, disp_group = [1, 1, 2])
        @test fit.converged
        @test fit.dispersion[1] == fit.dispersion[2]
        @test length(unique(GLLVModels._mi_group_index([1, 1, 2], 3))) == 2
    end
end
