# `confint(fit, Y; objective = :va)` differences the variational marginal, which is derived
# for each family's canonical link and takes no `link` (the variational fitters refuse any
# other). On a fit made with another link it returned the canonical-link model's standard
# errors with no message: probit binomial 0.21 against the fit's own 0.15, `pd_hessian = true`.
# It is now refused; canonical-link fits and the Laplace default are unchanged.
using Test
using GLLVModels
using Random
using Distributions: Binomial, Poisson, Gamma, Beta, Normal, cdf

@testset "confint / vcov objective = :va: refused on a non-canonical link" begin
    rng = MersenneTwister(11)
    p, n, K = 4, 120, 1
    lam = [0.8, -0.5, 0.6, 0.4]; b = [-0.3, 0.2, 0.5, -0.1]
    eta = b .+ lam .* randn(rng, n)'
    Ybin = [rand(rng, Binomial(1, cdf(Normal(), eta[t, s]))) for t in 1:p, s in 1:n]
    Ypois = [rand(rng, Poisson(exp(0.8 + eta[t, s] / 2))) for t in 1:p, s in 1:n]
    Ygam = [rand(rng, Gamma(4.0, exp(0.5 + eta[t, s] / 2) / 4.0)) for t in 1:p, s in 1:n]
    Ybeta = [clamp(rand(rng, Beta(8 * cdf(Normal(), eta[t, s]), 8 * (1 - cdf(Normal(), eta[t, s])))),
                   1e-4, 1 - 1e-4) for t in 1:p, s in 1:n]

    cases = (
        ("binomial probit",  fit_binomial_gllvm, Ybin,  GLLVModels.ProbitLink()),
        ("binomial cloglog", fit_binomial_gllvm, Ybin,  GLLVModels.CLogLogLink()),
        ("beta probit",      fit_beta_gllvm,     Ybeta, GLLVModels.ProbitLink()),
        ("gamma inverse",    fit_gamma_gllvm,    Ygam,  GLLVModels.InverseLink()),
        ("poisson identity", fit_poisson_gllvm,  Ypois, GLLVModels.IdentityLink()),
        ("nb identity",      fit_nb_gllvm,       Ypois, GLLVModels.IdentityLink()),
    )
    @testset "$name" for (name, fitter, Y, link) in cases
        fit = Base.with_logger(Base.NullLogger()) do
            fitter(Y; K = K, link = link)
        end
        err = try
            confint(fit, Y; objective = :va)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("objective = :va", err.msg) &&
                                       occursin(string(nameof(typeof(link))), err.msg)
        @test_throws ArgumentError vcov(fit, Y; objective = :va)
    end

    @testset "canonical links and the Laplace default are unchanged" begin
        fl = fit_binomial_gllvm(Ybin; K = K)                       # logit
        cv = confint(fl, Ybin; objective = :va)
        @test all(isfinite, cv.se) && cv.pd_hessian
        @test size(vcov(fl, Ybin; objective = :va)) == (length(cv.se), length(cv.se))
        fp = fit_poisson_gllvm(Ypois; K = K)                       # log
        @test all(isfinite, confint(fp, Ypois; objective = :va).se)
        fpr = fit_binomial_gllvm(Ybin; K = K, link = GLLVModels.ProbitLink())
        cl = confint(fpr, Ybin)
        @test all(isfinite, cl.se) && cl.pd_hessian
        @test confint(fpr, Ybin; objective = :laplace).se == cl.se
    end
end
