# Docs regression for #1020: gllvmtmb-parity.md must document the confint default-method
# difference between R (profile) and Julia (:wald).
using Test, Random
using GLLVModels

const _PARITY_MD = joinpath(@__DIR__, "..", "docs", "src", "gllvmtmb-parity.md")
const _CI_MD = joinpath(@__DIR__, "..", "docs", "src", "confidence-intervals.md")

@testset "gllvmtmb-parity documents confint default (#1020)" begin
    parity = read(_PARITY_MD, String)
    @test occursin("confint", parity)
    @test occursin("method = \"profile\"", parity)
    @test occursin("method = :wald", parity)
    ci = read(_CI_MD, String)
    @test occursin("gllvmtmb-parity", ci)
    @test occursin("profile", ci)
end

@testset "Tweedie intervals: the docs say that the power is held fixed (#1020)" begin
    flat(path) = replace(read(path, String), r"\s+" => " ")
    parity, ci = flat(_PARITY_MD), flat(_CI_MD)
    @test occursin("Wald and profile intervals here hold the power at its estimate", parity)
    @test occursin("### Tweedie: Wald and profile intervals hold the power fixed", ci)
    @test occursin("`method = :bootstrap` estimates the power again in every replicate", ci)
end

@testset "Tweedie intervals: what the docs say holds (#1020)" begin
    Λ = reshape([0.8, 0.6, -0.5], 3, 1); φ = fill(1.2, 3); power = [1.3, 1.5, 1.7]
    rng = MersenneTwister(1020)
    Z = randn(rng, 1, 80)
    Y = [GLLVModels._rand_tweedie(rng, exp(1 + (Λ * Z)[t, s]), φ[t], power[t]) for t in 1:3, s in 1:80]
    fit = fit_tweedie_gllvm_grouped(Y; K = 1, power_group = :species)
    @test fit.converged
    ad = GLLVModels._family_ci(fit, Y)
    @test unique(first.(split.(ad.names, "["))) == ["beta", "Lambda", "phi"]   # no interval for the power
    # The Hessian and profile objective keeps the fitted power: it is the marginal at fit.power for any phi.
    θ = copy(ad.θ); θ[end] += 0.3
    φ2 = copy(fit.φ); φ2[end] *= exp(0.3)
    @test ad.nll(θ) ≈ -GLLVModels.tweedie_grouped_marginal_loglik_laplace(Y, fit.Λ, fit.β, φ2, fit.power;
                                                                         link = fit.link, hessian = fit.hessian)
end
