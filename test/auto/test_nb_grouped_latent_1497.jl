# #1497: `communality`, `correlation`, `link_residual`, `sigma_y_site` and the `extract_*` names on
# a grouped NB2 fit (no method before: MethodError).
using GLLVModels, Test, Random, LinearAlgebra, Distributions
using GLLVModels: link_residual, sigma_y_site, communality, correlation, trigamma

@testset "#1497 grouped NB2: hand-written trigamma(r of the trait's group)" begin
    rng = MersenneTwister(1497)
    p, n = 5, 25
    β = [0.6, 0.2, 0.9, 0.4, 0.7]
    Λ = [0.7 0.1; 0.4 -0.3; -0.3 0.5; 0.5 0.2; 0.2 -0.6]
    group = [2, 1, 2, 3, 1]                       # unsorted species -> group map
    r = [1.5, 4.0, 12.0]
    O = 0.3 .* randn(rng, p, n)
    Y = [rand(rng, Poisson(exp(β[t] + O[t, s]))) for t in 1:p, s in 1:n]
    mask = trues(p, n); mask[1, 1:5] .= false; mask[:, 9] .= false
    for offset in (nothing, O)
        fit = NBGroupedFit(β, Λ, r, group, GLLVModels.LogLink(), 0.0, true, 0, :observed,
                           falses(3), offset)
        want = [trigamma(r[group[t]]) for t in 1:p]
        for m in (nothing, mask)
            @test link_residual(fit, Y; mask = m) ≈ want rtol = 1e-12
            Σ = Λ * Λ' + Diagonal(want)
            @test sigma_y_site(fit, Y; mask = m) ≈ Σ rtol = 1e-12
            @test communality(fit, Y; mask = m) ≈ diag(Λ * Λ') ./ diag(Σ) rtol = 1e-12
            R = correlation(fit, Y; mask = m)
            d = sqrt.(diag(Σ))
            @test R ≈ Σ ./ (d * d') rtol = 1e-12
            @test extract_communality(fit, Y; mask = m) == communality(fit, Y; mask = m)
            @test extract_correlations(fit, Y; mask = m) == R
        end
    end
end

@testset "#1497 grouped NB2: fitted models" begin
    rng = MersenneTwister(14971)
    p, n = 4, 120
    λ = [0.8, -0.6, 0.5, 0.7]
    η = 0.8 .+ λ * randn(rng, n)'
    rtrue = [2.0, 6.0, 2.0, 6.0]
    Y = [rand(rng, NegativeBinomial(rtrue[t], rtrue[t] / (rtrue[t] + exp(η[t, s])))) for t in 1:p, s in 1:n]

    # `disp_group = :species` gives one dispersion per trait (the default is one shared dispersion).
    fit = fit_gllvm(Y; family = NegativeBinomial(), K = 1, disp_group = :species)
    @test fit isa NBGroupedFit
    @test link_residual(fit, Y) ≈ trigamma.(fit.r_group[fit.group]) rtol = 1e-12
    @test all(0 .<= extract_communality(fit, Y) .<= 1)
    @test diag(extract_correlations(fit, Y)) ≈ ones(p)

    # With one group for all traits it is the shared NB2 fit, up to the optimiser's stop.
    one_group = fit_nb_gllvm_grouped(Y; K = 1, group = ones(Int, p))
    shared = fit_nb_gllvm(Y; K = 1)
    @test one_group.loglik ≈ shared.loglik atol = 1e-3
    @test communality(one_group, Y) ≈ communality(shared, Y) rtol = 1e-2
    @test correlation(one_group, Y) ≈ correlation(shared, Y) rtol = 1e-2
end

# The same `extract_*` names were missing for the other fits of `_GroupedLatentFit`.
@testset "extract_communality / extract_correlations: grouped Gamma, grouped Beta, Student-t" begin
    rng = MersenneTwister(14972)
    p, n = 3, 20
    β, Λ = [0.2, 0.1, -0.3], reshape([0.7, 0.4, -0.3], p, 1)
    Yg = rand(rng, Gamma(2.0, 0.5), p, n)
    Yb = clamp.(rand(rng, Beta(2.0, 2.0), p, n), 1e-3, 1 - 1e-3)
    fg = GLLVModels.GammaGroupedFit(β, Λ, [1.5, 4.0], [2, 1, 2], GLLVModels.LogLink(), 0.0, true, 0,
                                    :observed, falses(2), nothing, falses(2))
    fb = GLLVModels.BetaGroupedFit(β, Λ, [3.0, 9.0], [2, 1, 2], GLLVModels.LogitLink(), 0.0, true, 0,
                                   :observed, falses(2), nothing)
    Yt = randn(rng, p, n)
    ft = fit_gllvm(Yt; family = GLLVModels.StudentTFamily(5.0, 0.5), K = 1)
    for (f, Y) in ((fg, Yg), (fb, Yb), (ft, Yt))
        @test extract_communality(f, Y) == communality(f, Y)
        @test extract_correlations(f, Y) == correlation(f, Y)
    end
end
