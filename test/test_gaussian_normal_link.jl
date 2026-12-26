# refs #1631 — `fit_gllvm` / `fit_gaussian_gllvm` with `link = IdentityLink()` used to
# forward `link` into `_fit_gaussian_gllvm_exact` (unsupported keyword).
using Test, GLLVModels, Random, Statistics, Distributions

@testset "Gaussian Normal() link keyword (#1631)" begin
    Random.seed!(1129)
    Y = randn(3, 16)
    Y .-= mean(Y; dims = 2)

    fit0 = fit_gllvm(Y; family = Normal(), K = 1)

    fit_id = fit_gllvm(Y; family = Normal(), K = 1, link = IdentityLink())
    @test fit_id.logLik === fit0.logLik
    @test fit_id.pars.θ_packed == fit0.pars.θ_packed
    @test fit_id.converged == fit0.converged

    fit_g0 = fit_gaussian_gllvm(Y; K = 1)
    fit_g = fit_gaussian_gllvm(Y; K = 1, link = IdentityLink())
    @test fit_g.logLik === fit_g0.logLik
    @test fit_g.pars.θ_packed == fit_g0.pars.θ_packed

    @test_throws ArgumentError fit_gllvm(Y; family = Normal(), K = 1, link = LogLink())
    @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 1, link = LogLink())
end

@testset "Gaussian link keyword on the masked, offset, covariate, AGHQ and structured routes (#1631)" begin
    Random.seed!(1129)
    Y = randn(3, 16); Y .-= mean(Y; dims = 2)
    X = randn(3, 16, 1)
    mask = trues(3, 16); mask[1, 2] = false; mask[2, 5] = false
    off = fill(0.1, 3, 16)
    same(a, b) = a.logLik === b.logLik && a.pars.θ_packed == b.pars.θ_packed
    id = IdentityLink()
    @test same(fit_gllvm(Y; family = Normal(), K = 1, X = X),
               fit_gllvm(Y; family = Normal(), K = 1, X = X, link = id))
    @test same(fit_gllvm(Y; family = Normal(), K = 1, mask = mask),
               fit_gllvm(Y; family = Normal(), K = 1, mask = mask, link = id))
    @test same(fit_gllvm(Y; family = Normal(), K = 1, offset = off),
               fit_gllvm(Y; family = Normal(), K = 1, offset = off, link = id))
    @test same(fit_gaussian_gllvm(Y; K = 2, aghq = 3, mask = mask),
               fit_gaussian_gllvm(Y; K = 2, aghq = 3, mask = mask, link = id))
    @test same(fit_gaussian_gllvm(Y; K = 1, K_W = 1),
               fit_gaussian_gllvm(Y; K = 1, K_W = 1, link = id))
    # refusal: other links, on the masked route too, with a message that names IdentityLink
    for l in (LogLink(), LogitLink())
        for call in (() -> fit_gllvm(Y; family = Normal(), K = 1, link = l),
                     () -> fit_gllvm(Y; family = Normal(), K = 1, mask = mask, link = l),
                     () -> fit_gaussian_gllvm(Y; K = 1, link = l))
            err = try; call(); nothing; catch e; e; end
            @test err isa ArgumentError
            @test occursin("IdentityLink", sprint(showerror, err))
        end
    end
end

@testset "Gaussian link keyword: explicit nothing and the pervar route (#1631)" begin
    Random.seed!(1129)
    Y = randn(4, 24); Y .-= mean(Y; dims = 2)
    same(a, b) = a.logLik === b.logLik && a.pars.θ_packed == b.pars.θ_packed
    @test same(fit_gllvm(Y; family = Normal(), K = 1),
               fit_gllvm(Y; family = Normal(), K = 1, link = nothing))
    @test same(fit_gaussian_gllvm(Y; K = 1), fit_gaussian_gllvm(Y; K = 1, link = nothing))
    pv0 = fit_gllvm(Y; family = Normal(), K = 1, pervar = true)
    for l in (IdentityLink(), nothing)
        pv = fit_gllvm(Y; family = Normal(), K = 1, pervar = true, link = l)
        @test pv.loglik === pv0.loglik
    end
    err = try; fit_gllvm(Y; family = Normal(), K = 1, pervar = true, link = LogLink()); nothing; catch e; e; end
    @test err isa ArgumentError
    @test occursin("IdentityLink", sprint(showerror, err))
end
