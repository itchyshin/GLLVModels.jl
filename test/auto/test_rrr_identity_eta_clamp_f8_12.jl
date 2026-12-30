# Identity link: the linear predictor is the mean, so the [-30, 30] overflow cap
# (meant for exp-type inverse links) must not apply.
#
# (a) `rrr_marginal_loglik` capped every mean at 30. `fit_rrr_gllvm(...; link =
#     IdentityLink())` on counts with means 65 to 80 returned converged = true at a
#     log-likelihood of about -20000 (the closed-form value at the true means is about
#     -2850), with the loadings and the reduced-rank coefficients never moved from
#     their start, because the objective is flat in them above the cap.
# (b) `predict(fit, ...; type = :response)` of the reduced-rank, row-effect,
#     random-row, species-covariate, fourth-corner, constrained-ordination and
#     quadratic fits applied the same cap: every fitted mean above 30 came back as 30.
#
# Both now use the link-aware clamp (#1154). Log and logit links keep the cap.
using Test, Random, LinearAlgebra
using GLLVModels
using Distributions: Poisson, logpdf

@testset "identity-link eta clamp: reduced-rank marginal and predict (f8-12)" begin
    G = GLLVModels
    idl = G.IdentityLink()
    rng = MersenneTwister(20261214)
    p, n = 4, 200
    X = randn(rng, n, 2)
    b = [1.0, -0.5]
    lam = [2.0, -1.5, 1.0, 2.5]
    beta = [65.0, 70.0, 75.0, 80.0]
    mu = [beta[t] + lam[t] * dot(b, X[s, :]) for t in 1:p, s in 1:n]
    Y = [float(rand(rng, Poisson(mu[t, s]))) for t in 1:p, s in 1:n]
    truth = sum(logpdf(Poisson(mu[t, s]), Int(Y[t, s])) for t in 1:p, s in 1:n)

    @testset "rrr_marginal_loglik equals the closed form" begin
        v = G.rrr_marginal_loglik(Poisson(), Y, fill(1, p, n), reshape(lam, p, 1),
                                  reshape(b, 2, 1), beta, X, idl)
        @test v ≈ truth rtol = 1e-12
        # Log link unchanged: still the capped value above eta = 30.
        vlog = G.rrr_marginal_loglik(Poisson(), fill(1.0, 1, 1), fill(1, 1, 1), zeros(1, 1),
                                     zeros(1, 1), [40.0], zeros(1, 1), G.LogLink())
        @test vlog == logpdf(Poisson(exp(30.0)), 1)
    end

    @testset "fit_rrr_gllvm, identity link, means 65 to 80" begin
        fit = fit_rrr_gllvm(Y; family = Poisson(), X = X, K = 1, link = idl)
        @test fit.converged
        @test fit.loglik >= truth - 1e-6          # the maximum cannot be below the truth
        @test fit.loglik < truth + 25.0           # 9 free parameters
        @test maximum(abs.(fit.β .- beta)) < 2.0
        slope = fit.Λ * transpose(fit.B)          # p x q, identified
        @test maximum(abs.(slope .- lam * transpose(b))) < 1.5
        pr = predict(fit, X)
        @test pr == predict(fit, X; type = :link)
        @test maximum(abs.(pr .- mu)) < 6.0
    end

    @testset "predict(:response) equals predict(:link) under the identity link" begin
        # Fit each type on small counts with its default log link, then read the same
        # estimates under an identity link with the intercepts moved up by 60: the
        # response-scale prediction must be the linear predictor itself.
        relink(fit) = typeof(fit)((f === :link ? idl : f === :β ? getfield(fit, f) .+ 60.0 :
                                   getfield(fit, f) for f in fieldnames(typeof(fit)))...)
        ps, ns = 4, 40
        Ys = float.(rand(rng, Poisson(3.0), ps, ns))
        Xs = randn(rng, ns, 2)
        X3 = zeros(ps, ns, 1)
        for t in 1:ps
            X3[t, :, 1] .= Xs[:, 1]
        end
        TR = randn(rng, ps, 1)
        kw = (; iterations = 5)
        cases = (
            ("RRRFit", fit_rrr_gllvm(Ys; family = Poisson(), X = Xs, K = 1, kw...),
             (f, ty) -> predict(f, Xs; type = ty)),
            ("RowEffectFit", fit_roweffect_gllvm(Ys; family = Poisson(), K = 1, kw...),
             (f, ty) -> predict(f, Ys; type = ty)),
            ("RowRandomFit", fit_row_random_gllvm(Ys; family = Poisson(), K = 1, kw...),
             (f, ty) -> predict(f, Ys; type = ty)),
            ("GllvmSpeciesCovFit",
             fit_gllvm_speciescov(Ys; family = Poisson(), X = X3, K = 1, kw...),
             (f, ty) -> predict(f, Ys, X3; type = ty)),
            ("FourthCornerFit",
             fit_fourthcorner_gllvm(Ys; family = Poisson(), Xenv = Xs, TR = TR, K = 1, kw...),
             (f, ty) -> predict(f, Ys, Xs, TR; type = ty)),
            ("ConstrainedOrdinationFit",
             fit_constrained_gllvm(Ys; family = Poisson(), X = Xs, K = 1, kw...),
             (f, ty) -> predict(f, Ys, Xs; type = ty)),
            ("QuadraticFit", fit_quadratic_gllvm(Ys; family = Poisson(), K = 1, kw...),
             (f, ty) -> predict(f, Ys; type = ty)),
        )
        for (name, fit, pred) in cases
            @testset "$name" begin
                fi = relink(fit)
                eta = pred(fi, :link)
                @test all(isfinite, eta)
                @test maximum(eta) > 30.0
                @test pred(fi, :response) == eta
                # Log link: the response scale is still finite and positive.
                @test all(x -> isfinite(x) && x > 0, pred(fit, :response))
            end
        end
    end
end
