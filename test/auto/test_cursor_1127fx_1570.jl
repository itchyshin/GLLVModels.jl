# #1570: fit_gllvm(Poisson(); X = ...) forwarded X into the Laplace fitter and raised an
# internal MethodError. A plain route whose fitter takes no X now refuses it with an
# ArgumentError. Routes that do take X (Gaussian, explicit grouping terms, Multinomial) are
# reached before the check and must fit as before.
using Test, GLLVModels, Distributions, Random

@testset "fit_gllvm site covariates on the plain routes (#1570)" begin
    G = GLLVModels
    err(f) = try; f(); nothing; catch e; e; end
    rng = MersenneTwister(1127)
    p, n = 5, 40
    Y = rand(rng, 0:4, p, n); X = randn(rng, p, n, 2)

    @testset "refused with a clear message: $name" for (name, family, Yf, kw) in (
            ("Poisson", Poisson(), Y, (; K = 1)),
            ("NB2", NegativeBinomial(), Y, (; K = 1)),
            ("NB2 per species", NegativeBinomial(), Y, (; K = 1, disp_group = :species)),
            ("Gamma", Gamma(), Y .+ 0.5, (; K = 1)),
            ("Poisson, K omitted", Poisson(), Y, (; Kmax = 1)))
        e = err(() -> fit_gllvm(Yf; family = family, X = X, iterations = 20, kw...))
        @test e isa ArgumentError
        msg = e === nothing ? "" : sprint(showerror, e)
        @test occursin("fit_gllvm: site covariates (X) are not supported", msg)
        @test occursin("fit_gllvm_cov", msg)
    end

    @testset "X = nothing is the same as no X" begin
        a = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 20)
        b = err(() -> fit_gllvm(Y; family = Poisson(), K = 1, X = nothing, iterations = 20))
        @test b === nothing
        b = b === nothing ? fit_gllvm(Y; family = Poisson(), K = 1, X = nothing, iterations = 20) : a
        @test b.loglik == a.loglik && b.β == a.β && b.Λ == a.Λ && b.converged == a.converged
    end

    @testset "routes that take X still fit" begin
        # Poisson with explicit grouping terms: X is the complete mean
        q, m = 3, 48
        unit = repeat(1:12; inner = 4); x = randn(rng, m); u = randn(rng, 12)
        Xg = zeros(q, m, q + 1)
        for t in 1:q; Xg[t, :, t] .= 1; Xg[t, :, q + 1] .= x; end
        Yg = [rand(rng, Poisson(exp(0.6 + 0.3x[s] + 0.4u[unit[s]]))) for t in 1:q, s in 1:m]
        terms = [GroupingTerm(:unit; mode = :indep)]
        fg = fit_gllvm(Yg; family = Poisson(), grouping = terms, unit = unit, X = Xg)
        dg = G.fit_grouped_nongaussian(Yg; family = Poisson(), terms = terms, unit = unit, X = Xg)
        @test isfinite(fg.loglik) && fg.loglik == dg.loglik && fg.beta == dg.beta
        # Multinomial: X is n x p
        ycat = reshape(rand(rng, 1:3, 60), 1, 60); xm = randn(rng, 60, 1)
        fm = fit_gllvm(ycat; family = G.Multinomial(), X = xm)
        @test fm.converged && fm.loglik == fit_multinomial_gllvm(ycat; X = xm).loglik
        # Gaussian
        fn = fit_gllvm(randn(rng, p, n); family = Normal(), K = 1, X = X)
        @test isfinite(fn.logLik)
    end
end
