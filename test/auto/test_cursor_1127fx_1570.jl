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

    # The message named fit_gllvm_cov, the formula and fit_gllvm_speciescov for every family;
    # for many of them all three stop with an error. Each family now names its own routes. The
    # routes named are run here, so the advice cannot point at a call that fails. For the
    # families marked `()` they are not run, only to save time: they are the same three calls as
    # for Poisson, and they ran without error when this test was written.
    @testset "the advice fits the family" begin
        q, m = 3, 40
        x = randn(rng, m); site = (; x = x)
        Xs = zeros(q, m, 1); for t in 1:q; Xs[t, :, 1] .= x; end
        cnt = rand(rng, 0:4, q, m); cnt[:, 1:3] .= [0 1 2; 1 2 0; 2 0 1]
        ord = rand(rng, 1:3, q, m); ord[:, 1:3] .= [1 2 3; 2 3 1; 3 1 2]
        N = fill(6, q, m)
        pos = cnt .+ 0.5; unit = clamp.(rand(rng, q, m), 0.05, 0.95)
        one = (; K = 1, iterations = 3)
        F(fam, Yf; kw...) = gllvm(@formula(y ~ 1 + x), Yf, site; family = fam, one..., kw...)
        cov(fam, Yf; kw...) = fit_gllvm_cov(Yf; family = fam, X = Xs, one..., kw...)
        spp(fam, Yf; kw...) = fit_gllvm_speciescov(Yf; family = fam, X = Xs, one..., kw...)
        allnames = ("fit_gllvm_cov", "gllvm(@formula(...))", "fit_gllvm_speciescov",
            "fit_beta_binomial_gllvm_grouped_cov", "fit_ordinal_gllvm_pertrait_cov",
            "fit_zip_gllvm_cov", "fit_zinb_gllvm_cov", "fit_zib_gllvm_cov")
        three = allnames[1:3]
        form = "gllvm(@formula(...))"
        generic(fam, Yf; kw...) = (() -> cov(fam, Yf; kw...), () -> F(fam, Yf; kw...),
                                   () -> spp(fam, Yf; kw...))
        # family, response, keywords of the refused call, routes named, the same routes as calls
        table = (
            (Poisson(), cnt, (;), three, generic(Poisson(), cnt)),
            (NegativeBinomial(), cnt, (;), three, ()),
            (NB1(), cnt, (;), three[1:2], generic(NB1(), cnt)[1:2]),
            (Binomial(), cnt, (; N = N), three, ()),
            (Beta(), unit, (;), three, ()),
            (Gamma(), pos, (;), three, ()),
            (Exponential(), pos, (;), three, ()),
            (G.BetaBinom(), cnt, (; N = N), ("fit_beta_binomial_gllvm_grouped_cov", form),
                (() -> fit_beta_binomial_gllvm_grouped_cov(cnt; X = Xs, N = N, one...),
                 () -> F(G.BetaBinom(), cnt; N = N))),
            (Ordinal(), ord, (;), ("fit_ordinal_gllvm_pertrait_cov", form),
                (() -> fit_ordinal_gllvm_pertrait_cov(ord; X = Xs, one...), () -> F(Ordinal(), ord))),
            (ordinal_logit(), ord, (;), ("fit_ordinal_gllvm_pertrait_cov", form),
                (() -> F(ordinal_logit(), ord),)),
            (G.ZIPoisson(), cnt, (;), ("fit_zip_gllvm_cov", form),
                (() -> fit_zip_gllvm_cov(cnt; X = Xs, one...), () -> F(G.ZIPoisson(), cnt))),
            (G.ZINegBin(), cnt, (;), ("fit_zinb_gllvm_cov", form),
                (() -> fit_zinb_gllvm_cov(cnt; X = Xs, one...), () -> F(G.ZINegBin(), cnt))),
            (G.ZIB(6), cnt, (;), ("fit_zib_gllvm_cov",),
                (() -> fit_zib_gllvm_cov(cnt; X = Xs, N = 6, one...),)))
        for (fam, Yf, kw, named, routes) in table
            e = err(() -> fit_gllvm(Yf; family = fam, X = Xs, one..., kw...))
            msg = e isa ArgumentError ? e.msg : ""
            @testset "$(nameof(typeof(fam)))" begin
                @test e isa ArgumentError
                @test [r for r in allnames if occursin(r, msg)] == [r for r in allnames if r in named]
                for route in routes
                    @test err(route) === nothing
                end
            end
        end

        # fit_gllvm_speciescov cannot store an NB1 fit, so it is not named for NB1.
        @test err(() -> spp(NB1(), cnt)) !== nothing

        none = (G.StudentTFamily(4.0), G.TweedieED(1.0, 1.5), G.DeltaLogNormal(), G.DeltaGamma(),
            G.HurdlePoisson(), G.HurdleNB(), G.BetaHurdle(), G.COMPoisson(), G.OrderedBeta(),
            G.TruncatedPoisson(), G.TruncatedNegBin2(), G.CensoredPoisson(),
            G.GeneralizedPoisson1(0.1), G.ZiPoisson(), G.ZiNbinom2(), G.ZiBinomial())
        for fam in none
            e = err(() -> fit_gllvm(pos; family = fam, X = Xs, one...))
            msg = e isa ArgumentError ? e.msg : ""
            @testset "$(nameof(typeof(fam)))" begin
                @test occursin("the covariate fitters do not take this family yet", msg)
                @test !any(occursin(r, msg) for r in allnames)
                # Still true: if one of these starts to fit, name it in `_site_covariate_advice`.
                for route in generic(fam, pos)
                    @test err(route) !== nothing
                end
            end
        end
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
