# Fits made with `gllvm(@formula(...), ...)` keep their coefficient names and, from a long
# table, their species labels; `coef_table` uses both (#1189). The numbers must not move.
using Test, GLLVModels, StatsModels, Distributions, Random, LinearAlgebra, Tables

const _FN = GLLVModels

function _fn_design(rhs, tbl, p)
    mm, _ = _FN._build_site_modelmatrix(rhs, Tables.columntable(tbl); contrasts = Dict{Symbol, Any}())
    X = zeros(p, size(mm)...)
    for t in 1:p
        X[t, :, :] = mm
    end
    return X
end

@testset "formula fits keep names (#1189)" begin
    rng = MersenneTwister(1)
    p, n = 4, 80
    x1 = randn(rng, n)
    g3 = [("a", "b", "c")[mod1(s, 3)] for s in 1:n]
    z = randn(rng, n)
    eta = [0.3j + 0.5x1[s] + 0.3z[s] for j in 1:p, s in 1:n]
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yp = [rand(rng, Poisson(exp(0.5e))) for e in eta]
    site = (x1 = x1, g3 = g3)
    f = @formula(y ~ 1 + x1 + g3)
    slopes = ["x1", "g3: b", "g3: c"]
    X = _fn_design(f.rhs, site, p)
    traits = ["trait_$t" for t in 1:p]

    @testset "default Gaussian route" begin
        fit = gllvm(f, Yg, site; K = 1)
        @test fit.coefficient_names == [traits; slopes]
        @test isempty(fit.species_names)
        Xg = _FN._pervar_formula_design(f.rhs, Tables.columntable(site), p, n;
                                        contrasts = Dict{Symbol, Any}())
        plain = fit_gaussian_gllvm(Yg; X = Xg, K = 1)
        @test isempty(plain.coefficient_names)
        @test plain.logLik == fit.logLik
        @test plain.pars.β == fit.pars.β
        named, bare = coef_table(fit, Yg; X = Xg), coef_table(plain, Yg; X = Xg)
        @test named.term[1:7] == [traits; slopes]
        @test bare.term[1:7] == ["beta[$j]" for j in 1:7]
        @test named.term[8:end] == bare.term[8:end]
        @test named.estimate == bare.estimate
        @test isequal(named.std_error, bare.std_error)
        # `parm` keeps the names `confint` uses.
        @test coef_table(fit, Yg; X = Xg, parm = "beta[5]").term == ["x1"]
        @test confint(fit, Yg; X = Xg).term[5] == "beta[5]"

        @test gllvm(@formula(y ~ 1), Yg, site; K = 1).coefficient_names == traits
        @test isempty(gllvm(@formula(y ~ 0), Yg .- 1, site; K = 1).coefficient_names)
        # A covariate whose name looks like an intercept is not taken for one.
        odd = gllvm(@formula(y ~ 0 + trait_2), Yg, (trait_2 = x1,); K = 1)
        @test _FN._formula_terms(odd, ["beta[1]", "sigma_eps"]) == ["trait_2", "sigma_eps"]
    end

    @testset "covariate route" begin
        fit = gllvm(f, Yp, site; family = Poisson(), K = 1)
        @test fit isa GllvmCovFit
        @test fit.coefficient_names == slopes
        plain = fit_gllvm_cov(Yp; family = Poisson(), X = X, K = 1)
        @test isempty(plain.coefficient_names)
        @test plain.loglik == fit.loglik && plain.γ == fit.γ && plain.β == fit.β
        named, bare = coef_table(fit, Yp; X = X), coef_table(plain, Yp; X = X)
        @test named.term[1:7] == [traits; slopes]
        @test bare.term[1:7] == [["beta[$t]" for t in 1:p]; ["gamma[$k]" for k in 1:3]]
        @test named.estimate == bare.estimate
    end

    @testset "fits with their own result type" begin
        Yf = Float64.(Yp)
        fb = @formula(y ~ 1 + x1)
        fits = [gllvm(fb, Yp, site; family = NegativeBinomial(), K = 1),
                gllvm(fb, exp.(Yg), site; family = Gamma(), K = 1),
                gllvm(fb, inv.(1 .+ exp.(-Yg)), site; family = Beta(), K = 1),
                gllvm(fb, Yp, site; family = NB1(), K = 1),
                gllvm(fb, clamp.(Yp, 0, 2) .+ 1, site; family = Ordinal(), K = 1),
                gllvm(fb, Yp, site; family = ZIPoisson(), K = 1),
                gllvm(fb, Yp, site; family = ZINegBin(), K = 1)]
        @test length(unique(typeof.(fits))) == 7
        for fit in fits
            @test fit.coefficient_names == ["x1"]
        end
        zero_count = _FN._formula_terms(fits[6], ["betaz[2]", "gammaz[1]", "betac[2]", "gammac[1]", "r"])
        @test zero_count == ["trait_2 (zero part)", "x1 (zero part)", "trait_2 (count part)",
                             "x1 (count part)", "r"]
    end

    @testset "long table keeps the species labels" begin
        labels = ["owl", "ant", "elk", "bee"]
        rows = [(species = labels[t], site = s, y = Yg[t, s], c = Yp[t, s], x1 = x1[s])
                for s in 1:n for t in 1:p]
        long = Tables.columntable(rows)
        fit = gllvm(@formula(y ~ 1 + x1), long; K = 1)
        @test fit.species_names == sort(labels)
        @test fit.coefficient_names == [traits; "x1"]
        wide = gllvm(@formula(y ~ 1 + x1), Yg[sortperm(labels), :], site; K = 1)
        @test wide.logLik == fit.logLik
        @test _FN._formula_terms(fit, ["beta[$j]" for j in 1:5]) ==
              ["trait_ant", "trait_bee", "trait_elk", "trait_owl", "x1"]
        cfit = gllvm(@formula(c ~ 1 + x1), long; family = Poisson(), K = 1)
        @test cfit.species_names == sort(labels)
        @test _FN._formula_terms(cfit, ["beta[4]", "gamma[1]", "Lambda[4,1]"]) ==
              ["trait_owl", "x1", "Lambda[4,1]"]
    end

    @testset "older constructors still work" begin
        fit = gllvm(@formula(y ~ 1 + x1), Yp, site; family = NB1(), K = 1)
        old = NB1GroupedCovFit((getfield(fit, k) for k in fieldnames(typeof(fit))[1:12])...)
        @test isempty(old.coefficient_names) && isempty(old.species_names)
        @test old.loglik == fit.loglik
    end
end
