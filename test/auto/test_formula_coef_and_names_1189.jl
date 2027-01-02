# Existing contract for `gllvm(@formula(...), ...)` coefficient/species names
# and `coef(fit)` across supported families (refs #1189).
module TestFormulaCoefAndNames1189

using GLLVModels, Test, Random, Distributions, StatsModels

@testset "gllvm formula: name retention and coef(fit) across families (#1189)" begin
    rng = MersenneTwister(1189)
    p, n, K = 3, 24, 1
    x1 = randn(rng, n)
    g3 = repeat(["a", "b", "c"], 8)
    unit = repeat(1:6, inner = 4)
    sp = repeat(1:4, inner = 6)
    site = (x1 = x1, g3 = g3, unit = unit, sp = sp)
    contrasts = Dict{Symbol, Any}(:g3 => DummyCoding(base = "a"))
    f_cov = @formula(y ~ 1 + x1 + g3)
    f_int = @formula(y ~ 1)
    q = 3  # x1, g3: b, g3: c
    expected_cnames = ["trait_1", "trait_2", "trait_3", "x1", "g3: b", "g3: c"]

    eta = [0.3 * j + 0.4 * x1[s] + 0.5 * (g3[s] == "b") - 0.3 * (g3[s] == "c")
           for j in 1:p, s in 1:n]
    Yg = eta .+ 0.4 .* randn(rng, p, n)
    Yp = [rand(rng, Poisson(exp(0.4 * eta[j, s]))) for j in 1:p, s in 1:n]
    # Guarantee at least one 0 and one positive count in every row for ZIP/count fits.
    for j in 1:p
        Yp[j, 1] = 0
        Yp[j, 2] = max(Yp[j, 2], 2)
    end
    Yb = [Int(eta[j, s] + 0.4 * randn(rng) > 0.4) for j in 1:p, s in 1:n]
    for j in 1:p
        Yb[j, 1] = 0
        Yb[j, 2] = 1
    end
    Ybeta = [clamp(0.5 + 0.15 * tanh(eta[j, s]) + 0.08 * randn(rng), 0.08, 0.92)
             for j in 1:p, s in 1:n]
    Ygam = [exp(0.25 * eta[j, s]) + 0.5 + 0.1 * abs(randn(rng)) for j in 1:p, s in 1:n]
    Yord = rand(rng, 1:3, p, n)
    for j in 1:p
        Yord[j, 1] = 1
        Yord[j, 2] = 2
        Yord[j, 3] = 3
    end
    Ymult = reshape(repeat(1:3, 8), 1, n)

    mm, mm_names = GLLVModels._build_site_modelmatrix(f_cov.rhs, site; contrasts = contrasts)
    @test mm_names == ["x1", "g3: b", "g3: c"]
    Xcov = Array{Float64, 3}(undef, p, n, q)
    for k in 1:q, s in 1:n, j in 1:p
        Xcov[j, s, k] = mm[s, k]
    end
    Xg = GLLVModels._pervar_formula_design(f_cov.rhs, site, p, n; contrasts = contrasts)

    @testset "Normal() default and pervar routes drop names and return full fixed-effect vector" begin
        fN = gllvm(f_cov, Yg, site; family = Normal(), K = K, contrasts = contrasts)
        @test fN isa GllvmFit
        @test !hasfield(typeof(fN), :coefficient_names)
        @test !hasfield(typeof(fN), :species_names)
        @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fN)})
        @test coef(fN) == fN.pars.β
        @test length(coef(fN)) == p + q
        @test_throws ArgumentError coef_table(fN, Yg)
        ctN = coef_table(fN, Yg; X = Xg)
        @test ctN.term[1:(p + q)] == ["beta[$j]" for j in 1:(p + q)]

        fN_int = gllvm(f_int, Yg, site; family = Normal(), K = K)
        fN_zero = gllvm(@formula(y ~ 0), Yg, site; family = Normal(), K = K)
        fN_noint = gllvm(@formula(y ~ 0 + x1), Yg, site; family = Normal(), K = K)
        @test length(coef(fN_int)) == p
        @test isempty(coef(fN_zero))
        @test length(coef(fN_noint)) == 1

        fPV = gllvm(f_cov, Yg, site; family = Normal(), K = K, pervar = true,
                    contrasts = contrasts, iterations = 30)
        @test fPV isa GaussianPerVarFit
        @test !hasfield(typeof(fPV), :coefficient_names)
        @test !hasfield(typeof(fPV), :species_names)
        @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fPV)})
        @test coef(fPV) == fPV.β
        @test length(coef(fPV)) == p + q
    end

    @testset "non-Gaussian covariate routes drop names and return slopes only" begin
        fP = gllvm(f_cov, Yp, site; family = Poisson(), K = K, contrasts = contrasts, iterations = 25)
        @test fP isa GllvmCovFit
        @test !hasfield(typeof(fP), :coefficient_names)
        @test !hasfield(typeof(fP), :species_names)
        @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fP)})
        @test fP.prior_metadata === nothing
        @test coef(fP) == fP.γ
        @test length(coef(fP)) == q
        @test length(fP.β) == p
        @test_throws ArgumentError coef_table(fP, Yp)
        ctP = coef_table(fP, Yp; X = Xcov)
        @test ctP.term[1:(p + q)] == vcat(["beta[$j]" for j in 1:p], ["gamma[$k]" for k in 1:q])

        fB = gllvm(f_cov, Yb, site; family = Binomial(), K = K, contrasts = contrasts, iterations = 25)
        @test fB isa GllvmCovFit
        @test !hasfield(typeof(fB), :coefficient_names)
        @test coef(fB) == fB.γ && length(coef(fB)) == q && length(fB.β) == p

        for (fam, Y, T) in (
            (NegativeBinomial(), Yp, NBGroupedCovFit),
            (Beta(), Ybeta, BetaGroupedCovFit),
            (Gamma(), Ygam, GammaGroupedCovFit),
            (Ordinal(), Yord, OrdinalPerTraitCovFit),
        )
            fit = gllvm(f_cov, Y, site; family = fam, K = K, contrasts = contrasts, iterations = 20)
            @test fit isa T
            @test !hasfield(typeof(fit), :coefficient_names)
            @test !hasfield(typeof(fit), :species_names)
            @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fit)})
            @test coef(fit) == fit.γ
            @test length(coef(fit)) == q
            @test length(fit.β) == p
        end

        fZIP = gllvm(f_cov, Yp, site; family = ZIPoisson(), K = K, contrasts = contrasts, iterations = 20)
        @test fZIP isa ZIPCovFit
        @test !hasfield(typeof(fZIP), :coefficient_names)
        @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fZIP)})
        @test coef(fZIP) == vcat(fZIP.γz, fZIP.γc)
        @test length(coef(fZIP)) == 2q
        @test length(fZIP.βz) == p && length(fZIP.βc) == p
    end

    @testset "non-Gaussian no-covariate routes drop names and return family intercepts" begin
        fP0 = gllvm(f_int, Yp, site; family = Poisson(), K = K, iterations = 20)
        @test fP0 isa PoissonFit
        @test !hasfield(typeof(fP0), :coefficient_names)
        @test coef(fP0) == fP0.β && length(coef(fP0)) == p

        fO0 = gllvm(f_int, Yord, site; family = Ordinal(), K = K, iterations = 20)
        @test fO0 isa OrdinalPerTraitFit
        @test !hasfield(typeof(fO0), :coefficient_names)
        @test coef(fO0) == fO0.β && length(coef(fO0)) == p

        fZIP0 = gllvm(f_int, Yp, site; family = ZIPoisson(), K = K, iterations = 20)
        @test fZIP0 isa ZIPFit
        @test !hasfield(typeof(fZIP0), :coefficient_names)
        @test coef(fZIP0) == vcat(fZIP0.βz, fZIP0.βc) && length(coef(fZIP0)) == 2p

        fM0 = gllvm(f_int, Ymult, site; family = GLLVModels.Multinomial(), K = 0, iterations = 20)
        @test fM0 isa MultinomialFit
        @test !hasfield(typeof(fM0), :coefficient_names)
        @test coef(fM0) == fM0.γ && size(coef(fM0)) == (2, 0)
        @test length(fM0.β) == 2
    end

    @testset "sources, grouping, and phylo formula routes retain coefficient_names" begin
        fSrc = gllvm(f_cov, Yg, site; family = Normal(), sources = SourceCovariance[],
                     sigma_eps_fixed = 0.5, contrasts = contrasts)
        @test fSrc isa GaussianSourcesFit
        @test hasfield(typeof(fSrc), :coefficient_names)
        @test !hasfield(typeof(fSrc), :species_names)
        @test !hasmethod(StatsModels.coefnames, Tuple{typeof(fSrc)})
        @test fSrc.coefficient_names == expected_cnames
        @test coef(fSrc) == fSrc.beta && length(coef(fSrc)) == p + q

        fGrpN = gllvm(f_cov, Yg, site; family = Normal(),
                      grouping = [GroupingTerm(:unit; mode = :indep)], unit = :unit,
                      contrasts = contrasts, iterations = 15)
        @test fGrpN isa GroupedGaussianFit
        @test fGrpN.coefficient_names == expected_cnames
        @test coef(fGrpN) == fGrpN.beta && length(coef(fGrpN)) == p + q

        fGrpP = gllvm(f_cov, Yp, site; family = Poisson(),
                      grouping = [GroupingTerm(:unit; mode = :indep)], unit = :unit,
                      contrasts = contrasts, iterations = 15)
        @test fGrpP isa GroupedNonGaussianFit
        @test fGrpP.coefficient_names == expected_cnames
        @test coef(fGrpP) == fGrpP.beta && length(coef(fGrpP)) == p + q

        phy = PrecisionPhy(random_balanced_tree(4; branch_length = 0.3))
        fPhy = gllvm(f_cov, Yg, site; family = Normal(), phylo = phy, phylo_rank = 1,
                     species_id = :sp, contrasts = contrasts, iterations = 15)
        @test fPhy isa PrecisionMultivariateFit
        @test fPhy.coefficient_names == expected_cnames
        @test coef(fPhy) == fPhy.beta && length(coef(fPhy)) == p + q
    end

    @testset "long-format route sorts species order and drops species/coefficient names" begin
        long = (
            trait = repeat(["t1", "t2", "t3"], inner = n),
            site = repeat(["s$(lpad(i, 2, '0'))" for i in 1:n], outer = p),
            yg = vec(permutedims(Yg)),
            x1 = repeat(x1, p),
        )
        perm = randperm(MersenneTwister(5), length(long.yg))
        shuffled = (
            trait = long.trait[perm],
            site = long.site[perm],
            yg = long.yg[perm],
            x1 = long.x1[perm],
        )
        f1 = gllvm(@formula(yg ~ 1 + x1), long; family = Normal(), K = K,
                   species = :trait, site = :site)
        f2 = gllvm(@formula(yg ~ 1 + x1), shuffled; family = Normal(), K = K,
                   species = :trait, site = :site)
        @test f1 isa GllvmFit && f2 isa GllvmFit
        @test !hasfield(typeof(f1), :species_names)
        @test !hasfield(typeof(f1), :coefficient_names)
        @test coef(f1) ≈ coef(f2) atol = 1e-8
        @test length(coef(f1)) == p + 1
    end
end

end # module
