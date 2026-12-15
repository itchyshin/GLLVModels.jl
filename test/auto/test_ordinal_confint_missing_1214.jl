using GLLVModels, Test
const _SA_ORD_NA_1214 = GLLVModels.StatsAPI

# Ordinal fits made from a `Y` with `missing` cells: `stderror(fit, Y)` and `confint(fit, Y)`
# returned NaN for every term, with no message. The fitters read `missing` as unobserved, but
# the interval adapters passed `Y` on unchanged: the marginal threw on the first `missing`,
# the adapter returned its 1e12 sentinel at every point, and the finite-difference Hessian of
# a constant is NaN. An explicit `mask` is refused for these fit types, so such a fit had no
# standard errors at all. gllvmTMB reports them (it drops the NA rows).
#
# Data: 4 traits x 80 sites, per-trait categories 3, 4, 3, 5, probit, K = 1; `0` codes a
# missing cell (40 of 320). Reference: gllvmTMB 0.9.0 (R 4.6.1, TMB 1.9.25),
#   value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), ordinal_probit(),
#   NA rows dropped, laplace_auto_refit = FALSE, n_init = 1; summary(sd_report, "fixed").
const _ORD_NA_ROWS_1214 = (
    "21032113210223111102122231033211310123323102221131033111210321123201212313031332",
    "43123021343210144343302322431034133220143113203343411023422140243414104224324023",
    "01311113011111310213132303123111022112210213331202222112021312210231311101212321",
    "32502424554034311140534444305324452033113420244543201121422011134440141234302543",
)

@testset "ordinal confint / stderror on a Y with missing cells (f8-25 second pass)" begin
    Yfull = [parse(Int, _ORD_NA_ROWS_1214[t][s]) for t in 1:4, s in 1:80]
    Y = Matrix{Union{Missing, Int}}(Yfull)
    Y[Yfull .== 0] .= missing
    obs = .!ismissing.(Y)
    @test count(ismissing, Y) == 40
    p = 4

    @testset "per-trait cutpoints: values against gllvmTMB" begin
        fit = fit_ordinal_gllvm_pertrait(Y; K = 1, link = GLLVModels.ProbitLink(), g_tol = 1e-8, iterations = 2000)
        @test fit.converged
        @test fit.loglik ≈ -344.80708676907 atol = 1e-5
        # the adapter's objective is the fit's own (it was the 1e12 sentinel)
        ad = GLLVModels._family_ci(fit, Y)
        @test -ad.nll(ad.θ) ≈ fit.loglik rtol = 1e-9
        se = _SA_ORD_NA_1214.stderror(fit, Y)
        @test length(se) == 15
        @test all(isfinite, se)
        r_se_beta = [0.1691334913, 0.3637060109, 0.2070801483, 0.1824150791]
        r_se_lam = [0.2288445542, 0.4934658640, 0.4157836743, 0.1884979711]
        @test isapprox(se[1:4], r_se_beta; rtol = 5e-4)
        @test isapprox(se[5:8], r_se_lam; rtol = 5e-4)
        ci = confint(fit, Y)
        @test ci.pd_hessian
        @test all(isfinite, ci.lower) && all(isfinite, ci.upper)
        @test all(ci.lower .< ci.estimate .< ci.upper)
        @test isapprox(ci.estimate[1:4], [0.29359730773, 1.19112849415, 0.06257138544, 0.93038344157]; atol = 2e-4)
        V = _SA_ORD_NA_1214.vcov(fit, Y)
        @test size(V) == (15, 15) && all(isfinite, V)
        @test sqrt.([V[i, i] for i in 1:15]) ≈ se
        pr = confint(fit, Y; method = :profile, parm = "beta[1]")
        @test isfinite(pr.lower[1]) && isfinite(pr.upper[1])
        @test pr.lower[1] < ci.estimate[1] < pr.upper[1]
        bt = confint(fit, Y; method = :bootstrap, n_boot = 20, seed = 11, parm = "beta[1]")
        @test bt.n_converged >= 10          # refits use the same observation mask
        @test isfinite(bt.lower[1]) && isfinite(bt.upper[1])
    end

    @testset "shared cutpoints" begin
        Ys = Matrix{Union{Missing, Int}}(min.(Yfull, 3))        # 3 categories on every trait
        Ys[Yfull .== 0] .= missing
        fit = fit_ordinal_gllvm(Ys; K = 1, link = GLLVModels.ProbitLink())
        ad = GLLVModels._family_ci(fit, Ys)
        @test -ad.nll(ad.θ) ≈ fit.loglik rtol = 1e-9
        se = _SA_ORD_NA_1214.stderror(fit, Ys)
        @test all(isfinite, se)
        ci = confint(fit, Ys)
        @test ci.pd_hessian
        @test all(ci.lower .< ci.estimate .< ci.upper)
    end

    @testset "unchanged: complete Y, and an explicit mask is still refused" begin
        Yc = replace(Y, missing => 1)
        Yi = Matrix{Int}(Yc)
        fit = fit_ordinal_gllvm_pertrait(Yi; K = 1, link = GLLVModels.ProbitLink())
        a = _SA_ORD_NA_1214.stderror(fit, Yi); b = _SA_ORD_NA_1214.stderror(fit, Yc)
        @test all(isfinite, a) && isequal(a, b)
        @test isequal(_SA_ORD_NA_1214.stderror(fit, Yi; mask = trues(size(Yi))), a)
        fm = fit_ordinal_gllvm_pertrait(Yi; K = 1, link = GLLVModels.ProbitLink(), mask = obs)
        @test_throws ArgumentError confint(fm, Yi; mask = obs)
        @test_throws ArgumentError confint(fm, Y; mask = obs)
        # a Y that is missing everywhere has no objective
        @test_throws ArgumentError _SA_ORD_NA_1214.stderror(fit, Matrix{Union{Missing, Int}}(fill(missing, 4, 80)))
    end
end
