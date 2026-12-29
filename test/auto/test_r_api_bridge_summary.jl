using GLLVModels, Random, Test

@testset "R Julia-engine summary and tidy options" begin
    rng = MersenneTwister(328)
    n = 30
    y = [1.0, 2.0, -1.0] .+ [0.9, 0.7, -0.65] * randn(rng, n)' .+ 0.55 * randn(rng, 3, n)
    data = (; unit = 1:n, a = y[1,:], b = y[2,:], c = y[3,:])
    fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                data; unit = :unit)
    rule = :gllvmtmb_julia
    @test summary(fit) isa GllvmSummary
    report = summary(fit; rule)
    @test report.header.nobs == 3n
    @test report.header.BIC ≈ report.header.df * log(3n) - 2report.header.logLik
    @test report.covariance.correlation.rownames == ["a", "b", "c"]
    @test occursin("Trait correlation:", sprint(show, MIME"text/plain"(), report))
    table = tidy(fit; rule)
    @test table.term == ["traita", "traitb", "traitc"]
    @test table.estimate == coef(fit)
    @test all(isnan, table.var"std.error")
    @test tidy(fit; rule, effects = :ran_pars).term == ["sd_global[a]", "sd_global[b]", "sd_global[c]"]
    @test isempty(tidy(fit; rule, effects = :cutpoint).term)
    @test_throws ArgumentError tidy(fit; rule, conf_int = true)
    @test_throws ArgumentError summary(fit; rule = :unknown)
end
