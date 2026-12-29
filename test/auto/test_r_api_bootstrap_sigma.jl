using GLLVModels, StableRNGs, Test

@testset "Ordinary wide covariance bootstrap" begin
    rng = StableRNG(994)
    n = 54
    z = randn(rng,n)
    data = (; unit=reverse(1:n), a=z + .3randn(rng,n), b=.5z + .4randn(rng,n),
             c=-.7z + .5randn(rng,n))
    formula = :(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false))
    fit = gllvm(formula,data; unit=:unit)
    original = bootstrap_Sigma(fit.fit; y=fit.responses, X=fit.design, n_boot=3)
    forwarded = bootstrap_Sigma(fit; n_boot=3)
    @test isequal(original,forwarded)
    report = @test_logs (:warn,r"achievable coverage is capped") match_mode=:any bootstrap_Sigma(fit;
        rule=:gllvmtmb, n_boot=3, level=:unit, what=:Sigma, seed=12, progress=false, keep_draws=true)
    @test report.level == [:B]
    @test report.n_boot == 3
    @test length(report.draws) == 3
    @test report.n_failed < report.n_boot
    @test report.point_est.Sigma_B ≈ fit.fit.pars.Λ * fit.fit.pars.Λ'
    @test original.estimate[1] > report.point_est.Sigma_B[1,1]
    @test_throws ArgumentError bootstrap_Sigma(fit; rule=:unavailable)
    @test_throws ArgumentError bootstrap_Sigma(fit; rule=:gllvmtmb, level=:phy,
        n_boot=1, progress=false, seed=12)
    @test_throws ArgumentError bootstrap_Sigma(fit; rule=:gllvmtmb, n_boot=0, progress=false)
    @test_throws ArgumentError bootstrap_Sigma(fit; rule=:gllvmtmb, newdata=data,
        n_boot=1, progress=false)
end
