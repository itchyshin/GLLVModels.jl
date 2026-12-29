using DelimitedFiles, GLLVModels, Test

dir = only(ARGS)
read_case(name) = readdlm(joinpath(dir, "$name.tsv"), '\t', Float64)
@testset "Pinned R covariance bootstrap" begin
    for name in ("ordered", "reversed")
        @testset "$name" begin
            raw = read_case(name)
            data = (; unit=Int.(raw[:, 1]), a=raw[:, 2], b=raw[:, 3], c=raw[:, 4])
            fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false)),data; unit=:unit)
            @test fit.fit.converged
            report = @test_logs (:warn,r"achievable coverage is capped") match_mode=:any bootstrap_Sigma(fit;
                rule=:gllvmtmb, n_boot=8, level=:unit, what=(:Sigma,:R,:communality),
                conf=.8, seed=19, progress=false, keep_draws=true)
            likelihood, failed, ceiling, level = vec(read_case("$name-summary"))
            @test loglikelihood(fit) ≈ likelihood atol=1e-8 rtol=0
            @test report.n_failed == failed
            @test report.coverage_ceiling ≈ ceiling atol=1e-15 rtol=0
            @test report.conf == level
            @test report.level == [:B]
            @test report.what == [:Sigma,:R,:communality]
            @test report.ci_method == "percentile"
            @test report.n_boot == 8
            @test report.n_effective.communality_B == Int.(vec(read_case("$name-n_effective-communality_B")))
            @test keys(report.point_est) == (:Sigma_B,:R_B,:communality_B)
            raw_sim = hcat(vec.(GLLVModels._wide_rank_one_bootstrap_draws(fit,nothing,8,19))...)
            @test maximum(abs,raw_sim-read_case("$name-simulated")) <= 1e-5
            for key in keys(report.point_est)
                for field in (:point_est,:ci_lower,:ci_upper)
                    actual = getproperty(getproperty(report,field),key)
                    expected = reshape(read_case("$name-$field-$key"),size(actual))
                    @test maximum(abs,actual-expected) <= 1e-5
                end
                draws = hcat([vec(getproperty(draw,key)) for draw in report.draws]...)
                @test maximum(abs,draws-read_case("$name-draws-$key")) <= 1e-5
            end
        end
    end
end
