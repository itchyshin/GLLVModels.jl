# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
base = permutedims(data[:, 1:3])
@testset "Saved Poisson quadrature Wald intervals" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(base)
        if scenario == "masked"
            Y[2, 3] = Y[1, 6] = missing
            Y[:, end] .= missing
        end
        fit = gllvm(@formula(value ~ 1), Y, (; unit=data[:, 4]);
                    family=GLLVModels.Poisson(), K=1, aghq=15)
        @test fit.converged && fit.integration.actual === :aghq
        coords = copy(fit.theta_packed)
        estimate = loglikelihood(fit)
        full = confint(fit; parm="beta", level=0.9)
        @test full == confint(fit, Y; parm="beta", method=:wald, level=0.9)
        @test full == confint(fit; y=Y, parm="beta", method=:wald, level=0.9)
        @test full.pd_hessian && full.objective === :aghq && full.gradient_kind === :frozen_surrogate
        @test full.term == ["beta[1]", "beta[2]", "beta[3]"]
        se = standard_errors(fit)
        @test se.pd_hessian && se.term[1:3] == full.term
        @test se.estimate[1:3] == full.estimate && se.se[1:3] == full.se
        requested = confint(fit; parm=["beta[3]", "beta[1]"], level=0.9)
        @test requested.term == full.term[[3, 1]]
        @test requested.lower == full.lower[[3, 1]]
        reference, _ = readdlm(joinpath(ARGS[2], "$scenario.tsv"), '\t', Any; header=true)
        @test collect(reference[:, 1]) == ["b_fix[1]", "b_fix[2]", "b_fix[3]"]
        values = hcat(full.estimate, full.lower, full.upper, full.se)
        gaps = maximum(abs.(values - Float64.(reference[:, 2:5])); dims=1)
        @test maximum(gaps) < 2e-5
        println(scenario, " Estimate, lower, upper and SE gaps: ", vec(gaps))
        @test_throws ArgumentError confint(fit; objective=:laplace)
        @test_throws ArgumentError confint(fit; mask=trues(size(Y)))
        @test_throws ArgumentError confint(fit; rule=:gllvmtmb_julia)
        @test fit.theta_packed == coords && loglikelihood(fit) == estimate
    end
    laplace = gllvm(@formula(value ~ 1), base, (; unit=data[:, 4]); family=GLLVModels.Poisson(), K=1)
    @test_throws ArgumentError confint(laplace)
    @test_throws ArgumentError standard_errors(laplace)
    @test confint(laplace; y=base, parm="beta", level=0.9) ==
          confint(laplace, base; parm="beta", level=0.9)
end
