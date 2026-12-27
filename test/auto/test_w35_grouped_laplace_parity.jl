using Test
using Distributions: Beta
using GLLVModels

@testset "Grouped Beta response limits match gllvmTMB" begin
    lo, hi = 1e-12, 1 - 1e-12
    for family in (Beta(4.0, 1.0), [Beta(4.0, 1.0), Beta(8.0, 1.0)])
        for y in (prevfloat(lo), nextfloat(hi))
            result = GLLVModels.joint_grouped_laplace_loglik(
                family, [0.5, y], ones(2), ones(2, 1), [0.0], zeros(2, 1);
                link = LogitLink())
            @test result.status === :invalid_data
            @test result.iterations == 0
        end
        # Both limits are inclusive in gllvmTMB R/fit-multi.R.
        result = GLLVModels.joint_grouped_laplace_loglik(
            family, [lo, hi], ones(2), ones(2, 1), [0.0], zeros(2, 1);
            link = LogitLink())
        @test result.converged
        @test isfinite(result.loglik)
    end
end
