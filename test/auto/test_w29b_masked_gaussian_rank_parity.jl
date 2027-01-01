using GLLVModels, Test

@testset "Gaussian kernel restart eligibility is stricter than loose convergence" begin
    eligible(g; converged=true, loglik=-10.0) =
        GLLVModels._gaussian_restart_eligible((; converged, loglik, gradient_norm=g))
    @test eligible(prevfloat(0.01))
    @test !eligible(0.01)
    @test !eligible(NaN)
    @test !eligible(0.0; converged=false)
    @test !eligible(0.0; loglik=-Inf)

    groups = collect(1:6)
    sources = [SourceCovariance([rho^abs(i-j) for i in groups, j in groups];
                                groups, name, rank=1, unique=true)
               for (name, rho) in ((:left, 0.2), (:right, 0.7))]
    Y = [sin(i + j) for i in 1:3, j in groups]
    mask = trues(size(Y))
    mask[2, 3] = false
    Y[2, 3] = NaN
    # Let Optim accept the starting points. None passes the independent R diagnostic.
    result = GLLVModels._fit_two_kernel_gaussian_restarts(Y, mask, sources;
        coefficient_names=nothing, sigma_eps_fixed=0.25, g_tol=1e6)
    @test length(result.attempts) == 3
    @test all(a -> a.converged && isfinite(a.loglik) && a.gradient_norm >= 0.01,
              result.attempts)
    @test all(a -> !a.eligible && occursin("gradient", a.message), result.attempts)
    @test result.chosen_start === nothing
    @test result.fit === nothing
end
