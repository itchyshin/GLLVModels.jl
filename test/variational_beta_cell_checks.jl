using GLLVModels, Test, ForwardDiff

@testset "Beta score at large or unequal fitted shapes" begin
    setprecision(BigFloat, 256) do
        for (phi, η, y) in ((1e6, 0.0, 0.5), (1e18, 0.0, 0.5), (1e18, 0.0, 0.50000000001),
                           (1e12, 0.7, 0.63), (1e10, -5.0, 0.004), (50.0, -35.0, 0.42),
                           (50.0, 35.0, 0.42), (12.0, 720.0, 0.34), (12.0, -720.0, 0.34), (1e6, 0.01, 0.001), (1e12, 0.001, 0.999),
                           (1e18, 40.0, prevfloat(1.0)), (1e18, -40.0, 1e-16),
                           (1e12, 30.0, 1 - 1e-12), (1e14, -32.0, 2e-14))
            logphi = log(phi)
            value, dη, dscale = GLLVModels._va_beta_node(logphi, η, y)
            # Use the exact rounded shapes of the production node when testing
            # cancellation. Shape construction is checked separately by AD.
            A = BigFloat(exp(logphi - GLLVModels._va_softplus(-η)))
            B = BigFloat(exp(logphi - GLLVModels._va_softplus(η)))
            S, Y = A + B, BigFloat(y)
            C = GLLVModels.digamma(S)
            vs = GLLVModels.loggamma(S) - GLLVModels.loggamma(A) - GLLVModels.loggamma(B) + (A - 1) * log(Y) + (B - 1) * log1p(-Y)
            as = C - GLLVModels.digamma(A) + log(Y)
            bs = C - GLLVModels.digamma(B) + log1p(-Y)
            @test value ≈ Float64(vs) atol=2e-10 rtol=2e-11
            @test dη ≈ Float64(A * (B / S) * (as - bs)) atol=2e-9 rtol=2e-10
            @test dscale ≈ Float64(A * as + B * bs) atol=2e-9 rtol=2e-10
        end
    end
    for point in ([log(12.0), 0.4], [log(1e4), 0.4], [log(1e4), -0.9])
        _, dη, dlogphi = GLLVModels._va_beta_node(point..., 0.35)
        derivative = ForwardDiff.gradient(x -> first(GLLVModels._va_beta_node(x..., 0.35)), point)
        @test derivative ≈ [dlogphi, dη] atol=2e-9
    end
end

@testset "Unclipped Beta quadrature and variance floor" begin
    nodes, weights = GLLVModels._gauss_hermite(7)
    cell(x) = GLLVModels._va_beta_cell(x[1], 0.34, x[2], x[3], nodes, weights)
    for η in (-40.0, 0.25, 40.0), v in (0.0, 0.2)
        point = [log(12.0), η, v]
        _, a, b, c = cell(point)
        @test ForwardDiff.gradient(x -> first(cell(x)), point) ≈ [c, a, b] atol=1e-9
    end
    stable = first(cell([log(12.0), 40.0, 0.0]))
    @test abs(stable - GLLVModels._beta_logpdf_eta(40.0, 0.34, 12.0)) > 5
end
