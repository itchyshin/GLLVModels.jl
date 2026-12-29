using GLLVModels, ForwardDiff, Test

@testset "NB2 shifted normalization and near-Poisson score" begin
    nodes, weights = GLLVModels._gauss_hermite(7)
    setprecision(BigFloat, 384) do
        for (r, y) in ((0.5, 0), (1.4, 1), (0.2, 16), (17.0, 500), (49.9, 1_000_000),
                       (50.1, 80), (500.0, 300_000), (1e4, 20), (1e8, 100),
                       (1e11, 1_000_000), (1e20, 1_000_000_000), (1e90, 100))
            logr = log(r)
            R = exp(BigFloat(logr))
            rise, slope = GLLVModels._va_nb2_logrise(logr, exp(logr), y)
            exact = if y <= 100
                sum(k -> log1p(k / R), 0:(y-1); init = zero(R))
            else
                GLLVModels.loggamma(R + y) - GLLVModels.loggamma(R) - y * log(R)
            end
            gradient = if y <= 100
                sum(k -> -k / (k + R), 0:(y-1); init = zero(R))
            else
                R * (GLLVModels.digamma(R + y) - GLLVModels.digamma(R)) - y
            end
            @test rise ≈ Float64(exact) rtol=1e-8 atol=0
            @test slope ≈ Float64(gradient) rtol=1e-8 atol=0
        end
        for r in (2.0, 50.0, 1e8, 1e20, 1e90), v in (0.0, 1e-8, 0.2)
            y, logr, μ = 3, log(r), 0.45
            R = exp(BigFloat(logr))
            drift = sum(k -> -k / (k + R), 0:(y-1))
            size_term(x) = begin
                ratio = exp(BigFloat(μ) + sqrt(2BigFloat(v)) * BigFloat(x)) / R
                (y + R) * ratio / (1 + ratio) - R * log1p(ratio)
            end
            expected = v == 0 ? size_term(0) :
                       sum(BigFloat(w) * size_term(x) for (x, w) in zip(nodes, weights)) / sqrt(big(π))
            _, _, _, estimate = GLLVModels._va_nb2_cell(logr, y, μ, v, nodes, weights)
            @test estimate ≈ Float64(drift + expected) rtol=2e-9 atol=0
        end
    end
    for r in (2.1, 50.1, 1e6), v in (1e-8, 0.2)
        θ = [log(r), 0.4, v]
        cell(x) = GLLVModels._va_nb2_cell(x[1], 8, x[2], x[3], nodes, weights)
        _, dμ, dv, da = cell(θ)
        @test [da, dμ, dv] ≈ ForwardDiff.gradient(x -> first(cell(x)), θ) rtol=1e-9 atol=1e-10
    end
end
