using GLLVModels, ForwardDiff, Test

function grouped_beta_binomial_reference(logphi, η, y, n)
    r = exp(logphi)
    lp = -log1p(exp(-η))
    lq = -log1p(exp(η))
    a, b = exp(logphi + lp), exp(logphi + lq)
    t, f = y, n - y
    c = GLLVModels.loggamma(BigFloat(n) + 1) - GLLVModels.loggamma(BigFloat(y) + 1) - GLLVModels.loggamma(BigFloat(f) + 1)
    value = c + GLLVModels.loggamma(a + t) - GLLVModels.loggamma(a) + GLLVModels.loggamma(b + f) - GLLVModels.loggamma(b) -
            GLLVModels.loggamma(r + n) + GLLVModels.loggamma(r)
    da = a * (GLLVModels.digamma(a + t) - GLLVModels.digamma(a))
    db = b * (GLLVModels.digamma(b + f) - GLLVModels.digamma(b))
    return value, exp(lq) * da - exp(lp) * db,
           da + db - r * (GLLVModels.digamma(r + n) - GLLVModels.digamma(r))
end

@testset "Beta-binomial endpoint counts and shifted Gamma tail scores" begin
    setprecision(BigFloat, 512) do
        for r in (0.1, 12.0, 100.0, 1e16), η in (-1000.0, -40.0, 0.1, 40.0, 1000.0), y in (0, 3, 12)
            n = 12
            logphi = log(r)
            node(a, x) = begin
                v, m, _, d = GLLVModels._va_betabinomial_cell(a, (y, n), x, 0.0, (0.0,), (sqrt(π),))
                (v, m, d)
            end
            estimated = node(logphi, η)
            expected = grouped_beta_binomial_reference(BigFloat(logphi), BigFloat(η), y, n)
            @test collect(estimated) ≈ Float64.(collect(expected)) rtol=2e-10 atol=1e-10
            cell(x) = first(node(x[1], x[2]))
            @test reverse(collect(estimated[2:3])) ≈ ForwardDiff.gradient(cell, [logphi, η]) rtol=2e-10 atol=1e-10
        end
    end
end

@testset "Zero-truncated Poisson log-rate score and lower endpoint" begin
    for η in (-1000.0, -35.0, -7.0, -6.8, 0.2, 5.0), y in (1, 4)
        logfactorial = GLLVModels.loggamma(float(y) + 1)
        value, score = GLLVModels._va_truncpois_node(y, η, logfactorial)
        @test isfinite(value)
        @test score ≈ ForwardDiff.derivative(x -> first(GLLVModels._va_truncpois_node(y, x, logfactorial)), η) atol=1e-10
    end
    λ = exp(-35.0)
    @test first(GLLVModels._va_truncpois_node(1, -35.0, 0.0)) ≈ -λ / 2 rtol=1e-12
    @test GLLVModels._va_truncpois_node(1, -1000.0, 0.0) == (0.0, 0.0)
end

include("variational_truncnb2_cell_checks.jl")

include("variational_student_cell_checks.jl")

include("variational_tweedie_cell_checks.jl")

include("variational_nb1_cell_checks.jl")

include("variational_delta_cell_checks.jl")

include("variational_ordinal_cell_checks.jl")

include("variational_binomial_link_checks.jl")
