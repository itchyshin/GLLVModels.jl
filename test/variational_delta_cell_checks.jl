using GLLVModels, Test, ForwardDiff
@testset "Shared-predictor Delta occurrence and positive-part scores" begin
    GL = GLLVModels
    nodes, weights = GL._gauss_hermite(7)

    # Whole scalar reference from the pinned conditional occurrence and
    # positive-part formulas, differentiated independently.
    function reference(kind, a, y, μ, v)
        v >= 0 || throw(ArgumentError("negative projected variance"))
        scale = sqrt(2v)
        occurrence = sum(w * log1p(exp(μ + scale*x)) for (x,w) in zip(nodes, weights)) / sqrt(pi)
        iszero(y) && return -occurrence
        logy = log(y)
        if kind == "gamma"
            shape = exp(-2a)
            return μ - occurrence + shape * log(shape) - GL.loggamma(shape) +
                   (shape-1)*logy - shape*μ - shape*y*exp(-μ+v/2)
        end
        return μ - occurrence - logy - 0.5*(log(2pi)+2a+exp(-2a)*((logy-μ)^2+v))
    end

    for kind in ("lognormal","gamma"), y in (0.0, 0.01, 2.2),
        (a, μ, v) in ((-0.65,0.2,0.15),(0.15,-2.1,0.8),(-0.3,2.3,1e-7))
        f(p) = reference(kind,p[1],y,p[2],p[3])
        marker = kind == "gamma" ? DeltaGamma() : DeltaLogNormal()
        actual = GL._va_delta_cell(marker, a, y, μ, v, nodes, weights)
        expected = f([a,μ,v])
        expected_gradient = ForwardDiff.gradient(f,[a,μ,v])
        iszero(y) && @test iszero(actual[4])
        @test actual[1] ≈ expected atol=2e-10
        @test [actual[4],actual[2],actual[3]] ≈ expected_gradient atol=2e-9
    end
end
