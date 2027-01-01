using Test, GLLVModels, Random, Distributions

# `fit_studentt_gllvm` accepts the identity link only: the location is
# unconstrained and the start values are on the identity scale. On main a `LogLink()` call
# returned a fit marked converged.
function _st1215_data(seed; p = 5, n = 100, K = 1, ν = 5.0)
    Random.seed!(seed)
    β = 0.3 .* randn(p); Λ = 0.3 .* randn(p, K); σ = 0.3 .+ 0.4 .* rand(p)
    Z = randn(K, n); η = β .+ Λ * Z; Y = zeros(p, n)
    for t in 1:p, s in 1:n
        Y[t, s] = η[t, s] + σ[t] * rand(TDist(ν))
    end
    return Y
end

@testset "fit_studentt_gllvm refuses a non-identity link" begin
    Y = _st1215_data(714)
    for lk in (LogLink(), LogitLink())
        err = try; fit_studentt_gllvm(Y; K = 1, nu = 5.0, link = lk); nothing; catch e; e; end
        @test err isa ArgumentError
        @test occursin("link", err.msg)
        @test occursin("IdentityLink", err.msg)
    end
    @test fit_studentt_gllvm(Y; K = 1, nu = 5.0, link = IdentityLink()) isa GLLVModels.StudentTFit
end
