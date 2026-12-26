using Test, GLLVModels, Random, Distributions

# Student-t, two honesty rules (decisions of 15 Dec).
#  1. `fit_studentt_gllvm` accepts the identity link only.
#  2. With `hessian = :fisher`, a fit whose objective cannot be evaluated one small step
#     either side of the estimate in some log sigma is reported as not converged, with one
#     warning. The numbers are returned as before.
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

@testset "Student-t hessian = :fisher with a non-finite neighbour is not converged" begin
    Y = _st1215_data(714)   # the data of test_studentt_disp_group.jl, composition with :fisher
    f = @test_logs (:warn, r"hessian = :fisher") fit_studentt_gllvm(Y; K = 1, nu = 5.0,
            disp_group = :species, hessian = :fisher, iterations = 400)
    @test f isa GLLVModels.StudentTFit
    @test !f.converged
    @test length(f.σ) == 5 && all(isfinite, f.σ)   # numbers are still returned
    @test isfinite(f.loglik)
    # the observed-curvature fit of the same data is untouched
    g = fit_studentt_gllvm(Y; K = 1, nu = 5.0, disp_group = :species, hessian = :observed,
                           iterations = 400)
    @test g.converged
    # a fisher fit with a usable neighbourhood stays converged and silent
    Y2 = _st1215_data(2026; p = 4, n = 150)
    h = @test_logs fit_studentt_gllvm(Y2; K = 1, nu = 5.0, hessian = :fisher)
    @test h.converged
end
