using Test
using GLLVModels
using Random

# The seven *_marginal_loglik_va objectives check the response support of every observed cell:
# an out-of-support cell is one ArgumentError naming the function and the first bad cell (before,
# a finite value, -Inf, NaN, InexactError or DomainError came back, depending on the family).
# A non-finite r (NB) or phi (Beta) is refused like a non-positive one.
@testset "VA marginals check the response support and the dispersion" begin
    Random.seed!(5)
    p, n, K = 4, 30, 1
    Λ = 0.3 .* randn(p, K)
    β = zeros(p)
    Yc = rand(1:5, p, n)
    Yp = 0.5 .+ rand(p, n)
    Yb = 0.1 .+ 0.8 .* rand(p, n)
    Nm = fill(5, p, n)
    Ybin = rand(0:5, p, n)
    GM = GLLVModels
    cases = [
        ("poisson_marginal_loglik_va", Yc, [2.5, -1.0], Y -> GM.poisson_marginal_loglik_va(Y, Λ, β)),
        ("nb_marginal_loglik_va", Yc, [2.5, -1.0], Y -> GM.nb_marginal_loglik_va(Y, Λ, β, 2.0)),
        ("binomial_marginal_loglik_va", Ybin, [6.0, -1.0], Y -> GM.binomial_marginal_loglik_va(Y, Nm, Λ, β)),
        ("gamma_marginal_loglik_va", Yp, [0.0, -1.0], Y -> GM.gamma_marginal_loglik_va(Y, Λ, β, 2.0)),
        ("exponential_marginal_loglik_va", Yp, [0.0, -1.0], Y -> GM.exponential_marginal_loglik_va(Y, Λ, β)),
        ("beta_marginal_loglik_va", Yb, [1.0, 0.0, -0.5], Y -> GM.beta_marginal_loglik_va(Y, Λ, β, 5.0)),
        ("delta_gamma_marginal_loglik_va", Yp, [-1.0], Y -> GM.delta_gamma_marginal_loglik_va(Y, Λ, β, β, 2.0)),
    ]
    for (name, Y, bads, f) in cases
        @testset "$name" begin
            @test isfinite(f(Y))
            for bad in bads
                Yx = Matrix{Float64}(Y)
                Yx[2, 3] = bad
                err = try; f(Yx); nothing; catch e; e; end
                @test err isa ArgumentError
                @test occursin(name, err.msg)
                @test occursin("Y[2, 3] = $bad", err.msg)
            end
        end
    end
    @testset "a masked-out bad cell is not read" begin
        Yx = Float64.(Yp); Yx[3, 4] = -1.0
        M = trues(p, n); M[3, 4] = false
        @test isfinite(GM.exponential_marginal_loglik_va(Yx, Λ, β; mask = M))
    end
    @testset "non-finite dispersion is refused" begin
        for bad in (Inf, NaN, 0.0, -1.0)
            @test_throws ArgumentError GM.nb_marginal_loglik_va(Yc, Λ, β, bad)
            @test_throws ArgumentError GM.beta_marginal_loglik_va(Yb, Λ, β, bad)
        end
        @test isfinite(GM.nb_marginal_loglik_va(Yc, Λ, β, 2.0))
    end
    @testset "fitters on admitted data are unaffected" begin
        Ym = Matrix{Union{Missing, Int}}(Yc); Ym[2, 3] = missing
        @test isfinite(fit_poisson_gllvm_va(Ym; K = K).loglik)
        @test isfinite(fit_exponential_gllvm_va(Yp; K = K).loglik)
        @test isfinite(fit_gamma_gllvm_va(Yp; K = K).loglik)
        Yd = copy(Yp); Yd[1, 1:10] .= 0.0
        @test isfinite(fit_delta_gamma_gllvm_va(Yd; K = K).loglik)
    end
end
