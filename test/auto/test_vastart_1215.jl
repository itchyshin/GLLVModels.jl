using Test
using GLLVModels
using Random

# Starting-value keywords of the VA fitters are checked at entry and each message names the keyword.
@testset "VA fitters check Λ_init, β_init and φ_init at entry" begin
    Random.seed!(11)
    p, n, K = 4, 30, 1
    Yc = rand(0:6, p, n)
    Yp = 0.5 .+ rand(p, n)
    Yb = 0.1 .+ 0.8 .* rand(p, n)
    fits = [
        ("fit_poisson_gllvm_va", (; kw...) -> fit_poisson_gllvm_va(Yc; K = K, kw...)),
        ("fit_exponential_gllvm_va", (; kw...) -> fit_exponential_gllvm_va(Yp; K = K, kw...)),
        ("fit_beta_gllvm_va", (; kw...) -> fit_beta_gllvm_va(Yb; K = K, kw...)),
    ]
    for (name, f) in fits
        @testset "$name" begin
            @test_throws DimensionMismatch f(Λ_init = ones(p, 2))
            e = try; f(Λ_init = ones(p, 2)); nothing; catch err; err; end
            @test occursin("Λ_init", e.msg) && occursin(name, e.msg)
            @test_throws DimensionMismatch f(Λ_init = ones(p + 1, K))
            @test_throws DimensionMismatch f(β_init = zeros(p + 1))
            @test_throws DimensionMismatch f(β_init = zeros(p + 1), Λ_init = zeros(p, K))
            @test_throws ArgumentError f(β_init = fill(NaN, p))
            e = try; f(β_init = fill(Inf, p)); nothing; catch err; err; end
            @test e isa ArgumentError && occursin("β_init", e.msg)
            # valid starts still fit
            @test f(β_init = zeros(p), Λ_init = fill(0.1, p, K)) isa Any
        end
    end
    @testset "Beta φ_init" begin
        for bad in (-1.0, 0.0, NaN, Inf)
            e = try; fit_beta_gllvm_va(Yb; K = K, φ_init = bad); nothing; catch err; err; end
            @test e isa ArgumentError
            @test occursin("φ_init", e.msg)
        end
        # a vector is not a starting value for the one Beta precision
        e = try; fit_beta_gllvm_va(Yb; K = K, φ_init = fill(5.0, p)); nothing; catch err; err; end
        @test e isa ArgumentError && occursin("φ_init", e.msg)
        @test fit_beta_gllvm_va(Yb; K = K, φ_init = 5.0).φ > 0
    end
end
