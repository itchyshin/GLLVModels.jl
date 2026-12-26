using GLLVModels, Test, Random, LinearAlgebra

# Three per-site marginal log-likelihoods ran an `@inbounds` loop over `view(mask, :, i)` /
# `view(offset, :, i)` (and over the rows of `Y`) without comparing the shapes first, so a
# mis-shaped argument was read out of bounds and a finite number for some other model came
# back. A shape error must be an error whether or not the session checks bounds.
const _FMS = GLLVModels

# Only a shape error counts: under --check-bounds=yes the unfixed code throws BoundsError,
# under the default it returns a number.
_fms_shape_error(f) = try f(); false catch e; e isa Union{DimensionMismatch, ArgumentError} end

@testset "family marginals refuse mis-shaped Y, mask and offset" begin
    Random.seed!(4)
    p, n = 6, 4
    Λ = reshape([0.8, -0.5, 0.3, 0.6, -0.2, 0.4], p, 1)
    β = [0.5, 1, 0.2, 0.8, 0.1, 0.6]
    Y = rand(1:6, p, n)

    @testset "compoisson_marginal_loglik_laplace" begin
        cm = (Y, L, b; kw...) -> _FMS.compoisson_marginal_loglik_laplace(Y, L, b, 0.8; kw...)
        base = cm(Y, Λ, β)
        @test isfinite(base)
        @test cm(Y, Λ, β; mask = trues(p, n)) == base
        @test _fms_shape_error(() -> cm(vcat(Y, Y[1:2, :]), Λ, β))
        @test _fms_shape_error(() -> cm(Y[1:4, :], Λ, β))
        @test _fms_shape_error(() -> cm(Y, Λ[1:5, :], β[1:5]))
        @test _fms_shape_error(() -> cm(Y, Λ, β[1:5]))
        @test _fms_shape_error(() -> cm(Y, Λ, β; mask = trues(4, n)))
        @test _fms_shape_error(() -> cm(Y, Λ, β; mask = trues(p, 2)))
        @test _fms_shape_error(() -> cm(Y, Λ, β; mask = trues(p, n + 1)))
    end

    @testset "studentt_marginal_loglik_laplace (per-trait σ)" begin
        Yr = rand(p, n) .+ 0.2
        st = (Y, L, b; kw...) -> _FMS.studentt_marginal_loglik_laplace(Y, L, b,
                                        fill(0.9, size(L, 1)); ν = 5.0, kw...)
        base = st(Yr, Λ, β)
        @test isfinite(base)
        @test st(Yr, Λ, β; offset = zeros(p, n), mask = trues(p, n)) == base
        @test _fms_shape_error(() -> st(Yr, Λ, β; offset = zeros(p, 1)))
        @test _fms_shape_error(() -> st(Yr, Λ, β; offset = zeros(p, 2)))
        @test _fms_shape_error(() -> st(Yr, Λ, β; offset = zeros(p - 1, n)))
        @test _fms_shape_error(() -> st(Yr, Λ, β; mask = trues(p, 2)))
        @test _fms_shape_error(() -> st(Yr, Λ, β; mask = trues(p - 2, n)))
        @test _fms_shape_error(() -> st(vcat(Yr, Yr[1:2, :]), Λ, β))
        @test _fms_shape_error(() -> st(Yr, Λ, β[1:5]))
    end

    @testset "truncated_nbinom2_pertrait_marginal_loglik_laplace" begin
        tn = (Y, L, b; kw...) -> _FMS.truncated_nbinom2_pertrait_marginal_loglik_laplace(
                                        Y, L, b, fill(3.0, p); kw...)
        base = tn(Y, Λ, β)
        @test isfinite(base)
        @test tn(Y, Λ, β; offset = zeros(p, n), mask = trues(p, n)) == base
        @test _fms_shape_error(() -> tn(Y, Λ, β; offset = zeros(p, 1)))
        @test _fms_shape_error(() -> tn(Y, Λ, β; offset = zeros(p, 2)))
        @test _fms_shape_error(() -> tn(Y, Λ, β; mask = trues(p, 2)))
        @test _fms_shape_error(() -> tn(Y, Λ, β; mask = trues(p - 2, n)))
        @test _fms_shape_error(() -> tn(vcat(Y, Y[1:2, :]), Λ, β))
        @test _fms_shape_error(() -> tn(Y, Λ, β[1:5]))
    end
end
