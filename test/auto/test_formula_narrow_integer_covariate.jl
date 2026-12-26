using Test
using GLLVModels
using Random
using Distributions: Normal
using StatsModels

# A function term (`temp^2`, `abs2(temp)`) was applied to the covariate column in the
# integer type it was stored in, so an Int8 / UInt8 / Int16 column wrapped around
# (Int8(12)^2 == -112) and the fit differed from the same column held as Int64, with
# converged = true and no message.
@testset "formula covariates: narrow integer columns do not wrap in function terms" begin
    Random.seed!(11)
    p, n = 5, 50
    temp = rand(1:20, n)
    Y = randn(p, n) .+ 0.05 .* temp'
    _ll(f) = hasproperty(f, :loglik) ? f.loglik : f.logLik

    f_sq = @formula(y ~ 1 + temp + temp^2)
    f_abs2 = @formula(y ~ 1 + abs2(temp))

    @testset "site design" begin
        for f in (f_sq, f_abs2)
            ref, ref_names = GLLVModels._build_site_modelmatrix(f.rhs, (temp = temp,))
            @test maximum(ref) == maximum(temp)^2
            for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32)
                mm, names = GLLVModels._build_site_modelmatrix(f.rhs, (temp = T.(temp),))
                @test mm == ref
                @test names == ref_names
            end
        end
        tm = Vector{Union{Missing, Int8}}(Int8.(temp))
        ref, _ = GLLVModels._build_site_modelmatrix(f_abs2.rhs, (temp = temp,))
        @test GLLVModels._build_site_modelmatrix(f_abs2.rhs, (temp = tm,))[1] == ref
        # an integer-coded factor keeps its levels and coefficient names
        hab = repeat(1:3, n)[1:n]
        cn(T) = GLLVModels._build_site_modelmatrix((@formula(y ~ 1 + hab)).rhs, (hab = T.(hab),);
                                                    contrasts = Dict{Symbol, Any}(:hab => DummyCoding()))
        @test cn(Int8)[2] == cn(Int64)[2]
        @test cn(Int8)[1] == cn(Int64)[1]
    end

    @testset "fits" begin
        for f in (f_sq, f_abs2), pervar in (false, true)
            ref = gllvm(f, Y, (temp = temp,); family = Normal(), K = 1, pervar = pervar)
            for T in (Int8, UInt8)
                fit = gllvm(f, Y, (temp = T.(temp),); family = Normal(), K = 1, pervar = pervar)
                @test _ll(fit) ≈ _ll(ref) rtol = 1e-10
            end
        end
    end
end
