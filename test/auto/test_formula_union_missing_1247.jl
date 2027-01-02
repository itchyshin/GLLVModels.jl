# refs #1247: complete Union{Missing,Float64} and Union{Missing,Int} covariates
# must be narrowed to continuous numeric columns while preserving Bool, non-Real,
# and incomplete missing-value handling.
using Test, GLLVModels, Random, Distributions, StatsModels

@testset "gllvm formula Union{Missing} numeric covariates (refs #1247)" begin
    rng = MersenneTwister(1247)
    p, n = 4, 48
    x = randn(rng, n)
    xu = Vector{Union{Missing, Float64}}(x)
    xi = rand(rng, -3:3, n)
    xiu = Vector{Union{Missing, Int}}(xi)

    eta = [0.15j + 0.4 * x[i] for j in 1:p, i in 1:n]
    Yp = [Float64(rand(rng, Poisson(exp(0.3e)))) for e in eta]
    Yg = eta .+ 0.5 .* randn(rng, p, n)

    eta_i = [0.15j + 0.25 * xi[i] for j in 1:p, i in 1:n]
    Ypi = [Float64(rand(rng, Poisson(exp(0.3e)))) for e in eta_i]
    Ygi = eta_i .+ 0.5 .* randn(rng, p, n)

    f = @formula(y ~ 1 + x)

    @testset "site model matrix stays single continuous slope" begin
        for (concrete, union_col) in ((x, xu), (xi, xiu))
            mm_ref, cn_ref = GLLVModels._build_site_modelmatrix(f.rhs, (x = concrete,))
            mm_u, cn_u = GLLVModels._build_site_modelmatrix(f.rhs, (x = union_col,))
            @test size(mm_ref, 2) == 1
            @test size(mm_u, 2) == 1
            @test mm_u == mm_ref
            @test cn_u == cn_ref == ["x"]
        end
    end

    @testset "Union{Missing,Float64} matches Vector{Float64}" begin
        a_p = gllvm(f, Yp, (x = x,); family = Poisson(), K = 1)
        b_p = gllvm(f, Yp, (x = xu,); family = Poisson(), K = 1)
        @test dof(a_p) == dof(b_p)
        @test length(coef(a_p)) == length(coef(b_p)) == 1
        @test loglikelihood(a_p) == loglikelihood(b_p)

        a_g = gllvm(f, Yg, (x = x,); family = Normal(), K = 1)
        b_g = gllvm(f, Yg, (x = xu,); family = Normal(), K = 1)
        @test dof(a_g) == dof(b_g)
        @test length(coef(a_g)) == length(coef(b_g)) == p + 1
        @test loglikelihood(a_g) == loglikelihood(b_g)
    end

    @testset "Union{Missing,Int} matches Vector{Int}" begin
        a_p = gllvm(f, Ypi, (x = xi,); family = Poisson(), K = 1)
        b_p = gllvm(f, Ypi, (x = xiu,); family = Poisson(), K = 1)
        @test dof(a_p) == dof(b_p)
        @test length(coef(a_p)) == length(coef(b_p)) == 1
        @test loglikelihood(a_p) == loglikelihood(b_p)

        a_g = gllvm(f, Ygi, (x = xi,); family = Normal(), K = 1)
        b_g = gllvm(f, Ygi, (x = xiu,); family = Normal(), K = 1)
        @test dof(a_g) == dof(b_g)
        @test length(coef(a_g)) == length(coef(b_g)) == p + 1
        @test loglikelihood(a_g) == loglikelihood(b_g)
    end

    @testset "Bool, non-Real, empty Missing, and actual missing values stay untouched" begin
        xbu = Vector{Union{Missing, Bool}}(rand(rng, Bool, n))
        @test GLLVModels._narrow_union_missing_numeric(xbu) === xbu
        @test eltype(GLLVModels._formula_narrow_union_cols(f.rhs, (x = xbu,)).x) === Union{Missing, Bool}

        xsu = Vector{Union{Missing, String}}(repeat(["a", "b"], outer = n ÷ 2))
        xsym = Vector{Union{Missing, Symbol}}(repeat([:a, :b], outer = n ÷ 2))
        xcu = Vector{Union{Missing, ComplexF64}}(complex.(x))
        xempty = Missing[]
        @test GLLVModels._narrow_union_missing_numeric(xsu) === xsu
        @test GLLVModels._narrow_union_missing_numeric(xsym) === xsym
        @test GLLVModels._narrow_union_missing_numeric(xcu) === xcu
        @test GLLVModels._narrow_union_missing_numeric(xempty) === xempty

        xm = copy(xu)
        xm[4] = missing
        @test GLLVModels._narrow_union_missing_numeric(xm) === xm
        @test_throws ArgumentError gllvm(f, Yg, (x = xm,); family = Normal(), K = 1)
    end
end
