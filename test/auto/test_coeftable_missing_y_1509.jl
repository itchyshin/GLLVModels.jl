using Test, GLLVModels, Random, Distributions
const G = GLLVModels
using GLLVModels: StatsAPI

# #1509: `coeftable(fit)` without the response matrix must throw an ArgumentError
# naming `y` (like vcov / stderror / confint), not a MethodError.
@testset "coeftable without y: clear ArgumentError (#1509)" begin
    rng = MersenneTwister(1509)
    p, K, n = 4, 1, 60

    # Gaussian GllvmFit
    Λt = 0.6 .* randn(rng, p, K)
    y_gauss = Λt * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
    fit_gauss = fit_gaussian_gllvm(y_gauss; K = K)

    # Poisson fit (a non-GllvmFit member of AnyGllvmFit)
    β = 0.5 .* randn(rng, p) .+ 1.0
    λ = 0.5 .* randn(rng, p)
    Y_pois = Matrix{Int}(undef, p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            Y_pois[t, s] = rand(rng, Poisson(exp(β[t] + λ[t] * z)))
        end
    end
    fit_pois = fit_poisson_gllvm(Y_pois; K = 1)

    function _msg(f)
        err = try; f(); nothing; catch e; e; end
        @test err isa ArgumentError
        return err isa ArgumentError ? err.msg : ""
    end

    @testset "GllvmFit: 1-arg throws ArgumentError naming y" begin
        m = _msg(() -> StatsAPI.coeftable(fit_gauss))
        @test occursin("`y`", m)
        @test occursin("coeftable", m)
        @test occursin("coeftable(fit, y)", m)
        @test occursin("coef_table(fit, y)", m)
        # Same family of errors as vcov / stderror.
        @test_throws ArgumentError StatsAPI.vcov(fit_gauss)
        @test_throws ArgumentError StatsAPI.stderror(fit_gauss)
        # Explicit y = nothing is the same as omitting it.
        @test_throws ArgumentError StatsAPI.coeftable(fit_gauss; y = nothing)
    end

    @testset "GllvmFit: coeftable(fit, y) and coeftable(fit; y) match coef_table" begin
        ref = coef_table(fit_gauss, y_gauss)
        ct_pos = StatsAPI.coeftable(fit_gauss, y_gauss)
        ct_kw = StatsAPI.coeftable(fit_gauss; y = y_gauss)
        for ct in (ct_pos, ct_kw)
            @test ct isa GllvmCoefTable
            @test ct.term == ref.term
            @test isequal(ct.estimate, ref.estimate)
            @test isequal(ct.std_error, ref.std_error)
            @test isequal(ct.z, ref.z)
            @test isequal(ct.pvalue, ref.pvalue)
            @test isequal(ct.lower, ref.lower)
            @test isequal(ct.upper, ref.upper)
        end
    end

    @testset "keywords forward through the y = keyword form" begin
        ref = coef_table(fit_gauss, y_gauss; level = 0.9)
        ct = StatsAPI.coeftable(fit_gauss; y = y_gauss, level = 0.9)
        @test ct isa GllvmCoefTable
        @test ct.term == ref.term
        @test isequal(ct.lower, ref.lower)
        @test isequal(ct.upper, ref.upper)
        ref_b = coef_table(fit_gauss, y_gauss; parm = "sigma_eps")
        ct_b = StatsAPI.coeftable(fit_gauss; y = y_gauss, parm = "sigma_eps")
        @test ct_b.term == ref_b.term
        @test isequal(ct_b.estimate, ref_b.estimate)
    end

    @testset "other AnyGllvmFit types (PoissonFit): ArgumentError, not MethodError" begin
        m = _msg(() -> StatsAPI.coeftable(fit_pois))
        @test occursin("`y`", m)
        @test occursin("PoissonFit", m)
        @test occursin("coeftable(fit, y)", m)

        ref = coef_table(fit_pois, Y_pois)
        ct_pos = StatsAPI.coeftable(fit_pois, Y_pois)
        ct_kw = StatsAPI.coeftable(fit_pois; y = Y_pois)
        for ct in (ct_pos, ct_kw)
            @test ct isa GllvmCoefTable
            @test ct.term == ref.term
            @test isequal(ct.estimate, ref.estimate)
            @test isequal(ct.std_error, ref.std_error)
        end
    end

    @testset "the 2-arg method is unchanged" begin
        @test hasmethod(StatsAPI.coeftable, Tuple{GllvmFit, AbstractMatrix})
        @test hasmethod(StatsAPI.coeftable, Tuple{GllvmFit})
    end
end
