using GLLVModels, Random, Test

@testset "Unrestricted zero-mean Gaussian formula layouts" begin
    rng = MersenneTwister(172)
    n, d = 60, 2
    λ = [1.25 0.0; 0.70 0.60; -0.55 0.75; 0.3 -0.60]
    Y = λ * randn(rng, d, n) + 0.35 * randn(rng, 4, n)
    ids = 1:n
    wide = (; unit=ids, a=Y[1, :], b=Y[2, :], c=Y[3, :], d=Y[4, :])
    long = (; unit=reverse(repeat(ids; inner=4)),
             response=reverse(repeat(["a", "b", "c", "d"]; outer=n)),
             value=reverse(vec(Y)))
    wide_formula = :(responses(a, b, c, d) ~ 0 + latent(1 | unit, d=2, unique=false))
    long_formula = :(value ~ 0 + latent(0 + response | unit, d=2, unique=false))

    matrix_fit = gllvm(@formula(value ~ 0), Y, (;); K=d)
    expected = sigma_y_site(matrix_fit)
    for fit in (gllvm(wide_formula, wide; unit=:unit),
                gllvm(long_formula, long; response=:response, unit=:unit))
        @test nobs(fit) == length(Y)
        @test isempty(coef(fit))
        @test size(GLLVModels.modelmatrix(fit)) == (length(Y), 0)
        @test string(GLLVModels.terms(fit)) == string(@formula(value ~ 0))
        @test sigma_y_site(fit.fit) ≈ expected atol=1e-9 rtol=0
        @test loglikelihood(fit) ≈ loglikelihood(matrix_fit) atol=1e-9 rtol=0
        @test fitted(fit) ≈ fitted(matrix_fit, Y) atol=1e-9 rtol=0
        @test residuals(fit; type=:pearson) ≈ residuals(matrix_fit, Y; type=:pearson) atol=1e-9 rtol=0
        @test all(iszero, predict(fit; re_form=:zero))
        @test !haskey(fit.fit.pars, :lambda_constraint)
    end

    @test_throws ArgumentError gllvm(wide_formula, wide; unit=:a)
    @test_throws ArgumentError gllvm(wide_formula, wide; weights=ones(n))
    @test_throws ArgumentError gllvm(wide_formula, wide; se=false)
    @test_throws ArgumentError gllvm(long_formula, merge(long, (; unit=fill(1, length(Y)))))
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d) ~ 0 + latent(1 | unit, unique=true)), wide)
end
